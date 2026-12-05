"""Stable Diffusion 3 / 3.5 diffusion engine (Remi; restored from ``edc8c3db6^`` and fixed):
CLIP-L and CLIP-G (penultimate layer, as Diffusers and ComfyUI read them), an optional T5-XXL,
the 16-channel SD3 VAE and the rectified-flow schedule at shift 3.0.

The context is ``[CLIP-L | CLIP-G]`` padded to 4096 wide, followed by T5-XXL's tokens; the
pooled vector is CLIP-L's unprojected pooled output next to CLIP-G's projected one. Without a
T5-XXL its 256 tokens are zeros, as SD3 was trained to drop an encoder and as Diffusers fills
them (ComfyUI drops them, which changes the image). The upstream engine read the last CLIP
layer, zeroed T5 unless an option was on and blanked an empty negative prompt: none of those is
what the model was trained with, and all three are gone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.nn.sd3 import SD3_LABELS, SD3_SAMPLING, SD3_SHIFT
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE
from backend.text_processing.flux_engine import T5XXLEngine
from backend.text_processing.sd_engine import ClipEngine

SD3_LICENSE = "Stability AI Community License"
# T5-XXL's token count: the prompt is padded to it (T5XXLEngine), and without a T5 it is filled with zeros
SD3_T5_TOKENS = 256


class StableDiffusion3(ForgeDiffusionEngine):
    """SD3 Medium, SD 3.5 Medium, SD 3.5 Large and SD 3.5 Large Turbo (Stability AI Community License)."""

    matched_guesses = [model_list.SD3]
    is_sd3_engine = True
    license = SD3_LICENSE

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        from backend.nn.dit_capabilities_ext import register_extended_dit_capabilities

        register_extended_dit_capabilities()

        missing = [name for name, key in (("CLIP-L", "text_encoder"), ("CLIP-G", "text_encoder_2")) if key not in huggingface_components]
        if missing:
            raise ValueError(f"Stable Diffusion 3 needs CLIP-L and CLIP-G (missing {' and '.join(missing)}): pick clip_l.safetensors and clip_g.safetensors (and optionally t5xxl) in VAE / Text Encoder, or load a checkpoint that bundles them")

        model_dict = {"clip_l": huggingface_components["text_encoder"], "clip_g": huggingface_components["text_encoder_2"]}
        tokenizer_dict = {"clip_l": huggingface_components["tokenizer"], "clip_g": huggingface_components["tokenizer_2"]}
        self.has_t5 = "text_encoder_3" in huggingface_components
        if self.has_t5:
            model_dict["t5xxl"] = huggingface_components["text_encoder_3"]
            tokenizer_dict["t5xxl"] = huggingface_components["tokenizer_3"]
        else:
            memory_management.logger.info("Stable Diffusion 3: no T5-XXL, its tokens are zeros")

        clip = CLIP(model_dict=model_dict, tokenizer_dict=tokenizer_dict)
        vae = VAE(model=huggingface_components["vae"])
        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None, k_predictor=self._get_predictor(), config=estimated_config)
        self.use_shift = True
        self.default_shift = SD3_SHIFT  # an API request without a Shift (distilled_cfg_scale) runs at the model cards' 3

        self.text_processing_engine_l = ClipEngine(
            text_encoder=clip.cond_stage_model.clip_l,
            tokenizer=clip.tokenizer.clip_l,
            embedding_dir=dynamic_args.embedding_dir,
            embedding_key="clip_l",
            embedding_expected_shape=768,
            text_projection=False,  # SD3 conditions on CLIP-L's unprojected pooled output
            minimal_clip_skip=2,
            clip_skip=2,
            return_pooled=True,
            final_layer_norm=False,
        )
        self.text_processing_engine_g = ClipEngine(
            text_encoder=clip.cond_stage_model.clip_g,
            tokenizer=clip.tokenizer.clip_g,
            embedding_dir=dynamic_args.embedding_dir,
            embedding_key="clip_g",
            embedding_expected_shape=1280,
            text_projection=True,
            minimal_clip_skip=2,
            clip_skip=2,
            return_pooled=True,
            final_layer_norm=False,
        )
        self.text_processing_engine_t5 = T5XXLEngine(text_encoder=clip.cond_stage_model.t5xxl, tokenizer=clip.tokenizer.t5xxl) if self.has_t5 else None

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        self.sd3_variant: str = getattr(estimated_config, "sd3_variant", None) or "sd3.5-large"
        self.sd3_label: str = SD3_LABELS.get(self.sd3_variant, "SD3")
        self.sd3_recommended: dict = SD3_SAMPLING.get(self.sd3_variant, SD3_SAMPLING["sd3.5-large"])
        self.is_sd3 = True

    def set_clip_skip(self, clip_skip):
        # the penultimate layer is what SD3 was trained on; a higher Clip Skip goes further back
        self.text_processing_engine_l.clip_skip = clip_skip
        self.text_processing_engine_g.clip_skip = clip_skip

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)

        cond_l, pooled_l = self.text_processing_engine_l(prompt)
        cond_g, pooled_g = self.text_processing_engine_g(prompt)
        if cond_l.shape[1] != cond_g.shape[1]:  # the same BPE, but chunking may differ around embeddings
            length = max(cond_l.shape[1], cond_g.shape[1])
            cond_l = _pad_tokens(cond_l, length)
            cond_g = _pad_tokens(cond_g, length)
        cond_lg = torch.cat([cond_l, cond_g], dim=-1)
        cond_lg = torch.nn.functional.pad(cond_lg, (0, 4096 - cond_lg.shape[-1]))

        pooled = torch.cat([pooled_l, pooled_g], dim=-1)

        if self.text_processing_engine_t5 is None:
            # T5's place as zeros, not dropped: SD3 was trained with each encoder's output set to zero
            # (Esser et al. 2024, B.3) and Diffusers fills it so; the CLIP context alone (ComfyUI) gave
            # darker, different images than Diffusers on the same latents
            zeros = cond_lg.new_zeros(cond_lg.shape[0], SD3_T5_TOKENS, cond_lg.shape[-1])
            return dict(crossattn=torch.cat([cond_lg, zeros], dim=1), vector=pooled)

        cond_t5 = self.text_processing_engine_t5(prompt)
        contexts = [torch.cat([cond_lg[i], t5.to(cond_lg)], dim=0) for i, t5 in enumerate(cond_t5)]
        crossattn = torch.stack(contexts) if all(c.shape == contexts[0].shape for c in contexts) else contexts
        return dict(crossattn=crossattn, vector=pooled)

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        if self.text_processing_engine_t5 is not None:
            token_count = len(self.text_processing_engine_t5.tokenize(prompt))
            return token_count, max(255, token_count)
        _, token_count = self.text_processing_engine_g.process_texts([prompt])
        return token_count, self.text_processing_engine_g.get_target_prompt_token_count(token_count)


def _pad_tokens(cond: torch.Tensor, length: int) -> torch.Tensor:
    if cond.shape[1] >= length:
        return cond
    return torch.cat([cond, cond[:, -1:].expand(-1, length - cond.shape[1], -1)], dim=1)
