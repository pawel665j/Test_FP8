"""FLUX.2 [dev] (Remi): the 32B guidance-distilled FLUX.2 transformer with the
Mistral Small 3.x text encoder and the FLUX.2 VAE. Reference images go in the
way FLUX.2 [klein] takes them (``[Klein] Enable Reference``)."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE
from backend.text_processing.flux2_dev_engine import Mistral3SmallEngine
from modules.shared import opts

DEFAULT_GUIDANCE = 4.0
"""diffusers ``Flux2Pipeline.__call__`` ``guidance_scale`` default."""


class Flux2Dev(ForgeDiffusionEngine):
    matched_guesses = [model_list.Flux2Dev]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        clip = CLIP(model_dict={"mistral3": huggingface_components["text_encoder"]}, tokenizer_dict={"mistral3": huggingface_components["tokenizer"]})

        vae = VAE(model=huggingface_components["vae"], is_flux2=True)

        self.use_distilled_cfg_scale = True
        k_predictor = self._get_predictor()

        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None, k_predictor=k_predictor, config=estimated_config)

        self.text_processing_engine_mistral = Mistral3SmallEngine(
            text_encoder=clip.cond_stage_model.mistral3,
            tokenizer=clip.tokenizer.mistral3,
        )

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)

        if not prompt.is_negative_prompt:
            if not opts.klein_do_reference:
                dynamic_args.ref_latents.clear()
            else:
                _references = [*self.ref_latents]
                if self.ini_latent is not None:
                    _references.insert(0, self.ini_latent)
                    self.ini_latent = None
                dynamic_args.ref_latents = _references.copy()

        guidance = float(getattr(prompt, "distilled_cfg_scale", DEFAULT_GUIDANCE) or DEFAULT_GUIDANCE)
        memory_management.logger.debug(f"Distilled CFG Scale: {guidance}")
        return [{"crossattn": cond, "guidance": torch.tensor(guidance)} for cond in self.text_processing_engine_mistral(prompt)]

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = len(self.text_processing_engine_mistral.tokenize(prompt))
        return token_count, max(999, token_count)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        return super().encode_first_stage(x, multiple=16 if opts.klein_do_reference else 0)
