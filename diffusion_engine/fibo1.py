"""Bria FIBO (v1, 8B) diffusion engine: SmolLM3-3B text encoder (every hidden state), the Wan 2.2
VAE (48 channels, 16x) and the pipeline's resolution-dependent time shift. It takes VGL JSON
captions (JSON Builder, PUP) as written. CC BY-NC 4.0 (non-commercial).

- FIBO 1.0, FIBO 1.5 and Fibo-lite: text to image and img2img;
- Fibo-Edit 1.0 / 1.5 base / 1.5 turbo (``BriaFiboEditPipeline``): with ``fibo1_do_reference`` on,
  the img2img input (then ImageStitch's images, up to 4) is the image to edit: VAE-encoded at its
  own size (at most 1024 x 1024 pixels of area) and given to the DiT as more image tokens; the
  result starts from noise. An inpaint mask paints the masked area gray in the image to edit, as
  the pipeline's native mask. With the option off, an edit model runs plain img2img.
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
from backend.nn.fibo import FIBO_COMMERCIAL_USE, FIBO_LICENSE, FIBO_LICENSE_NOTICE
from backend.nn.fibo1 import FIBO1_DISTILLED, FIBO1_MAX_REFERENCES, FIBO1_REFERENCE_AREA, fibo1_mask_reference, fibo1_reference_size
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE
from backend.text_processing.fibo1_engine import Fibo1TextEngine
from modules.shared import opts

# the scheduler's dynamic shift: mu from the image's token count, 0.5 at 256 tokens to 1.15 at 4096
FIBO1_SHIFT = (256, 0.5, 4096, 1.15)


def fibo1_shift(width: int, height: int) -> float:
    base_len, base_shift, max_len, max_shift = FIBO1_SHIFT
    seq_len = (int(width) // 16) * (int(height) // 16)
    return base_shift + (max_shift - base_shift) * (seq_len - base_len) / (max_len - base_len)


class Fibo1(ForgeDiffusionEngine):
    """Bria FIBO (v1), Fibo-lite and Fibo-Edit. License: CC BY-NC 4.0 (non-commercial use without a commercial license from Bria)."""

    matched_guesses = [model_list.Fibo1]
    is_fibo1_engine = True
    license = FIBO_LICENSE
    commercial_use = FIBO_COMMERCIAL_USE
    license_notice = FIBO_LICENSE_NOTICE

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        from backend.nn.dit_capabilities_ext import register_extended_dit_capabilities

        register_extended_dit_capabilities()

        clip = CLIP(model_dict={"smollm3_3b": huggingface_components["text_encoder"]}, tokenizer_dict={"smollm3_3b": huggingface_components["tokenizer"]})
        vae = VAE(model=huggingface_components["vae"], is_fibo1=True)
        k_predictor = self._get_predictor()
        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None, k_predictor=k_predictor, config=estimated_config)

        self.text_processing_engine = Fibo1TextEngine(text_encoder=clip.cond_stage_model.smollm3_3b, tokenizer=clip.tokenizer.smollm3_3b)

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        self.fibo1_variant: str = getattr(estimated_config, "fibo1_variant", None) or "base"
        self.is_fibo_edit = self.fibo1_variant in ("edit", "edit-turbo")
        self.is_fibo_distilled = self.fibo1_variant in FIBO1_DISTILLED  # CFG 1, few steps
        self.fibo1_max_references: int = getattr(estimated_config, "fibo1_max_references", None) or FIBO1_MAX_REFERENCES  # Fibo-Edit 1.0: 1
        self.edit_mask: torch.Tensor | None = None  # the inpaint mask of this generation (set_edit_mask)

    @property
    def fibo1_do_reference(self) -> bool:
        """Edit with the input image (Fibo-Edit, option on); otherwise plain img2img."""
        return self.is_fibo_edit and bool(getattr(opts, "fibo1_do_reference", True))

    def references(self) -> list[torch.Tensor]:
        """The images to edit, as latents: the img2img input, then ImageStitch's."""
        refs = [*self.ref_latents]
        if self.ini_latent is not None:
            refs.insert(0, self.ini_latent)
        return refs[: min(getattr(self, "fibo1_max_references", FIBO1_MAX_REFERENCES), FIBO1_MAX_REFERENCES)]

    def set_shift(self, shift: float, width: int, height: int, *args, **kwargs):
        shift = fibo1_shift(width, height)
        self.forge_objects.unet.model.predictor.set_parameters(shift=shift)
        memory_management.logger.debug(f"Shift: {shift}")

    def set_edit_mask(self, mask: torch.Tensor | None):
        """img2img's inpaint mask (1 = edit), painted into the next image to edit."""
        self.edit_mask = mask

    def clear_references(self):
        self.edit_mask = None
        dynamic_args.ref_latents.clear()
        super().clear_references()

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)

        if not getattr(prompt, "is_negative_prompt", False):
            if self.fibo1_do_reference:
                # the images to edit condition both passes, as the pipeline's
                dynamic_args.ref_latents = self.references()
                self.ini_latent = None
            else:
                dynamic_args.ref_latents.clear()
        return self.text_processing_engine(prompt)

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = len(self.text_processing_engine.tokenize(prompt))
        return token_count, max(3000, token_count)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        mask = None
        if not dynamic_args.is_referencing:  # the img2img input: this generation's mask is used once
            mask, self.edit_mask = self.edit_mask, None
        if not self.fibo1_do_reference:
            return super().encode_first_stage(x)

        # the image to edit, at its own size: scaled down to 1024 x 1024 pixels of area (or Maximum Side
        # Length for Reference Images, when smaller), never up; the gray mask before the VAE
        area = min(FIBO1_REFERENCE_AREA, int(getattr(opts, "reference_max_side", 0) or FIBO1_REFERENCE_AREA))
        width, height = fibo1_reference_size(x.shape[-1], x.shape[-2], area=area)
        reference = x[:1]
        if mask is not None:
            reference = fibo1_mask_reference(reference, mask)
        if (height, width) != tuple(reference.shape[-2:]):
            reference = torch.nn.functional.interpolate(reference.float(), size=(height, width), mode="bicubic", align_corners=False, antialias=True).clamp(-1, 1).to(x)

        if dynamic_args.is_referencing:
            self.store_reference(self._encode_first_stage(reference).cpu())
            return
        samples = self._encode_first_stage(x)
        latent = samples[:1].clone() if reference.shape[-2:] == x.shape[-2:] and mask is None else self._encode_first_stage(reference)
        self.store_reference(latent.cpu())
        return samples
