"""Bria Fibo 2.0 (8.1B Dev & 4-step Edit Turbo) diffusion engine.

Qwen3-VL-4B text encoder (15 layers in six RMS-normalised bundles), FLUX.2 128-channel VAE, and the
pipeline's edit path: up to 5 images to edit, cropped as training cropped them, seen by Qwen3-VL at
most 768 px a side and given to the DiT as reference latents. CC BY-NC 4.0 (non-commercial).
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
from backend.nn.fibo2 import FIBO2_MAX_REFERENCES
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE
from backend.text_processing.fibo2_engine import Fibo2TextEngine, crop_to, thumbnail, trained_size
from modules.shared import opts

FIBO_MAX_REFERENCES = FIBO2_MAX_REFERENCES


class Fibo2(ForgeDiffusionEngine):
    """Bria Fibo 2.0 (8.1B Dev & 4-step Edit Turbo).

    License: CC BY-NC 4.0 (non-commercial use without a commercial license from Bria).
    """

    matched_guesses = [model_list.Fibo2]
    is_fibo_engine = True
    license = FIBO_LICENSE
    commercial_use = FIBO_COMMERCIAL_USE
    license_notice = FIBO_LICENSE_NOTICE

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        from backend.nn.dit_capabilities_ext import register_extended_dit_capabilities

        register_extended_dit_capabilities()

        clip = CLIP(
            model_dict={"qwen3vl_4b": huggingface_components["text_encoder"]},
            tokenizer_dict={"qwen3vl_4b": huggingface_components["tokenizer"]},
        )
        vae = VAE(model=huggingface_components["vae"], is_flux2=True)
        k_predictor = self._get_predictor()
        unet = UnetPatcher.from_model(
            model=huggingface_components["transformer"],
            diffusers_scheduler=None,
            k_predictor=k_predictor,
            config=estimated_config,
        )

        self.text_processing_engine_qwen = Fibo2TextEngine(
            text_encoder=clip.cond_stage_model.qwen3vl_4b,
            tokenizer=clip.tokenizer.qwen3vl_4b,
        )

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        self.is_fibo_turbo = bool(getattr(huggingface_components["transformer"], "is_edit_turbo", False))
        self._reference_cache: tuple | None = None

    @property
    def fibo_do_reference(self) -> bool:
        return bool(getattr(opts, "fibo_do_reference", True))

    def references(self) -> list[torch.Tensor]:
        """The images to edit, (1, H, W, 3) in [0, 1]: the img2img input, then ImageStitch's."""
        refs = [*self.ref_latents]
        if self.ini_latent is not None:
            refs.insert(0, self.ini_latent)
        return refs[:FIBO_MAX_REFERENCES]

    @staticmethod
    def reference_sizes(images: list[torch.Tensor], width: int | None, height: int | None) -> list[tuple[int, int]]:
        """As Bria's pipeline: a single image is cropped to the result's size, several each to their trained size."""
        if len(images) == 1 and width and height:
            return [(max(16, int(width) // 16 * 16), max(16, int(height) // 16 * 16))]
        return [trained_size(image.shape[2] / image.shape[1]) for image in images]

    @torch.inference_mode()
    def prepare_references(self, images: list[torch.Tensor], width: int | None, height: int | None) -> list[torch.Tensor]:
        """Sets the reference latents; returns Qwen3-VL's copies of the images."""
        sizes = self.reference_sizes(images, width, height)
        key = (tuple((tuple(i.shape), float(i.float().sum()), float(i.float().std())) for i in images), tuple(sizes))
        if self._reference_cache is None or self._reference_cache[0] != key:
            crops = [crop_to(image[..., :3].float(), *size) for image, size in zip(images, sizes, strict=True)]
            latents = [self._encode_first_stage(crop.movedim(-1, 1).mul(2.0).sub(1.0)).cpu() for crop in crops]
            self._reference_cache = (key, [thumbnail(crop) for crop in crops], latents)
        dynamic_args.ref_latents = list(self._reference_cache[2])
        return self._reference_cache[1]

    def clear_references(self):
        self._reference_cache = None
        dynamic_args.ref_latents.clear()
        dit = getattr(getattr(getattr(self, "forge_objects", None), "unet", None), "model", None)
        dit = getattr(dit, "diffusion_model", None)
        if callable(clear := getattr(dit, "clear_caches", None)):
            clear()
        super().clear_references()

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: SdConditioning):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)

        is_neg = bool(getattr(prompt, "is_negative_prompt", False))
        images = self.references() if self.fibo_do_reference else []
        if images:
            # the images to edit condition both passes; the negative stays text only
            images_vl = self.prepare_references(images, getattr(prompt, "width", None), getattr(prompt, "height", None))
            if is_neg:
                return self.text_processing_engine_qwen(prompt, negative=True)
            self.ini_latent = None
            return self.text_processing_engine_qwen(prompt, images=images_vl)

        if not is_neg:
            self.ini_latent = None
            self._reference_cache = None
            dynamic_args.ref_latents.clear()
        return self.text_processing_engine_qwen(prompt, negative=is_neg)

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = len(self.text_processing_engine_qwen.tokenize(prompt))
        return token_count, max(999, token_count)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        if self.fibo_do_reference:
            # the image to edit, kept in pixels: the pipeline crops it to the result's size before the VAE
            self.store_reference(x[:1].movedim(1, -1).mul(0.5).add(0.5).cpu())
        if not dynamic_args.is_referencing:
            return super().encode_first_stage(x)
