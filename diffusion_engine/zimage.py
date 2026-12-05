import hashlib

import torch
from huggingface_guess import model_list
from PIL import Image

from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.misc.image_resize import resize_reference
from backend.nn import zimage_variant
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE
from backend.text_processing.z_image_engine import Qwen34BEngine
from modules import shared

ZIMAGE_MAX_REFERENCES = 4


class ZImage(ForgeDiffusionEngine):
    """Z-Image family engine (Base, Turbo, Omni / Edit) on ``NextDiT`` + Qwen3-4B + FLUX VAE."""

    matched_guesses = [model_list.ZImage]
    is_zimage_engine = True

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        from backend.nn.dit_capabilities_ext import register_extended_dit_capabilities

        register_extended_dit_capabilities()

        clip = CLIP(model_dict={"qwen3": huggingface_components["text_encoder"]}, tokenizer_dict={"qwen3": huggingface_components["tokenizer"]})

        vae = VAE(model=huggingface_components["vae"])

        k_predictor = self._get_predictor()

        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None, k_predictor=k_predictor, config=estimated_config)

        self.text_processing_engine_qwen = Qwen34BEngine(
            text_encoder=clip.cond_stage_model.qwen3,
            tokenizer=clip.tokenizer.qwen3,
        )

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        self.use_shift = True
        self._init_variant(estimated_config)

    def _init_variant(self, estimated_config):
        """Turbo / Base / Omni / Edit, as ``backend.nn.zimage_variant.detect_zimage_variant`` found it at load."""

        variant = getattr(estimated_config, "zimage_variant", None) or zimage_variant.DEFAULT_VARIANT
        self.zimage_variant = variant
        self.is_zimage_turbo = variant == zimage_variant.TURBO
        self.is_zimage_omni = variant in zimage_variant.REFERENCE_VARIANTS
        self._siglip_dirs = getattr(estimated_config, "zimage_siglip_dirs", None) if self.is_zimage_omni else None
        self._siglip = None  # (model, processor), loaded on first use
        self._reference_cache: tuple[tuple, list[torch.Tensor], list[torch.Tensor] | None] | None = None

    @property
    def zimage_do_reference(self) -> bool:
        """References condition only Omni / Edit weights, and only while ``[Z-Image] Enable Reference`` is on."""

        return bool(self.is_zimage_omni and getattr(shared.opts, "zimage_do_reference", True))

    @property
    def zimage_siglip_available(self) -> bool | None:
        return bool(self._siglip_dirs) if self.is_zimage_omni else None

    def references(self) -> list[torch.Tensor]:
        """Attached reference images, ``(1, H, W, C)`` in [0, 1]: img2img's first, then ImageStitch's."""

        refs = [*self.ref_latents]
        if self.ini_latent is not None:
            refs.insert(0, self.ini_latent)
        return refs[:ZIMAGE_MAX_REFERENCES]

    def clear_references(self):
        self._reference_cache = None
        dynamic_args.zimage = False
        dynamic_args.zimage_siglip = None
        dynamic_args.ref_latents.clear()
        dit = getattr(getattr(getattr(self, "forge_objects", None), "unet", None), "model", None)
        dit = getattr(dit, "diffusion_model", None)
        if callable(clear := getattr(dit, "clear_caches", None)):
            clear()
        super().clear_references()

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: list[str]):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        is_neg = bool(getattr(prompt, "is_negative_prompt", False))
        refs = self.references() if self.zimage_do_reference else []

        if refs:
            if not is_neg:
                self.ini_latent = None
            latents, siglip = self._encode_references(refs)
            dynamic_args.zimage = True
            dynamic_args.ref_latents = latents
            dynamic_args.zimage_siglip = siglip
            return self.text_processing_engine_qwen.encode_omni(prompt, len(latents))

        # (the negative prompt is encoded first, while img2img's image is still attached: both get one layout)
        if not is_neg:
            self.ini_latent = None
            self._reference_cache = None
            dynamic_args.zimage = False
            dynamic_args.zimage_siglip = None
            dynamic_args.ref_latents.clear()
        return self.text_processing_engine_qwen(prompt)

    @staticmethod
    def _reference_key(images: list[torch.Tensor]) -> tuple:
        key = []
        for img in images:
            data = img.detach().cpu().contiguous().float()
            key.append((tuple(img.shape), hashlib.blake2b(data.numpy().tobytes(), digest_size=16).digest()))
        return (getattr(shared.opts, "reference_max_side", 0), tuple(key))

    @torch.inference_mode()
    def _encode_references(self, images: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
        """VAE latents (and SigLIP2 features, when the checkpoint ships the encoder) of the reference images,
        each resized to the "Maximum Side Length for Reference Images" area on a 16 px grid."""

        key = self._reference_key(images)
        if self._reference_cache is not None and self._reference_cache[0] == key:
            return list(self._reference_cache[1]), self._reference_cache[2]

        latents, features = [], []
        for image in images:
            pixels = resize_reference(image[:1, :, :, :3].movedim(-1, 1), 16).movedim(1, -1)
            sample = self.forge_objects.vae.encode(pixels)
            latents.append(self.forge_objects.vae.first_stage_model.process_in(sample).cpu())
            features.append(self._siglip_features(pixels))
        siglip = features if any(f is not None for f in features) else None
        self._reference_cache = (key, latents, siglip)
        return list(latents), siglip

    def _siglip_features(self, pixels: torch.Tensor) -> torch.Tensor | None:
        """``(h, w, C)`` SigLIP2 patch features of one ``(1, H, W, 3)`` image (``ZImageOmniPipeline.prepare_siglip_embeds``)."""

        if not self._siglip_dirs:
            return None
        if self._siglip is None:
            from transformers import Siglip2ImageProcessorFast, Siglip2VisionModel

            model_dir, processor_dir = self._siglip_dirs
            self._siglip = (Siglip2VisionModel.from_pretrained(model_dir, torch_dtype=memory_management.text_encoder_dtype()).eval(), Siglip2ImageProcessorFast.from_pretrained(processor_dir))
        model, processor = self._siglip
        device = memory_management.get_torch_device()
        image = Image.fromarray((pixels[0].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy())
        inputs = processor(images=[image], return_tensors="pt").to(device)
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
        model.to(device)
        try:
            h, w = (int(v) for v in inputs.spatial_shapes[0])
            hidden = model(**inputs).last_hidden_state
        finally:
            model.to(memory_management.text_encoder_offload_device())
        return hidden[0, : h * w].reshape(h, w, -1).float().cpu()

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = len(self.text_processing_engine_qwen.tokenize(prompt))
        return token_count, max(999, token_count)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        if self.zimage_do_reference:  # Omni / Edit: keep the image as a reference (img2img's, or ImageStitch's)
            self.store_reference(x[:1, :3].movedim(1, -1).mul(0.5).add(0.5).cpu())
            if dynamic_args.is_referencing:
                return None
        return super().encode_first_stage(x)
