from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import math

import numpy as np
import torch
from huggingface_guess import model_list
from PIL import Image

from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE
from backend.text_processing.qwen_image_engine import Qwen25VL7BEngine


VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"
PROMPT_FORMAT_CHOICES = ("Auto", "Picture N (2509, 2511)", "Single image (Qwen-Image-Edit)")
"""Choices of the setting qwen_edit_prompt_format (Remi)"""


def single_image_prompt(count: int) -> bool:
    """Prompt one image the first Qwen-Image-Edit's way (the template's own vision block, no label) instead of
    QwenImageEditPlusPipeline's "Picture 1: <vision>..." (Edit 2509 / 2511, and any count above one)."""
    if count != 1:
        return False
    try:
        from modules.shared import opts

        choice = getattr(opts, "qwen_edit_prompt_format", PROMPT_FORMAT_CHOICES[0])
    except Exception:  # the backend without the WebUI (tests, tools)
        choice = PROMPT_FORMAT_CHOICES[0]
    if choice == PROMPT_FORMAT_CHOICES[1]:
        return False
    if choice == PROMPT_FORMAT_CHOICES[2]:
        return True
    return bool(dynamic_args.qwen_edit_single)


DEFAULT_SHIFT = 1.15
"""Qwen-Image's flow shift (``model_list.QwenImage.sampling_settings``): the **[Qwen-Image] Shift** default (Remi); a μ, as
ComfyUI's ModelSamplingFlux takes it (the sigmas shifted by e^μ = 3.16), not a linear shift"""


def qwen_shift() -> float:
    try:
        from modules.shared import opts

        return float(getattr(opts, "qwen_shift", DEFAULT_SHIFT) or DEFAULT_SHIFT)
    except Exception:  # the backend without the WebUI (tests, tools)
        return DEFAULT_SHIFT


def _patch_norm(v: torch.Tensor) -> torch.Tensor:
    """The norm of each 2x2 latent patch over all channels (a token of the DiT), broadcast back to ``v``'s shape."""
    h, w = v.shape[-2:]
    sq = torch.nn.functional.pad(v.float().pow(2).sum(dim=1, keepdim=True), (0, w % 2, 0, h % 2))
    lead = sq.shape[:-2]
    sq = sq.reshape(-1, 1, sq.shape[-2], sq.shape[-1])
    norm = torch.nn.functional.avg_pool2d(sq, 2).mul(4).sqrt()
    norm = norm.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)[..., :h, :w]
    return norm.reshape(*lead, h, w)


def true_cfg_norm(args: dict) -> torch.Tensor:
    """diffusers' true CFG (QwenImagePipeline and QwenImageEditPlusPipeline alike): the guided velocity rescaled,
    token by token (2x2 latent patch), to the norm of the conditional velocity (Remi; ComfyUI's edit workflows add
    CFGNorm for the same)."""
    denoised = args["denoised"]
    cond, uncond = args.get("cond_denoised"), args.get("uncond_denoised")
    if args["cond_scale"] <= 1.0 or cond is None or uncond is None:
        return denoised
    x = args["input"]
    sigma = args["sigma"].reshape(-1, *([1] * (x.ndim - 1))).to(torch.float32)
    v_cfg = (x.float() - denoised.float()) / sigma
    v_cond = (x.float() - cond.float()) / sigma
    v = v_cfg * (_patch_norm(v_cond) / _patch_norm(v_cfg).clamp_min(1e-12))
    return (x.float() - v * sigma).to(denoised.dtype)


def target_size(height: int, width: int, area: int, multiple: int = 32) -> tuple[int, int]:
    """diffusers' calculate_dimensions: the size of ``area`` pixels at the image's aspect ratio, sides rounded to ``multiple``."""
    ratio = width / height
    w = math.sqrt(area * ratio)
    return max(multiple, round(w / ratio / multiple) * multiple), max(multiple, round(w / multiple) * multiple)


def resize_lanczos(samples: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """(B, C, H, W) in [0, 1] resized as diffusers' VaeImageProcessor resizes a PIL image (8-bit, Lanczos)."""
    if tuple(samples.shape[-2:]) == (height, width):
        return samples
    out = []
    for image in samples:
        arr = image.movedim(0, -1).mul(255).round().clamp(0, 255).to(device="cpu", dtype=torch.uint8).numpy()
        pil = Image.fromarray(arr[..., 0] if arr.shape[-1] == 1 else arr).resize((width, height), Image.LANCZOS)
        out.append(torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).reshape(height, width, -1).movedim(-1, 0))
    return torch.stack(out).to(samples)


class QwenImage(ForgeDiffusionEngine):
    matched_guesses = [model_list.QwenImage]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        clip = CLIP(model_dict={"qwen25_7b": huggingface_components["text_encoder"]}, tokenizer_dict={"qwen25_7b": huggingface_components["tokenizer"]})

        vae = VAE(model=huggingface_components["vae"], is_wan=True)

        k_predictor = self._get_predictor()

        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None, k_predictor=k_predictor, config=estimated_config)
        unet.set_model_sampler_post_cfg_function(true_cfg_norm)  # Remi: diffusers' true-CFG rescale

        self.text_processing_engine_qwen = Qwen25VL7BEngine(
            text_encoder=clip.cond_stage_model.qwen25_7b,
            tokenizer=clip.tokenizer.qwen25_7b,
        )

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        self.is_wan = True

    def set_shift(self, shift: float, *args, **kwargs):
        # Remi: [Qwen-Image] Shift (a setting, so the API's Distilled CFG / Shift default of 3.5 does not reach it)
        value = qwen_shift()
        predictor = self.forge_objects.unet.model.predictor
        if not math.isclose(float(predictor.shift), value):
            predictor.set_parameters(shift=value)

    def shift_infotext(self) -> dict:
        """``create_infotext``'s "Qwen shift", written only when it is not the default (Remi)"""
        value = qwen_shift()
        return {} if math.isclose(value, DEFAULT_SHIFT) else {"Qwen shift": value}

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)

        _references = [*self.ref_latents]
        if self.ini_latent is not None:
            _references.insert(0, self.ini_latent)

        if prompt.is_negative_prompt:
            # Remi: the negative prompt sees the same images in the same template, as QwenImageEditPlusPipeline's
            # (it was the text-to-image template without them); it leaves the reference latents to the positive
            if dynamic_args.edit and bool(_references):
                return self.get_learned_conditioning_with_image(prompt, _references, negative=True)
            return self.text_processing_engine_qwen(prompt)

        self.ini_latent = None
        if dynamic_args.edit and bool(_references):
            return self.get_learned_conditioning_with_image(prompt, _references)
        dynamic_args.ref_latents.clear()
        return self.text_processing_engine_qwen(prompt)

    @torch.inference_mode()
    def get_learned_conditioning_with_image(self, prompt: list[str], images: list[torch.Tensor], negative: bool = False):
        # Remi: QwenImageEditPlusPipeline's prompt, "Picture 1: <vision>Picture 2: <vision>...<prompt>" in a template
        # without a vision block of its own (it was "<vision>Picture 0: <vision>\n...": one image too many, each
        # label one early); the first Qwen-Image-Edit's single image keeps the template's block, unlabelled
        single = single_image_prompt(len(images))
        images_vl, ref_latents, image_prompts = [], [], []
        for i, image in enumerate(images):
            v, r, p = self.encode_vision(image, i, single, latent=not negative)
            images_vl.append(v)
            ref_latents.append(r)
            image_prompts.append(p)

        if not negative:
            dynamic_args.ref_latents = ref_latents.copy()
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        prefix = "" if single else "".join(image_prompts)
        return self.text_processing_engine_qwen([prefix + item for item in prompts], images=images_vl, vision_in_template=single)

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = len(self.text_processing_engine_qwen.tokenize(prompt))
        return token_count, max(999, token_count)

    @torch.inference_mode()
    def encode_vision(self, image: torch.Tensor, i: int, single: bool = False, latent: bool = True) -> tuple[torch.Tensor, torch.Tensor | None, str]:
        # Remi: sizes and resampling of QwenImageEditPlusPipeline: the text encoder sees the image at 384x384 pixels'
        # area, the VAE at 1024x1024's (sides rounded to 32, the reference size limit applied), both resized with
        # Lanczos on the 8-bit image; QwenImageEditPipeline (the first Edit, ``single``) gives both the VAE's image
        samples = image.movedim(-1, 1)[:, :3]
        height, width = samples.shape[-2:]

        from modules.shared import opts

        side = min(1024, opts.reference_max_side) if getattr(opts, "reference_max_side", 0) > 0 else 1024
        s = resize_lanczos(samples, *target_size(height, width, side * side))
        _vision = (s if single else resize_lanczos(samples, *target_size(height, width, 384 * 384))).movedim(1, -1)

        _latent = None
        if latent:  # the negative prompt needs only the text encoder's view
            sample = self.forge_objects.vae.encode(s.movedim(1, -1))
            _latent = self.forge_objects.vae.first_stage_model.process_in(sample)

        _prompt = f"Picture {i + 1}: {VISION_BLOCK}"

        return (_vision, _latent, _prompt)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        if dynamic_args.edit:
            self.store_reference(x[:1].movedim(1, -1).mul(0.5).add(0.5).cpu())

        if not dynamic_args.is_referencing:
            return super().encode_first_stage(x)
