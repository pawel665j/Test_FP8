"""FLUX.1 Tools (Remi): FLUX.1 Fill [dev], FLUX.1 Depth / Canny [dev] and the Depth / Canny LoRAs.

These are FLUX.1 [dev] transformers whose ``img_in`` takes extra latent channels next to the 16 noise
channels (black-forest-labs/flux ``sampling.prepare_fill`` / ``prepare_control``, diffusers
``FluxFillPipeline`` / ``FluxControlPipeline``, ComfyUI ``model_base.Flux.concat_cond``):

- Fill (``img_in`` 384 = 96 x 2 x 2): the VAE latent of the masked image (masked pixels set to 0 in
  [-1, 1]), then the pixel mask (1 = fill) folded 8 x 8 into 64 channels: 16 + 16 + 64.
- Depth / Canny (``img_in`` 128 = 32 x 2 x 2): the VAE latent of the control image: 16 + 16.
- The Depth / Canny LoRAs widen FLUX.1 [dev]'s ``img_in`` from 64 to 128 inputs (the BFL LoRA format
  with ``img_in.reshape_weight``), so the channel count is read from the LoRA patches, not the stored weight
  (a LoRA is merged at load time, or on the fly, after the control image is prepared).
"""

from __future__ import annotations

import torch

IMG_IN_KEY = "diffusion_model.img_in.weight"
FILL_CHANNELS = 80  # masked-image latent 16 + folded mask 64
CONTROL_CHANNELS = 16  # control-image latent
LATENT_CHANNELS = 16

# black-forest-labs model cards (diffusers examples): Fill and Canny guidance 30 / 50 steps, Depth 10 / 30
RECIPES = {
    "fill": ("FLUX.1 Fill", 30.0, 50),
    "canny": ("FLUX.1 Canny", 30.0, 50),
    "depth": ("FLUX.1 Depth", 10.0, 30),
}


def _patch_width(value) -> int:
    """Input width a LoRA / diff patch widens ``img_in`` to, or 0."""
    # LoRAAdapter removed (Forge dependency) — only handle tuple/list forms
    if isinstance(value, tuple) and len(value) > 0 and hasattr(value[0], '__class__'):
        # Check if it's a LoRAAdapter-like object
        cls_name = value[0].__class__.__name__
        if cls_name == 'LoRAAdapter':
            reshape = value.weights[5]
            return int(reshape[1]) if reshape is not None and len(reshape) > 1 else 0
        return 0
        reshape = value.weights[5]
        return int(reshape[1]) if reshape is not None and len(reshape) > 1 else 0
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], str):  # ("diff", (tensor, {"pad_weight": True}))
        value = value[1]
    if isinstance(value, (tuple, list)) and value and torch.is_tensor(value[0]) and value[0].ndim == 2:
        if len(value) > 1 and isinstance(value[1], dict) and value[1].get("pad_weight"):
            return int(value[0].shape[1])
    return 0


def img_in_width(unet_patcher) -> int:
    """``img_in``'s input width once the LoRA patches on ``unet_patcher`` are applied."""
    diffusion_model = unet_patcher.model.diffusion_model
    # a merged LoRA stays in the module until the next model load unpatches it: the stored weight is in
    # the backup the patcher's clones share (the previous generation's Depth LoRA is not this one's)
    backup = (getattr(unet_patcher, "backup", None) or {}).get(IMG_IN_KEY)
    width = int((backup.weight if backup is not None else diffusion_model.img_in.weight).shape[1])
    for patch in unet_patcher.patches.get(IMG_IN_KEY, ()):
        width = max(width, _patch_width(patch[1]))
    for wrapper in getattr(unet_patcher, "weight_wrapper_patches", {}).get(IMG_IN_KEY, ()):
        for patch in getattr(wrapper, "patch", ()):
            width = max(width, _patch_width(patch[1]))
    return width


_LORA_WIDTHS: dict[tuple[str, float, int], int] = {}


def lora_file_img_in_width(path) -> int:
    """The input width a LoRA file's ``img_in`` / ``x_embedder`` ``lora_A`` takes (128 for the FLUX.1
    Depth / Canny LoRAs), or 0; read from the safetensors header only."""
    import os

    try:
        stat = os.stat(path)
        key = (os.fspath(path), stat.st_mtime, stat.st_size)
        if key not in _LORA_WIDTHS:
            from safetensors import safe_open

            width = 0
            with safe_open(os.fspath(path), framework="pt") as f:
                for name in f.keys():
                    if name.endswith(("img_in.lora_A.weight", "x_embedder.lora_A.weight", "img_in.lora_down.weight", "x_embedder.lora_down.weight")):
                        width = max(width, int(f.get_slice(name).get_shape()[1]))
            _LORA_WIDTHS[key] = width
        return _LORA_WIDTHS[key]
    except Exception:  # noqa: BLE001 - not a readable safetensors file: it widens nothing
        return 0


def _svdq_in_width(diffusion_model) -> int:
    """Nunchaku SVDQuant FLUX.1 (``backend.nn.svdq.SVDQFluxTransformer2DModel``): the transformer's own
    input width (``_original_in_channels``: a widened x_embedder from an earlier LoRA does not count),
    widened by the LoRAs queued in ``loras`` (Nunchaku composes them at the next forward), or 0."""
    model = getattr(diffusion_model, "model", None)
    loras = getattr(diffusion_model, "loras", None)
    if model is None or not isinstance(loras, list):
        return 0
    base = getattr(model, "_original_in_channels", None)
    if base is None:
        base = getattr(getattr(model, "config", None), "in_channels", None)
    if not isinstance(base, int):
        return 0
    return max([base, *(lora_file_img_in_width(entry[0]) for entry in loras)])


def extra_channels(unet_patcher) -> int:
    """Latent channels the transformer takes after the noise: 0 (FLUX.1 [dev]), 16 (Depth / Canny,
    full model or LoRA) or 80 (Fill). Nunchaku SVDQuant FLUX.1 runs on the same engine without a plain
    ``img_in`` Linear: its width comes from the Nunchaku transformer and its queued LoRAs."""
    diffusion_model = unet_patcher.model.diffusion_model
    weight = getattr(getattr(diffusion_model, "img_in", None), "weight", None)
    if weight is None or len(weight.shape) != 2 or not hasattr(diffusion_model, "patch_size") or not hasattr(diffusion_model, "out_channels"):
        width = _svdq_in_width(diffusion_model)  # packed: 2 x 2 patches of 16 latent channels
        return max(0, width // 4 - LATENT_CHANNELS) if width else 0
    patch = int(diffusion_model.patch_size) ** 2
    return max(0, img_in_width(unet_patcher) // patch - int(diffusion_model.out_channels) // patch)


def fold_mask(mask: torch.Tensor, latent_hw: tuple[int, int]) -> torch.Tensor:
    """A pixel mask (B, 1|C, H, W; 1 = fill) at the latent's pixel size, folded 8 x 8 into 64 channels:
    ``b 1 (h 8) (w 8) -> b (8 8) h w``, the order of BFL's ``prepare_fill`` and ComfyUI's ``concat_cond``."""
    h, w = latent_hw
    mask = mask.float().mean(dim=1, keepdim=True)
    if mask.shape[-2:] != (h * 8, w * 8):
        mask = torch.nn.functional.interpolate(mask, size=(h * 8, w * 8), mode="bilinear", align_corners=False)
    b = mask.shape[0]
    return mask.view(b, h, 8, w, 8).permute(0, 2, 4, 1, 3).reshape(b, 64, h, w)


def fill_conditioning(encode, source: torch.Tensor, mask: torch.Tensor | None, latent: torch.Tensor) -> torch.Tensor:
    """FLUX.1 Fill's extra channels for ``latent`` (B, 16, h, w): ``encode`` (pixels in [-1, 1] -> scaled
    latent) of ``source`` with the masked area set to 0, then the folded mask. ``source`` is already masked
    (``inpainting_image_conditioning`` blends it by the "Inpainting conditioning mask strength")."""
    h, w = latent.shape[-2:]
    if mask is None:
        mask = source.new_ones(source.shape[0], 1, *source.shape[-2:])
    image = encode(source)
    if image.shape[-2:] != (h, w):
        image = torch.nn.functional.interpolate(image.float(), size=(h, w), mode="bilinear", align_corners=False)
    folded = fold_mask(mask.to(image.device), (h, w))
    image, folded = _batch(image, latent.shape[0]), _batch(folded, latent.shape[0])
    return torch.cat([image.to(latent), folded.to(latent)], dim=1)


def _batch(t: torch.Tensor, n: int) -> torch.Tensor:
    if t.shape[0] == n:
        return t
    reps = -(-n // t.shape[0])
    return t.repeat(reps, *([1] * (t.ndim - 1)))[:n]


def fit_condition(cond: torch.Tensor | None, x: torch.Tensor, channels: int, default) -> tuple[torch.Tensor, bool]:
    """``cond`` resized and repeated to ``x``'s rows and latent size when it has ``channels`` channels;
    otherwise ``default()`` (True as the second value: the default was used)."""
    if torch.is_tensor(cond) and cond.ndim == 4 and cond.shape[1] == channels:
        if cond.shape[-2:] != x.shape[-2:]:
            if channels == FILL_CHANNELS:  # the folded mask must stay binary-ish: resize image and mask apart
                image = torch.nn.functional.interpolate(cond[:, :LATENT_CHANNELS].float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
                mask = torch.nn.functional.interpolate(_unfold_mask(cond[:, LATENT_CHANNELS:].float()), size=(x.shape[-2] * 8, x.shape[-1] * 8), mode="bilinear", align_corners=False)
                cond = torch.cat([image, fold_mask(mask, tuple(x.shape[-2:]))], dim=1)
            else:
                cond = torch.nn.functional.interpolate(cond.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return _batch(cond, x.shape[0]).to(x), False
    return default(), True


def _unfold_mask(folded: torch.Tensor) -> torch.Tensor:
    b, _, h, w = folded.shape
    return folded.reshape(b, 8, 8, h, w).permute(0, 3, 1, 4, 2).reshape(b, 1, h * 8, w * 8)


def default_condition(x: torch.Tensor, channels: int, process_in) -> torch.Tensor:
    """No image given (ComfyUI's default): a zero latent through the latent scaling, then, for Fill, a
    full mask (the whole canvas is filled)."""
    image = process_in(torch.zeros(x.shape[0], LATENT_CHANNELS, *x.shape[-2:], device=x.device, dtype=torch.float32))
    if channels == FILL_CHANNELS:
        image = torch.cat([image, torch.ones(x.shape[0], 64, *x.shape[-2:], device=x.device, dtype=image.dtype)], dim=1)
    return image.to(x)


def resize_and_fill_border(source_size: tuple[int, int], target_size: tuple[int, int]):
    """The part of a ``target_size`` canvas img2img's "Resize and Fill" (``images.resize_image`` mode 2)
    fills around a ``source_size`` image, as an L mask (255 = filled), or None when the image covers it."""
    from PIL import Image, ImageDraw

    (iw, ih), (w, h) = source_size, target_size
    ratio, src_ratio = w / h, iw / ih
    src_w = w if ratio < src_ratio else iw * h // ih
    src_h = h if ratio >= src_ratio else ih * w // iw
    x, y = w // 2 - src_w // 2, h // 2 - src_h // 2
    if x <= 0 and y <= 0:
        return None
    mask = Image.new("L", (w, h), 255)
    ImageDraw.Draw(mask).rectangle((max(0, x), max(0, y), min(w, x + src_w) - 1, min(h, y + src_h) - 1), fill=0)
    return mask


def fill_outpaint(p) -> bool:
    """FLUX.1 Fill outpaints through img2img's "Resize and Fill": the init images are resized and filled
    to the canvas here, and the border the fill added joins the inpaint mask (or becomes it), so Fill
    generates the border from the photo instead of keeping the stretched edge pixels. True when it did."""
    channels = getattr(getattr(p, "sd_model", None), "flux_extra_channels", None)
    if getattr(p, "resize_mode", None) != 2 or not getattr(p, "init_images", None) or not callable(channels) or channels() != FILL_CHANNELS:
        return False
    border = resize_and_fill_border(p.init_images[0].size, (p.width, p.height))
    if border is None:
        return False
    from PIL import ImageChops

    from modules import images
    from modules.processing import create_binary_mask

    p.init_images = [images.resize_image(2, image, p.width, p.height) for image in p.init_images]
    if p.image_mask is None:
        mask = ImageChops.invert(border) if p.inpainting_mask_invert else border
    else:
        user = images.resize_image(2, create_binary_mask(p.image_mask, round=False), p.width, p.height).convert("L")
        # "Inpaint not masked" inverts the mask later: the border must come out filled either way
        mask = ImageChops.darker(user, ImageChops.invert(border)) if p.inpainting_mask_invert else ImageChops.lighter(user, border)
    p.image_mask = mask
    return True


def tool_kind(channels: int, names: str = "") -> str | None:
    """ "fill", "canny", "depth", "control" (a control model whose names say neither) or None."""
    if channels == FILL_CHANNELS:
        return "fill"
    if channels == CONTROL_CHANNELS:
        names = names.lower()
        return "canny" if "canny" in names else "depth" if "depth" in names else "control"
    return None




