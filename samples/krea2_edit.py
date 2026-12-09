"""Krea 2 reference editing as the Krea 2 Identity Edit / General Edit LoRAs expect it.

The LoRAs (https://huggingface.co/conradlocke/krea2-identity-edit, a community fine-tune of
Krea 2 Raw) are trained and run with the ComfyUI-Krea2Edit nodes
(https://github.com/lbouaraba/comfyui-krea2edit, v2): the sequence is
``[text | reference 1..N | target]``, each reference a block of clean VAE tokens told apart from
the target by the RoPE frame index, and the prompt encoded by Qwen3-VL together with the
reference images. On top of that the v2 nodes add the dials this module ports:

- ``ref_boost``: multiplies the target's attention to a reference (an additive log bias on the
  target rows / reference columns of the attention logits); 1 = off.
- ``ref_position``: where a reference sits in RoPE space: ``aligned`` (pinned onto the target's
  layout, as trained), ``beside`` (right of the canvas: identity without the layout pin) or
  ``bag of features`` (every token at the target's centre).
- ``fit``: how a reference of another aspect ratio meets the target grid, in pixel space before
  the VAE: ``fit`` (resample to the target's grid density, no crop, centred at stride-1
  positions; the v2 default and the trained geometry) or ``crop`` (centre-crop to the target's
  aspect ratio, then resize; v1 / v1.1 geometry).
- ``grounding_px``: the longest side of the images Qwen3-VL sees (only ever downscaled; 0 = as is).

Per the nodes, the LAST reference is "the subject" (``ref_boost`` / ``ref_position``) and every
earlier one "the scene" (``*_first``). In the WebUI the img2img image is the first reference
and ImageStitch's images follow it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

REF_POSITIONS = ("aligned", "beside", "bag of features")
FIT_MODES = ("fit", "crop")

# the defaults of the comfyui-krea2edit v2 nodes
DEFAULT_BOOST = 1.0
DEFAULT_POSITION = "aligned"
DEFAULT_FIT = "fit"
DEFAULT_GROUNDING_PX = 768
MAX_BOOST = 1000.0

# below this share of the target, a near-matching aspect ratio is centre-cropped to fill the grid
# exactly (comfyui-krea2edit CROP_TOL): 1-2 empty token columns get filled by repeating content
CROP_TOL = 0.08

INFOTEXT = {
    "fit": "Krea2 ref fit",
    "grounding_px": "Krea2 grounding px",
    "boost_last": "Krea2 ref boost",
    "boost_first": "Krea2 ref boost first",
    "position_last": "Krea2 ref position",
    "position_first": "Krea2 ref position first",
}


@dataclass(frozen=True)
class EditSettings:
    boost_last: float = DEFAULT_BOOST
    boost_first: float = DEFAULT_BOOST
    position_last: str = DEFAULT_POSITION
    position_first: str = DEFAULT_POSITION
    fit: str = DEFAULT_FIT
    grounding_px: int = DEFAULT_GROUNDING_PX

    def boosts(self, count: int) -> list[float]:
        return [self.boost_first] * (count - 1) + [self.boost_last] if count else []

    def positions(self, count: int) -> list[str]:
        return [self.position_first] * (count - 1) + [self.position_last] if count else []

    def infotext(self, count: int) -> dict[str, object]:
        """The infotext of a run with ``count`` references: what differs from the defaults
        (the fit and the grounding size are always written: they set the conditioning)."""

        out: dict[str, object] = {INFOTEXT["fit"]: self.fit, INFOTEXT["grounding_px"]: self.grounding_px}
        if self.boost_last != DEFAULT_BOOST:
            out[INFOTEXT["boost_last"]] = self.boost_last
        if self.position_last != DEFAULT_POSITION:
            out[INFOTEXT["position_last"]] = self.position_last
        if count > 1:
            if self.boost_first != DEFAULT_BOOST:
                out[INFOTEXT["boost_first"]] = self.boost_first
            if self.position_first != DEFAULT_POSITION:
                out[INFOTEXT["position_first"]] = self.position_first
        return out


def _number(value, default: float, low: float, high: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return min(max(value, low), high)


def _choice(value, choices: tuple[str, ...], default: str) -> str:
    value = str(value or "").strip().lower()
    return next((c for c in choices if value.startswith(c.split()[0])), default)


def settings_from(opts) -> EditSettings:
    """The settings as ``opts`` holds them; a missing or wrong value reads as the default."""

    if opts is None:
        return EditSettings()
    get = (lambda key: getattr(opts, key, None)) if not isinstance(opts, dict) else opts.get
    return EditSettings(
        boost_last=_number(get("krea2_ref_boost"), DEFAULT_BOOST, 0.0, MAX_BOOST),
        boost_first=_number(get("krea2_ref_boost_first"), DEFAULT_BOOST, 0.0, MAX_BOOST),
        position_last=_choice(get("krea2_ref_position"), REF_POSITIONS, DEFAULT_POSITION),
        position_first=_choice(get("krea2_ref_position_first"), REF_POSITIONS, DEFAULT_POSITION),
        fit=_choice(get("krea2_ref_fit"), FIT_MODES, DEFAULT_FIT),
        grounding_px=int(_number(get("krea2_grounding_px"), DEFAULT_GROUNDING_PX, 0, 8192)),
    )


def current() -> EditSettings:
    """Read current edit settings. Falls back to defaults when Forge modules are not available."""
    try:
        from modules.shared import opts
    except ImportError:
        # No Forge — return defaults (used by standalone scripts)
        return EditSettings()
    return settings_from(opts)


def cache_token() -> tuple | None:
    """What invalidates the conditioning cache: the settings the Krea 2 engine reads while it
    encodes the references (and writes into the infotext), for a Krea 2 model only."""
    try:
        from backend.args import dynamic_args
    except ImportError:
        return None                      # standalone: кэш кондиционирования не нужен
    if not dynamic_args.krea2:
        return None
    return tuple(current().__dict__.values())


# region pixel space


def grounding_resize(samples: torch.Tensor, grounding_px: int) -> torch.Tensor:
    """``samples`` (B, C, H, W) with the longest side capped at ``grounding_px`` (area
    downscale; never upscaled; 0 = as is): what Qwen3-VL sees."""

    h, w = samples.shape[-2:]
    if not grounding_px or max(h, w) <= grounding_px:
        return samples
    s = grounding_px / max(h, w)
    return F.interpolate(samples, size=(max(1, round(h * s)), max(1, round(w * s))), mode="area")


def fit_pixels(samples: torch.Tensor, px_h: int, px_w: int, mode: str) -> torch.Tensor:
    """A reference image (B, C, H, W, 0..1) fitted to a ``px_h`` x ``px_w`` target before the VAE,
    with the geometry of comfyui-krea2edit ``_fit_encode_image``.

    ``crop``: centre-crop to the target's aspect ratio, resize to the target size. ``fit``: the
    same when the aspect ratios nearly match; otherwise an aspect-preserving fit inside the target,
    on a /16 grid capped at the target's, centre-cropped so the resize does not squash."""

    img = samples.float()
    ih, iw = img.shape[-2:]
    if mode == "fit":
        sc = min(px_h / ih, px_w / iw)
        if not (ih * sc >= px_h * (1 - CROP_TOL) and iw * sc >= px_w * (1 - CROP_TOL)):
            nh = min(max(16, int(ih * sc) // 16 * 16), max(16, px_h // 16 * 16))
            nw = min(max(16, int(iw * sc) // 16 * 16), max(16, px_w // 16 * 16))
            ch, cw = min(ih, max(1, round(nh / sc))), min(iw, max(1, round(nw / sc)))
            y0, x0 = (ih - ch) // 2, (iw - cw) // 2
            img = img[..., y0 : y0 + ch, x0 : x0 + cw]
            return F.interpolate(img, size=(nh, nw), mode="bicubic", antialias=True).clamp(0, 1)
    s = max(px_h / ih, px_w / iw)
    ch, cw = min(ih, round(px_h / s)), min(iw, round(px_w / s))
    y0, x0 = (ih - ch) // 2, (iw - cw) // 2
    img = img[..., y0 : y0 + ch, x0 : x0 + cw]
    return F.interpolate(img, size=(px_h, px_w), mode="bicubic", antialias=True).clamp(0, 1)


# endregion

# region fitted references

# The references the engine fitted to a target size, by that size (latent H, W): the base pass and
# a Hires. fix pass encode their conditioning (and so their references) before either samples, and
# the model picks the set fitted to the size it samples.
_fitted: dict[str, object] = {"key": None, "by_target": {}}


def remember_fitted(key, target_hw: tuple[int, int], latents: list[torch.Tensor]) -> None:
    if _fitted["key"] != key:
        _fitted["key"] = key
        _fitted["by_target"] = {}
    by_target: dict = _fitted["by_target"]  # type: ignore[assignment]
    by_target[tuple(target_hw)] = list(latents)
    while len(by_target) > 4:
        by_target.pop(next(iter(by_target)))


def clear_fitted() -> None:
    _fitted["key"] = None
    _fitted["by_target"] = {}


def fitted_for(ref_latents: list[torch.Tensor], target_hw: tuple[int, int]) -> list[torch.Tensor] | None:
    """The set fitted to ``target_hw`` when ``ref_latents`` (the references in use) is one of the
    remembered sets; else ``None`` (the model then resizes ``ref_latents`` in latent space)."""

    by_target: dict = _fitted["by_target"]  # type: ignore[assignment]
    if not by_target or not ref_latents:
        return None
    if not any(len(s) == len(ref_latents) and all(a is b for a, b in zip(s, ref_latents, strict=True)) for s in by_target.values()):
        return None
    found = by_target.get(tuple(target_hw))
    if found is None or len(found) != len(ref_latents):
        return None
    th, tw = target_hw
    if any(r.shape[-2] > th or r.shape[-1] > tw for r in found):
        return None
    return found


# endregion

# region positions and attention


def ref_position_ids(bs: int, grids: list[tuple[int, int]], target_grid: tuple[int, int], positions: list[str], *, centred: bool, device) -> list[torch.Tensor]:
    """RoPE ids (bs, gh*gw, 3) of each reference: frame i+1, h/w per comfyui-krea2edit
    (``_imgids`` / ``_imgids_offset`` when ``centred`` / ``_place_refs``)."""

    th, tw = target_grid
    out: list[torch.Tensor] = []
    x0 = float(tw)
    for i, ((gh, gw), mode) in enumerate(zip(grids, positions, strict=True)):
        ids = torch.zeros(gh, gw, 3, device=device, dtype=torch.float32)
        ids[..., 0] = i + 1
        off_h, off_w = (max(0.0, (th - gh) / 2), max(0.0, (tw - gw) / 2)) if centred else (0.0, 0.0)
        ids[..., 1] = (torch.arange(gh, device=device, dtype=torch.float32) + off_h)[:, None]
        ids[..., 2] = (torch.arange(gw, device=device, dtype=torch.float32) + off_w)[None, :]
        if mode == "beside":
            ids[..., 2] = ids[..., 2] - ids[..., 2].min() + x0
            x0 = float(ids[..., 2].max()) + 1.0
        elif mode == "bag of features":
            ids[..., 1] = (th - 1) / 2.0
            ids[..., 2] = (tw - 1) / 2.0
        out.append(ids.reshape(1, gh * gw, 3).repeat(bs, 1, 1))
    return out


def ref_attn_bias(boosts: list[float], txtlen: int, ref_lens: list[int], tgtlen: int, device, dtype) -> torch.Tensor | None:
    """The additive attention bias (1, 1, L, L) of ``[text | refs | target]``: ``log(boost)`` on the
    target rows of each boosted reference's columns; ``None`` when no reference is boosted."""

    if all(b == 1.0 for b in boosts):
        return None
    rows0 = txtlen + sum(ref_lens)
    length = rows0 + tgtlen
    bias = torch.zeros(1, 1, length, length, device=device, dtype=dtype)
    off = txtlen
    for b, n in zip(boosts, ref_lens, strict=True):
        if b != 1.0:
            bias[:, :, rows0:, off : off + n] = math.log(max(b, 1e-4))
        off += n
    return bias


# endregion
