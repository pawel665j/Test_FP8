"""HuggingFace Diffusers & Unsloth format support for Krea 2.

Handles:
- complete ``krea/Krea-2-Raw``, ``krea/Krea-2-Turbo``, and ``unsloth/Krea-2-Turbo``
  Diffusers directories (``model_index.json`` + sharded ``transformer/``);
- standalone sharded Krea 2 Diffusers ``transformer/`` directories;
- standalone Diffusers-keyed checkpoints (including ``unsloth/Krea-2-Turbo-FP8``).

Все хелперы локальные — без Forge. Пригодится, если ``from_single_file``
споткнётся на fp8 — нужен деквант + ремаппинг ключей.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from safetensors import safe_open


_DIFFUSERS_INDEX_FILES = ("model_index.json", "config.json")
_INDEX_NAMES = ("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json")


def _read_json(path: Path | str) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_component_sd(directory: str | Path) -> tuple[dict, dict]:
    """Шарды или одиночный safetensors → (state_dict, metadata). Без Forge."""
    root = Path(directory)
    sd: dict[str, torch.Tensor] = {}
    meta: dict = {}
    idx = next((root / n for n in _INDEX_NAMES if (root / n).exists()), None)
    if idx is not None:
        wm = (_read_json(idx) or {}).get("weight_map", {})
        files = sorted({root / s for s in wm.values()})
    else:
        files = sorted(root.glob("*.safetensors"))
    files = [f for f in files if f.exists()]
    if not files:
        return {}, {}
    for f in files:
        sd.update(load_file(str(f)))
    with safe_open(str(files[0]), framework="pt") as f:
        meta = f.metadata() or {}
    return sd, meta


def diffusers_primary_file(directory: str | Path) -> str | None:
    root = Path(directory)
    for name in ("diffusion_pytorch_model.safetensors", "model.safetensors"):
        p = root / name
        if p.exists():
            return str(p)
    files = sorted(root.glob("*.safetensors"))
    return str(files[0]) if files else None


def is_krea2_diffusers_dir(path: str | Path) -> bool:
    """True when ``path`` is a local Diffusers folder for a Krea 2 pipeline."""
    root = Path(path)
    idx = _read_json(root / "model_index.json")
    if not idx or "Krea2" not in str(idx.get("_class_name", "")):
        return False
    tf = idx.get("transformer")
    ok_class = isinstance(tf, (list, tuple)) and tf[-1] == "Krea2Transformer2DModel"
    return ok_class and (root / "transformer").is_dir()


def is_sharded_krea2_transformer_dir(path: str | Path) -> bool:
    """True when ``path`` is a standalone sharded Krea 2 transformer folder."""
    root = Path(path)
    for n in _INDEX_NAMES:
        j = _read_json(root / n)
        wm = (j or {}).get("weight_map")
        if wm:
            return ("text_fusion.projector.weight" in wm
                    and "transformer_blocks.0.scale_shift_table" in wm) or \
                   ("txtfusion.projector.weight" in wm and "blocks.0.mod.lin" in wm)
    return False


def is_diffusers_krea2_transformer(state_dict: dict) -> bool:
    """True for Diffusers ``Krea2Transformer2DModel`` state dicts."""

    has_projector = any(
        _strip_diffusers_prefix(k) == "text_fusion.projector.weight"
        for k in state_dict
    )
    if not has_projector:
        return False
    return any(
        _strip_diffusers_prefix(k).startswith(
            ("transformer_blocks.0.attn.to_q.", "transformer_blocks.0.scale_shift_table")
        )
        for k in state_dict
    )


def load_krea2_transformer_dir(directory: str | Path) -> tuple[dict[str, torch.Tensor], dict]:
    """Только трансформер. VAE/TE берём нативно из diffusers-репо, не тащим сюда."""
    root = Path(directory)
    tf_dir = root / "transformer"
    root = tf_dir if tf_dir.is_dir() else root
    raw, meta = _load_component_sd(root)
    if not raw:
        raise FileNotFoundError(f"нет весов трансформера: {root}")
    sd = (convert_diffusers_krea2_transformer(raw, output_prefix="model.diffusion_model.")
          if is_diffusers_krea2_transformer(raw)
          else {(k if k.startswith("model.diffusion_model.") else f"model.diffusion_model.{k}"): v
                for k, v in raw.items()})
    for n in _DIFFUSERS_INDEX_FILES:
        j = _read_json(Path(directory) / n)
        if j and "is_distilled" in j:
            meta = dict(meta or {})
            meta["krea2_is_distilled"] = str(bool(j["is_distilled"])).lower()
            break
    return sd, meta


# ── Ключи ремаппинга (из исходников diffusers) ──────────────────────────────

_BLOCK_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("attn.to_q.", "attn.wq."),
    ("attn.to_k.", "attn.wk."),
    ("attn.to_v.", "attn.wv."),
    ("attn.to_gate.", "attn.gate."),
    ("attn.to_out.0.", "attn.wo."),
    ("attn.to_out.", "attn.wo."),
    ("attn.norm_q.weight", "attn.qknorm.qnorm.scale"),
    ("attn.norm_k.weight", "attn.qknorm.knorm.scale"),
    ("ff.gate.", "mlp.gate."),
    ("ff.up.", "mlp.up."),
    ("ff.down.", "mlp.down."),
    ("norm1.weight", "prenorm.scale"),
    ("norm2.weight", "postnorm.scale"),
)

_TOP_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("img_in.", "first."),
    ("time_embed.linear_1.", "tmlp.0."),
    ("time_embed.linear_2.", "tmlp.2."),
    ("time_mod_proj.", "tproj.1."),
    ("txt_in.norm.weight", "txtmlp.0.scale"),
    ("txt_in.linear_1.", "txtmlp.1."),
    ("txt_in.linear_2.", "txtmlp.3."),
    ("text_fusion.projector.", "txtfusion.projector."),
    ("final_layer.norm.weight", "last.norm.scale"),
    ("final_layer.scale_shift_table", "last.modulation.lin"),
    ("final_layer.linear.", "last.linear."),
)


def _strip_diffusers_prefix(key: str) -> str:
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def _map_block_rest(rest: str) -> str:
    for src, dst in _BLOCK_KEY_MAP:
        if src.endswith("."):
            if rest.startswith(src):
                return f"{dst}{rest[len(src):]}"
        elif rest == src:
            return dst
    return rest


def convert_diffusers_krea2_transformer(
    state_dict: dict[str, torch.Tensor],
    output_prefix: str = "",
) -> dict[str, torch.Tensor]:
    """Convert Diffusers ``Krea2Transformer2DModel`` keys → native ``SingleStreamDiT`` layout."""

    out: dict[str, torch.Tensor] = {}
    for raw_key, value in state_dict.items():
        key = _strip_diffusers_prefix(raw_key)
        mapped: str | None = None

        if key.startswith("transformer_blocks."):
            parts = key.split(".", 2)
            if len(parts) == 3 and parts[1].isdigit():
                idx, rest = parts[1], parts[2]
                if rest == "scale_shift_table":
                    mapped = f"blocks.{idx}.mod.lin"
                    if value.ndim == 2:
                        value = value.reshape(-1)
                else:
                    mapped = f"blocks.{idx}.{_map_block_rest(rest)}"
        elif key.startswith(("text_fusion.layerwise_blocks.", "text_fusion.refiner_blocks.")):
            parts = key.split(".", 3)
            if len(parts) == 4 and parts[2].isdigit():
                sub, idx, rest = parts[1], parts[2], parts[3]
                mapped = f"txtfusion.{sub}.{idx}.{_map_block_rest(rest)}"
        else:
            for src, dst in _TOP_KEY_MAP:
                if src.endswith("."):
                    if key.startswith(src):
                        mapped = f"{dst}{key[len(src):]}"
                        break
                elif key == src:
                    mapped = dst
                    break

        out[f"{output_prefix}{mapped or key}"] = value
    return out
