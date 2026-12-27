"""convert_fp8_checkpoint.py — потоковый remap FP8 (Comfy/BFL) → diffusers Flux2.
Без копии на диск: safe_open читает по тензору, результат — state_dict в RAM."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Dict
import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

_SKIP = (".weight_scale", ".weight_scale_2", ".input_scale", ".comfy_quant")
_SKIP_NATIVE = ("norm", "modulation", "time_guidance_embed",
                "x_embedder", "context_embedder", "proj_out", "pos_embed")

_DOUBLE = {
    "img_attn.qkv.weight": ("attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight"),
    "img_attn.proj.weight": ("attn.to_out.0.weight",),
    "img_mlp.0.weight": ("ff.linear_in.weight",),
    "img_mlp.2.weight": ("ff.linear_out.weight",),
    "txt_attn.qkv.weight": ("attn.add_q_proj.weight", "attn.add_k_proj.weight", "attn.add_v_proj.weight"),
    "txt_attn.proj.weight": ("attn.to_add_out.weight",),
    "txt_mlp.0.weight": ("ff_context.linear_in.weight",),
    "txt_mlp.2.weight": ("ff_context.linear_out.weight",),
    "img_attn.norm.query_norm.scale": ("attn.norm_q.weight",),
    "img_attn.norm.key_norm.scale": ("attn.norm_k.weight",),
    "txt_attn.norm.query_norm.scale": ("attn.norm_added_q.weight",),
    "txt_attn.norm.key_norm.scale": ("attn.norm_added_k.weight",),
}
_SINGLE = {
    "linear1.weight": ("attn.to_qkv_mlp_proj.weight",),
    "linear2.weight": ("attn.to_out.weight",),
    "norm.query_norm.scale": ("attn.norm_q.weight",),
    "norm.key_norm.scale": ("attn.norm_k.weight",),
}
_GLOBAL = {
    "img_in.weight": "x_embedder.weight",
    "txt_in.weight": "context_embedder.weight",
    "time_in.in_layer.weight": "time_guidance_embed.timestep_embedder.linear_1.weight",
    "time_in.out_layer.weight": "time_guidance_embed.timestep_embedder.linear_2.weight",
    "double_stream_modulation_img.lin.weight": "double_stream_modulation_img.linear.weight",
    "double_stream_modulation_txt.lin.weight": "double_stream_modulation_txt.linear.weight",
    "single_stream_modulation.lin.weight": "single_stream_modulation.linear.weight",
    "final_layer.adaLN_modulation.1.weight": "norm_out.linear.weight",
    "final_layer.linear.weight": "proj_out.weight",
}

def _to_bf16(w: torch.Tensor, w_scale: torch.Tensor | None) -> torch.Tensor:
    if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) or w_scale is not None:
        x = w.float()
        if w_scale is not None:
            x = x * w_scale.float()   # input_scale к весам НЕ применяется (как у тебя)
        return x.to(torch.bfloat16)
    return w.to(torch.bfloat16)

def convert_checkpoint(fp8_path, output_path=None) -> Dict[str, torch.Tensor]:
    fp8_path = Path(fp8_path)
    if not fp8_path.exists():
        raise FileNotFoundError(fp8_path)
    out: Dict[str, torch.Tensor] = {}
    with safe_open(str(fp8_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())

        def wscale(key):
            k = key[:-len(".weight")] + ".weight_scale"
            return f.get_tensor(k) if k in keys else None

        for key in sorted(keys):
            if key.endswith(_SKIP):
                continue
            if key.startswith(("double_blocks.", "single_blocks.")):
                head, num, suffix = key.split(".", 2)
                dbl = head == "double_blocks"
                table = _DOUBLE if dbl else _SINGLE
                prefix = f"{'transformer_blocks' if dbl else 'single_transformer_blocks'}.{num}"
                targets = table.get(suffix)
                if targets is None:
                    logger.warning("неизвестный ключ: %s", key); continue
                w = f.get_tensor(key)
                if suffix.endswith(".scale"):          # нормы — как есть
                    out[f"{prefix}.{targets[0]}"] = w
                    continue
                w = _to_bf16(w, wscale(key))
                if len(targets) == 3:                  # qkv → q/k/v (трети по строкам)
                    for dst, part in zip(targets, w.chunk(3, dim=0)):
                        out[f"{prefix}.{dst}"] = part.contiguous()
                else:
                    out[f"{prefix}.{targets[0]}"] = w
                continue
            dst = _GLOBAL.get(key)
            if dst is None:
                logger.warning("неизвестный ключ: %s", key); continue
            w = f.get_tensor(key)
            if key == "final_layer.adaLN_modulation.1.weight":
                shift, scale = w.float().chunk(2, dim=0)   # BFL (shift,scale) → diffusers (scale,shift)
                w = torch.cat([scale, shift], dim=0)
            out[dst] = _to_bf16(w, wscale(key))
    logger.info("Remapped %d tensors (streaming, no disk copy)", len(out))
    if output_path is not None:
        save_file(out, str(output_path))
    return out


def convert_checkpoint_native(fp8_path) -> Dict[str, torch.Tensor]:
    """FP8 (Comfy/BFL) → diffusers state_dict БЕЗ декванта.
    Квантованные Linear остаются FP8 + .weight_scale, skip-модули → BF16.
    Формат совместим с quant_loader.split_recipes/inject."""
    fp8_path = Path(fp8_path)
    if not fp8_path.exists():
        raise FileNotFoundError(fp8_path)
    out: Dict[str, torch.Tensor] = {}

    def keep_fp8(dst):
        return not any(s in dst for s in _SKIP_NATIVE)

    with safe_open(str(fp8_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())

        def wscale(key):
            k = key[:-len(".weight")] + ".weight_scale"
            return f.get_tensor(k) if k in keys else None

        def emit(dst, w, s):
            if s is not None and keep_fp8(dst):
                out[dst] = w                                        # FP8 как есть
                out[dst[:-len(".weight")] + ".weight_scale"] = s    # родной scale
            else:
                out[dst] = _to_bf16(w, s)                           # skip / без scale → bf16

        for key in sorted(keys):
            if key.endswith(_SKIP):
                continue
            if key.startswith(("double_blocks.", "single_blocks.")):
                head, num, suffix = key.split(".", 2)
                dbl = head == "double_blocks"
                targets = (_DOUBLE if dbl else _SINGLE).get(suffix)
                if targets is None:
                    logger.warning("неизвестный ключ: %s", key); continue
                prefix = f"{'transformer_blocks' if dbl else 'single_transformer_blocks'}.{num}"
                w = f.get_tensor(key)
                if suffix.endswith(".scale"):                       # нормы как есть
                    out[f"{prefix}.{targets[0]}"] = w
                    continue
                s = wscale(key)
                if len(targets) == 3:                               # qkv: режем ПРЯМО fp8, без декванта
                    for dst, part in zip(targets, w.chunk(3, dim=0)):
                        emit(f"{prefix}.{dst}", part.contiguous(), s)
                else:
                    emit(f"{prefix}.{targets[0]}", w, s)
                continue
            dst = _GLOBAL.get(key)
            if dst is None:
                logger.warning("неизвестный ключ: %s", key); continue
            w = f.get_tensor(key)
            if key == "final_layer.adaLN_modulation.1.weight":
                shift, scale = w.float().chunk(2, dim=0)
                emit(dst, torch.cat([scale, shift], dim=0), None)
            else:
                emit(dst, w, wscale(key))
    n_q = sum(1 for k in out if k.endswith(".weight_scale"))
    logger.info("Native remap: %d FP8 linear, %d plain, 0 байт на диск", n_q, len(out) - 2 * n_q)
    return out


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    convert_checkpoint(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
