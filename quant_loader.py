r"""quant_loader.py — grouping weight/scale/scale_2 + инжект FP8/NVFP4 модулей.
  python quant_loader.py --file "S:\...\krea2_turbo_fp8_scaled.safetensors" --dry
"""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file
from quant_runtime import build_linear

def split_recipes(sd: dict):
    quant, plain, meta = {}, {}, {}
    for k, v in sd.items():
        if k.endswith(".comfy_quant"):
            meta[k] = v
            continue
        if k.endswith((".weight_scale", ".weight_scale_2", ".input_scale")):
            continue
        if k.endswith(".weight"):
            base = k[:-len(".weight")]
            s, s2 = sd.get(base + ".weight_scale"), sd.get(base + ".weight_scale_2")
            if v.dtype in (torch.float8_e4m3fn, torch.uint8) and (s is not None or s2 is not None):
                quant[base] = (v, s, s2)
                continue
        plain[k] = v
    return quant, plain, meta

def inject(model: nn.Module, sd: dict, device: str,
           native_fp4: bool = True, compute_dtype=torch.bfloat16):
    """model на META. Квант-веса -> сразу на GPU, plain -> assign=True. bf16 не создаём."""
    quant, plain, meta = split_recipes(sd)
    quant_keys = set(quant)                      # до pop — для честного отчёта
    stats = {"fp8": 0, "nvfp4": 0, "skipped_meta": len(meta)}
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            full = f"{name}.{cname}" if name else cname
            if full not in quant:
                continue
            w, s, s2 = quant.pop(full)
            bias = None if child.bias is None else torch.zeros(
                child.bias.shape, dtype=compute_dtype, device=device)
            new = build_linear(w, s, s2, bias, native_fp4)
            setattr(mod, cname, new.to(device))
            stats["nvfp4" if w.dtype == torch.uint8 else "fp8"] += 1
    plain = {k: (v.to(compute_dtype) if v.dtype == torch.float32 else v)
             for k, v in plain.items()}
    missing, unexpected = model.load_state_dict(plain, strict=False, assign=True)
    missing = [m for m in missing if not any(m.startswith(q + ".") for q in quant_keys)]
    stats["plain_loaded"] = len(plain)
    leftover_meta = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    leftover_meta += [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if leftover_meta:
        raise RuntimeError(f"не покрыто чекпойнтом: {leftover_meta[:8]}")
    return stats, missing, unexpected, list(quant)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    sd = load_file(str(a.file))
    q, p, m = split_recipes(sd)
    print(f"quant={len(q)} plain={len(p)} meta={len(m)}")
    for k, v in list(m.items())[:1]:
        print("comfy_quant content:", bytes(v.tolist()).decode(errors="replace"))
    for base, (w, s, s2) in list(q.items())[:3]:
        print(base, w.dtype, tuple(w.shape),
              "scale=", None if s is None else s.item(),
              "scale_2=", None if s2 is None else s2.item())
