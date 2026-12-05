#!/usr/bin/env python3
"""test_krea2.py — двухкартовый pipeline Krea2, без offload, с таймерами.

cuda:0  DiT FP8 (13.15 GB + ~1.5 активации = ~14.7 GB)
cuda:1  Qwen3-VL 4B (4.88 GB) + VAE (0.34 GB)

Архитектура SingleStreamDiT (krea.py):
  features=6144, tdim=256, txtdim=2560
  heads=48, kvheads=12 (GQA 4:1), headdim=128
  multiplier=4 (SwiGLU), layers=28, patch=2, channels=16
  txtlayers=12, txtheads=20, txtkvheads=20
  mod.lin [36864] = 6×6144 adaLN (shift/scale/gate × attn/mlp)
  txtfusion: 2 layerwise + 2 refiner blocks, hidden=2560
  txtmlp: RMSNorm(2560) → Linear(2560→6144) → GELU → Linear(6144→6144)

audit_dit.py: model=430 ckpt=430 | missing=0 unexpected=0 mismatch=0
  → SingleStreamDiT() с дефолтными параметрами ТОЧНО совпадает с чекпойнтом.

Dry-run результаты:
  Animosity: quant=256 FP8 plain=174 meta=256(comfy_quant)
  krea2_turbo: quant=256 FP8 plain=174 meta=0
  scale ~0.0018–0.0075, scale_2=None
"""
from __future__ import annotations
import argparse, json, time, sys, io, weakref
from pathlib import Path

# UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = sys.stdout

import torch
torch.set_float32_matmul_precision("high")

from krea import SingleStreamDiT
from quant_runtime import FP8Linear, build_linear
from quant_loader import split_recipes

# ─── утилиты ────────────────────────────────────────────────────────────────

def section(title, icon="\u25aa"):
    print(f"\n{'='*60}")
    print(f"  {icon} {title}")
    print(f"{'='*60}")

def timing(name, t0):
    print(f"  {name:>40s}  {time.time()-t0:>8.3f}s")

def vram(label, dev=0):
    mb = torch.cuda.memory_allocated(dev) / 1024**2
    total = torch.cuda.get_device_properties(dev).total_memory / 1024**2
    print(f"  {label:>40s}  {mb:>8.1f} MB / {total:>8.1f} MB ({mb/total*100:5.1f}%)")

# ─── фаза 1: инстанцирование модели ─────────────────────────────────────────

def instantiate_model(device):
    """SingleStreamDiT с параметрами из дампа — audit подтвердил: 430=430, 0 mismatch."""
    model = SingleStreamDiT().to(device)
    return model

# ─── фаза 2: загрузка весов + inject FP8 ────────────────────────────────────

def load_and_inject(model, sd_path, device, compute_dtype=torch.bfloat16):
    """Загружает safetensors, inject FP8Linear в нужные слои, load_state_dict для plain."""
    from safetensors.torch import load_file

    sd = load_file(str(sd_path))
    quant, plain, meta = split_recipes(sd)

    # Инжект FP8Linear в Linear-модули
    injected = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if not isinstance(child, torch.nn.Linear):
                continue
            full = f"{name}.{cname}" if name else cname
            if full not in quant:
                continue
            w, s, s2 = quant.pop(full)
            # bias — из plain или None
            bias_sd = plain.get(full + ".bias", None)
            bias = bias_sd.to(device) if bias_sd is not None else None
            new = build_linear(w, s, s2, bias, native_fp4=False)  # native=False пока без тестов
            setattr(mod, cname, new.to(device))
            injected += 1

    # Plain-тензоры: F32 -> compute_dtype, остальное как есть
    plain = {
        k: (v.to(compute_dtype) if v.dtype == torch.float32 else v.to(device))
        for k, v in plain.items()
    }

    # Загружаем plain в модель (RMSNorm.scale, modulation, tmlp и т.д.)
    missing, unexpected = model.load_state_dict(plain, strict=False)

    # Фильтруем: missing = comfy_quant / qknorm.scale — это не ошибки
    real_missing = [m for m in missing if not any(
        m.endswith(s) for s in (".comfy_quant", ".scale", ".qnorm.scale", ".knorm.scale")
    )]

    stats = {
        "injected_fp8": injected,
        "plain_keys": len(plain),
        "meta_comfy_quant": len(meta),
        "missing_real": len(real_missing),
        "unexpected": len(unexpected),
    }
    return stats, list(quant)

# ─── фаза 3: dummy context (Qwen3-VL заменён) ──────────────────────────────

def make_dummy_context(device, seq_len=256):
    """Dummy context [1, seq_len, 2560] — заменяет Qwen3-VL для первого dry-run."""
    return torch.randn(1, seq_len, 2560, device=device, dtype=torch.bfloat16)

# ─── фаза 4: сэмплинг (FlowMatchEuler, karras sigmas) ──────────────────────

def get_flowmatch_sigmas(steps, device="cuda:0"):
    """FlowMatchEulerDiscreteScheduler: sigmas от 1 до 0 (без shift)."""
    sigmas = torch.linspace(1, 0, steps + 1, device=device)[:-1]
    return sigmas

def sample_step(model, x, t, context, cfg_scale=5.5, device="cuda:0"):
    """Один шаг Denoising (uncond + cond, CFG)."""
    # Forward cond
    with torch.no_grad():
        pred_cond = model(x, t, context)

    # Forward uncond — нули
    bs = x.shape[0]
    context_uncond = torch.zeros_like(context)
    with torch.no_grad():
        pred_uncond = model(x, t, context_uncond)

    # CFG
    pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)
    return pred

# ─── main ───────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, required=True,
                    help="safetensors DiT checkpoint")
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--cfg", type=float, default=5.5)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    t0 = time.time()
    section("PHASE 0: INIT")

    # Устройства
    dit_device = "cuda:0"
    te_device = "cuda:1"
    print(f"  DiT    -> {dit_device}")
    print(f"  TE+VAE -> {te_device}")
    print(f"  Checkpoint: {a.file.name}")
    print(f"  Steps: {a.steps}, CFG: {a.cfg}, Size: {a.width}x{a.height}")

    torch.cuda.set_device(dit_device)
    torch.cuda.set_device(te_device)
    torch.manual_seed(a.seed)

    # ─── PHASE 1: Instantiate ───────────────────────────────────────────
    section("PHASE 1: Instantiate SingleStreamDiT")
    t1 = time.time()
    model = instantiate_model(dit_device)
    params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"  Parameters: {params:.1f}B")
    vram("DiT parameters", dit_device)
    timing("Instantiate", t1)

    # ─── PHASE 2: Load + Inject FP8 ─────────────────────────────────────
    section("PHASE 2: Load weights + inject FP8Linear")
    t2 = time.time()
    stats, quant_keys = load_and_inject(model, a.file, dit_device)
    for k, v in stats.items():
        print(f"  {k:>30s}  {v}")
    vram("DiT after load", dit_device)
    timing("Load + inject", t2)

    # ─── PHASE 3: Dummy context ─────────────────────────────────────────
    section("PHASE 3: Dummy context (Qwen3-VL placeholder)")
    t3 = time.time()
    context = make_dummy_context(te_device, seq_len=256)
    vram("Context", te_device)
    timing("Context", t3)

    # ─── PHASE 4: Denoising loop ────────────────────────────────────────
    section("PHASE 4: Denoising loop (FlowMatchEuler, CFG=5.5)")
    t4 = time.time()

    bs, channels, H, W = 1, 16, a.height, a.width
    latent_h, latent_w = H // 8, W // 8
    x = torch.randn(bs, channels, latent_h, latent_w, device=dit_device)

    sigmas = get_flowmatch_sigmas(a.steps, dit_device)

    for step, sigma in enumerate(sigmas):
        t = sigma.unsqueeze(0)
        pred = sample_step(model, x, t, context, a.cfg, dit_device)
        # Euler step: x = x + sigma * pred
        x = x + sigma * pred
        if step % 7 == 0 or step == a.steps - 1:
            print(f"  Step {step+1:3d}/{a.steps}  sigma={sigma.item():.4f}")

    timing("Denoising loop", t4)

    # ─── PHASE 5: Unpatchify ────────────────────────────────────────────
    section("PHASE 5: Unpatchify → latent output")
    t5 = time.time()

    # x уже в latent space [bs, 16, H, W] после unpatchify внутри model.forward()
    print(f"  Latents shape: {x.shape}")
    vram("Latents", dit_device)
    timing("Unpatchify", t5)

    # ─── ИТОГ ───────────────────────────────────────────────────────────
    total = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  COMPLETED in {total:.2f}s")
    print(f"{'='*60}")
    print(f"  DiT VRAM: {torch.cuda.memory_allocated(dit_device)/1024**2:.0f} MB")
    print(f"  TE VRAM:  {torch.cuda.memory_allocated(te_device)/1024**2:.0f} MB")

if __name__ == "__main__":
    main()
