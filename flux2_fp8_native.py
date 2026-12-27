"""flux2_fp8_native.py — настоящий FP8-инференс Flux2 на Blackwell.
FP8 веса + родные scales → scaled_mm через quant_runtime.build_linear.
inject обкатан на Krea2 (quant_loader) — переиспользуем как есть."""
from __future__ import annotations
import time
import torch
from diffusers import Flux2Transformer2DModel
from colors import info
from convert_fp8_checkpoint import convert_checkpoint_native
from quant_loader import inject


def load_transformer_fp8(config, fp8_path, device="cuda:0"):
    t0 = time.perf_counter()
    sd = convert_checkpoint_native(fp8_path)      # без декванта, без записи на диск
    with torch.device("meta"):                    # 0 RAM на создание
        model = Flux2Transformer2DModel.from_config(config)
    stats, missing, unexpected, leftover = inject(
        model, sd, device, native_fp4=False, compute_dtype=torch.bfloat16)
    del sd
    if leftover:
        raise RuntimeError(f"FP8-веса не нашли свой модуль: {leftover[:8]}")
    if unexpected:
        raise RuntimeError(f"лишние ключи в чекпойнте: {unexpected[:8]}")
    model.to(device)                              # plain bf16 cpu→gpu; fp8 уже на gpu
    info(f"FP8 native: {stats['fp8']} scaled_mm Linear, plain={stats['plain_loaded']}, "
         f"загрузка {time.perf_counter()-t0:.1f}s")
    return model
