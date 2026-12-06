"""
fp8_cast_fixer.py — страховка dtype после enable_layerwise_casting().

diffusers пропускает модули по паттерну ("pos_embed", "norm", "^proj_out$"),
их веса остаются FP32, а вход приходит BF16 -> RuntimeError в matmul.
Кастуем ТОЛЬКО FP32-веса внутри norm-модулей и ТОЛЬКО если модель уже FP8.
"""
from __future__ import annotations

import logging
from typing import List, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_NORM_PATTERNS = ("norm",)


def verify_fp8_model(model: nn.Module) -> Tuple[bool, int, int]:
    """(has_fp8, total_linear, fp8_linear) — детект по dtype, не по атрибутам."""
    total = fp8 = 0
    for mod in model.modules():
        if isinstance(mod, (nn.Linear, nn.Conv2d)):
            total += 1
            if mod.weight is not None and mod.weight.dtype in _FP8_DTYPES:
                fp8 += 1
    return (fp8 > 0, total, fp8)


def find_normalization_layers(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """norm-модули + все Linear внутри них (любая глубина), без дублей."""
    found = {}
    for name, mod in model.named_modules():
        if not any(p in name.lower() for p in _NORM_PATTERNS):
            continue
        # сам модуль: RMSNorm.weight / LayerNorm.weight
        if getattr(mod, "weight", None) is not None:
            found[id(mod)] = (name, mod)
        # вложенные Linear: AdaLayerNormContinuous.linear
        for sub_name, sub in mod.named_modules():
            if isinstance(sub, nn.Linear):
                path = f"{name}.{sub_name}" if sub_name else name
                found[id(sub)] = (path, sub)
    return list(found.values())


def cast_to_dtype(model, target_dtype=torch.bfloat16, safe=True, verbose=True) -> int:
    if safe:
        has_fp8, total, fp8 = verify_fp8_model(model)
        if not has_fp8:
            if verbose:
                logger.info("[fp8_fixer] нет FP8-слоёв (%d Linear) — пропуск", total)
            return 0
        if verbose:
            logger.info("[fp8_fixer] FP8: %d/%d Linear", fp8, total)

    changed = 0
    for path, mod in find_normalization_layers(model):
        for attr in ("weight", "bias"):
            p = getattr(mod, attr, None)
            if p is None or p.dtype != torch.float32:
                continue
            p.data = p.data.to(target_dtype)
            changed += 1
            if verbose:
                logger.info("  ✓ %s.%s: fp32 → %s", path, attr, target_dtype)
    return changed


def fix_fp8_normalization(model, dtype=torch.bfloat16, verbose=True) -> int:
    return cast_to_dtype(model, dtype, safe=True, verbose=verbose)
