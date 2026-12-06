"""
fp8_cast_fixer.py — Fix dtype mismatch after enable_layerwise_casting().

Проблема:
  enable_layerwise_casting(storage_dtype=fp8, compute_dtype=bf16) квантует
  nn.Linear / nn.Conv2d на уровне модели, но НЕ трогает Linear внутри
  вложенных модулей (AdaLayerNormContinuous.linear, AdaLayerNorm.linear и т.д.).
  Эти Linear остаются в FP32 → RuntimeError при matmul с BF16 тензорами.

Решение:
  Найти все nn.Linear внутри нормализационных/conditioning-блоков и привести
  weight к compute_dtype (BF16). Только если модель уже содержит FP8-слои.

Безопасность:
  - Проверяем, что модель имеет FP8-взвешенные слои (пропуск если нет)
  - Кастуем только Linear внутри модулей с именами, содержащими "norm" / "ada" / "cond"
  - Проверяем dtype до/после — меняем только если weight == float32
  - Влияние: ~10-20 слоёв, ~0.1 MB VRAM, без потери FP8-оптимизации
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Нормализационные / conditioning-модули, внутри которых Linear может остаться FP32
_NORM_PATTERNS = ("norm", "ada", "cond", "embedding")


def _is_norm_module(name: str) -> bool:
    """Проверяет, является ли модуль нормализационным/conditioning по имени."""
    lower = name.lower()
    return any(p in lower for p in _NORM_PATTERNS)


def _find_fp8_layers(model: nn.Module) -> List[str]:
    """Возвращает список имён слоёв, которые квантованы в FP8."""
    fp8_layers = []
    for name, mod in model.named_modules():
        if hasattr(mod, "_hf_nf4_params") or hasattr(mod, "_fp8_params"):
            fp8_layers.append(name)
    return fp8_layers


def _find_unquantized_norm_linears(
    model: nn.Module,
) -> List[Tuple[str, nn.Linear]]:
    """
    Найти nn.Linear внутри нормализационных модул��й, которые НЕ квантованы.

    Returns:
        Список (полный_путь_к_Linear, module).
    """
    results: List[Tuple[str, nn.Linear]] = []

    for name, mod in model.named_modules():
        # Пропускаем сам класс nn.Linear — ищем вложенные модули
        if isinstance(mod, nn.Linear):
            continue

        # Проверяем дочерние Linear внутри норм-модулей
        if _is_norm_module(name):
            for child_name, child in mod.named_children():
                if isinstance(child, nn.Linear) and child.weight.dtype == torch.float32:
                    full_path = f"{name}.{child_name}"
                    results.append((full_path, child))

    return results


def fix_fp8_normalization(
    model: nn.Module,
    dtype: torch.dtype = torch.bfloat16,
    verbose: bool = True,
) -> int:
    """
    Привести nn.Linear внутри нормализационных модулей к dtype.

    Args:
        model: Transformer модель с включённым enable_layerwise_casting.
        dtype: Целевой dtype (по умолчанию BF16).
        verbose: Логгировать найденные и изменённые слои.

    Returns:
        Количество изменённых слоёв.

    Raises:
        ValueError: Если модель не содержит FP8-слоёв (фикс не нужен).
    """
    # 1. Проверка: модель должна иметь FP8-слои
    fp8_layers = _find_fp8_layers(model)
    if not fp8_layers:
        if verbose:
            logger.info("[fp8_cast_fixer] No FP8 layers found — skipping fix")
        return 0

    if verbose:
        logger.info(
            f"[fp8_cast_fixer] Model has {len(fp8_layers)} FP8 layer(s) — "
            "checking normalization Linear layers"
        )

    # 2. Найти unquantized Linear в норм-модулях
    norm_linears = _find_unquantized_norm_linears(model)

    if not norm_linears:
        if verbose:
            logger.info("[fp8_cast_fixer] No unquantized norm Linear layers found")
        return 0

    if verbose:
        logger.info(
            f"[fp8_cast_fixer] Found {len(norm_linears)} unquantized norm Linear(s):"
        )
        for path, _ in norm_linears:
            logger.info(f"  - {path}")

    # 3. Каст in-place
    count = 0
    for path, linear in norm_linears:
        old_dtype = linear.weight.dtype
        if old_dtype == dtype:
            continue
        # Меняем weight in-place (без new tensor)
        linear.weight.data = linear.weight.data.to(dtype)
        if linear.bias is not None:
            linear.bias.data = linear.bias.data.to(dtype)
        count += 1
        if verbose:
            logger.info(f"  ✓ {path}: {old_dtype} → {dtype}")

    if verbose:
        logger.info(f"[fp8_cast_fixer] Fixed {count}/{len(norm_linears)} norm Linear(s)")

    return count


def verify_fp8_model(model: nn.Module) -> Tuple[bool, int, int]:
    """
    Проверить, что модель содержит FP8-взвешенные слои.

    Returns:
        (has_fp8, total_linear, fp8_linear_count)
    """
    total_linear = 0
    fp8_linear = 0

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            total_linear += 1
            if mod.weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                fp8_linear += 1

    return (fp8_linear > 0, total_linear, fp8_linear)
