#!/usr/bin/env python3
"""Тест fp8_cast_fixer.py без GPU — проверяет логику поиска."""

import torch
import torch.nn as nn
from fp8_cast_fixer import (
    verify_fp8_model,
    find_normalization_layers,
    cast_to_dtype,
)


class MockNormWithLinear(nn.Module):
    """Имитация AdaLayerNormContinuous с FP32 Linear."""
    def __init__(self):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(64, 128)  # FP32 — не квантован


class MockTransformer(nn.Module):
    """Имитация FLUX.2 transformer с FP8 + норм-модулями."""
    def __init__(self):
        super().__init__()
        # Обычный Linear (будет квантован layerwise_casting)
        self.block1 = nn.Linear(128, 128)
        # Норм-модуль с FP32 Linear (проблема)
        self.norm1 = MockNormWithLinear()
        self.norm2 = MockNormWithLinear()
        # Ещё один обычный Linear
        self.out = nn.Linear(128, 128)


class MockFP8Transformer(nn.Module):
    """Имитация transformer с FP8 weight (dtype=fp8_e4m3fn)."""
    def __init__(self):
        super().__init__()
        # FP8 Linear
        self.block1 = nn.Linear(128, 128)
        self.block1.weight.data = self.block1.weight.data.to(torch.float8_e4m3fn)
        # Норм-модуль с FP32 Linear (проблема)
        self.norm1 = MockNormWithLinear()
        self.norm2 = MockNormWithLinear()
        self.out = nn.Linear(128, 128)


def test_verify_fp8_no_fp8():
    model = MockTransformer()
    has_fp8, total, fp8_count = verify_fp8_model(model)
    assert has_fp8 is False
    assert total == 4
    assert fp8_count == 0
    print("[OK] verify_fp8_model (no FP8)")


def test_verify_fp8_with_fp8():
    model = MockFP8Transformer()
    has_fp8, total, fp8_count = verify_fp8_model(model)
    assert has_fp8 is True
    assert total == 4
    assert fp8_count == 1
    print("[OK] verify_fp8_model (has FP8)")


def test_find_normalization_layers():
    model = MockFP8Transformer()
    layers = find_normalization_layers(model)
    
    # MockNormWithLinear не имеет .weight → ищем только вложенные Linear
    paths = [p for p, _ in layers]
    assert "norm1.linear" in paths
    assert "norm2.linear" in paths
    print(f"[OK] find_normalization_layers (found {len(layers)}: {paths})")


def test_cast_to_dtype():
    model = MockFP8Transformer()
    
    # Проверяем что norm1.linear.weight == FP32 до
    assert model.norm1.linear.weight.dtype == torch.float32
    
    changed = cast_to_dtype(model, torch.bfloat16, safe=True, verbose=False)
    
    # Должен изменить weight и bias norm1.linear и norm2.linear
    assert changed == 4  # 2 модуля × 2 атрибута (weight + bias)
    assert model.norm1.linear.weight.dtype == torch.bfloat16
    assert model.norm2.linear.weight.dtype == torch.bfloat16
    print(f"[OK] cast_to_dtype (changed {changed})")


def test_cast_to_dtype_no_fp8_skip():
    model = MockTransformer()  # без FP8
    changed = cast_to_dtype(model, torch.bfloat16, safe=True, verbose=False)
    assert changed == 0  # должен пропустить
    print("[OK] cast_to_dtype skipped (no FP8)")


if __name__ == "__main__":
    test_verify_fp8_no_fp8()
    test_verify_fp8_with_fp8()
    test_find_normalization_layers()
    test_cast_to_dtype()
    test_cast_to_dtype_no_fp8_skip()
    print("\n[OK] All tests passed")
