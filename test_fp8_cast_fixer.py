#!/usr/bin/env python3
"""Тест fp8_cast_fixer.py без GPU — проверяет логику поиска."""

import torch
import torch.nn as nn
from fp8_cast_fixer import (
    _is_norm_module,
    _find_unquantized_norm_linears,
    verify_fp8_model,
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


def test_is_norm_module():
    assert _is_norm_module("norm1") is True
    assert _is_norm_module("ada_layer_norm") is True
    assert _is_norm_module("conditioning_embedding") is True
    assert _is_norm_module("transformer.block1") is False
    assert _is_norm_module("out") is False
    print("[OK] _is_norm_module")


def test_find_linears():
    model = MockTransformer()
    linears = _find_unquantized_norm_linears(model)
    
    # Должны найти 2 Linear внутри norm1 и norm2
    assert len(linears) == 2, f"Expected 2, got {len(linears)}"
    
    paths = [p for p, _ in linears]
    assert "norm1.linear" in paths
    assert "norm2.linear" in paths
    
    # Оба должны быть FP32
    for _, lin in linears:
        assert lin.weight.dtype == torch.float32
    
    print(f"[OK] _find_unquantized_norm_linears (found {len(linears)})")


def test_verify_fp8():
    model = MockTransformer()
    has_fp8, total, fp8_count = verify_fp8_model(model)
    # Mock-модель без FP8
    assert has_fp8 is False
    assert total == 4  # block1, norm1.linear, norm2.linear, out
    print("[OK] verify_fp8_model (no FP8)")


if __name__ == "__main__":
    test_is_norm_module()
    test_find_linears()
    test_verify_fp8()
    print("\n[OK] All tests passed")
