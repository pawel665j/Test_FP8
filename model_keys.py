#!/usr/bin/env python3
"""model_keys.py — state_dict utilities (remap, split, dtype).

Этот модуль занимается тем, что происходит ПОСЛЕ загрузки весов:
- parse_dtype / get_auto_dtype — строка → torch.dtype
- remap_key / remap_vae_keys — переименование ключей
- split_state_dict_by_component — разделение по GPU
- normalize_vae_state_dict — нормализация VAE state_dict
- detect_sdxl_from_weights — SDXL detection по заголовку (keys-based)
- detect_from_keys — анализ загруженного state_dict

Фасад model_detector.py импортирует всё отсюда и из model_probe.py.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import torch
except Exception:
    torch = None

# ============================================================================
# dtype utilities
# ============================================================================

_DTYPE_MAP = {
    "float32": torch.float32 if torch else "torch.float32",
    "float16": torch.float16 if torch else "torch.float16",
    "half": torch.float16 if torch else "torch.float16",
    "bfloat16": torch.bfloat16 if torch else "torch.bfloat16",
    "bf16": torch.bfloat16 if torch else "torch.bfloat16",
    "float8_e4m3fn": torch.float8_e4m3fn if torch else "torch.float8_e4m3fn",
    "float8_e5m2": torch.float8_e5m2 if torch else "torch.float8_e5m2",
    "auto": "auto",
}


def parse_dtype(dtype_str: str) -> "torch.dtype":
    """Конвертирует строку ('float16', 'bfloat16', 'auto') → torch.dtype.
    
    Args:
        dtype_str: Строка типа 'float16', 'bfloat16', 'float32', 'auto'
        
    Returns:
        torch.dtype или torch.float16 по умолчанию
        
    Raises:
        RuntimeError: Если torch не установлен
        ValueError: Если строка не распознана
    """
    if torch is None:
        raise RuntimeError("torch не установлен")
    
    return {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }.get(dtype_str.lower().strip(), torch.float16)


def detect_model_format(model_path, force_fp32: bool = False) -> tuple:
    """Определяет dtype вычислений из dtype хранения в safetensors заголовке.
    
    НЕ зависит от имени файла или размера. Смотрит только на dtype тензоров.
    
    Args:
        model_path: Путь к .safetensors файлу
        force_fp32: Принудительно float32
        
    Returns:
        (dtype_str, reason, size_gb)
        
    Примеры:
        FP8 веса -> bf16 compute (через _scaled_mm)
        BF16 веса -> bf16 compute
        FP16 веса -> fp16 compute
        FP32 веса -> bf16 compute (если карта умеет)
    """
    import json
    import struct
    
    # Локальная копия detect_quant_from_header — без импорта из model_probe
    QUANT_DTYPES = {
        "F8_E4M3": "fp8",
        "F8_E5M2": "fp8",
        "NF4": "nf4",
        "INT8": "int8",
    }
    
    def _dq(hdr):
        for key, val in hdr.items():
            dtype = val.get("dtype", "")
            if dtype in QUANT_DTYPES:
                return QUANT_DTYPES[dtype]
        return None
    
    model_path = Path(model_path)
    size_gb = model_path.stat().st_size / 1024**3
    
    if force_fp32:
        return "float32", f"forced float32 ({size_gb:.1f}GB)", size_gb
    
    try:
        # Локальный read_header — без импорта из model_probe
        with model_path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n))
        
        # Считаем dtype тензоров
        dtype_counts: dict = {}
        for key, val in hdr.items():
            dt = val.get("dtype", "")
            if dt:
                dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
        
        # Проверяем quantization по dtype (не по имени!)
        quant = _dq(hdr)
        
        # FP8 веса -> bf16 compute
        if quant == "fp8":
            fp8_count = dtype_counts.get("F8_E4M3", 0) + dtype_counts.get("F8_E5M2", 0)
            total = sum(dtype_counts.values())
            if fp8_count > total * 0.01:  # >1% FP8 тензоров
                return "bfloat16", f"fp8 weights + bf16 compute ({size_gb:.1f}GB)", size_gb
        
        # Проверяем основные dtype
        if dtype_counts.get("BF16", 0) > 0:
            return "bfloat16", f"weights BF16 ({size_gb:.1f}GB)", size_gb
        
        if dtype_counts.get("F16", 0) > 0:
            return "float16", f"weights FP16 ({size_gb:.1f}GB)", size_gb
        
        # FP32 или неизвестный -> bf16 (если карта умеет)
        if dtype_counts.get("F32", 0) > 0:
            return "bfloat16", f"weights FP32 -> bf16 ({size_gb:.1f}GB)", size_gb
        
        # Fallback на GPU capability
        return "auto", f"unknown dtype, using GPU auto ({size_gb:.1f}GB)", size_gb
        
    except Exception as ex:
        print(f"DEBUG EXCEPTION: {ex}")
        import traceback
        traceback.print_exc()
        # Fallback: используем GPU capability
        return "auto", f"header read failed, using GPU auto", size_gb


def get_auto_dtype(model_path=None, force_fp32: bool = False) -> "torch.dtype":
    """Авто-определение dtype на основе dtype хранения в safetensors.
    
    Переписан на новый движок: НЕ зависит от имени/размера файла.
    Смотрит на dtype тензоров в заголовке safetensors.
    
    Args:
        model_path: Путь к .safetensors файлу (для чтения заголовка)
        force_fp32: Принудительно float32
        
    Returns:
        torch.dtype
        
    Примеры:
        FP8 Klein 9B -> bfloat16 (через _scaled_mm)
        BF16 Flux -> bfloat16
        FP16 SDXL -> float16
    """
    if force_fp32:
        return torch.float32
    
    if model_path is not None:
        # Пробуем определить из заголовка
        dtype_str, reason, _ = detect_model_format(model_path, force_fp32)
        
        if dtype_str != "auto":
            return parse_dtype(dtype_str)
        
        # Fallback: если не определили из заголовка — используем GPU capability
    
    # Fallback на GPU capability (старая логика)
    if torch is not None and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8:  # Ampere+ (RTX 30xx, 40xx, 50xx)
            return torch.bfloat16
    
    return torch.float16


# ============================================================================
# Key remapping utilities (заготовки)
# ============================================================================

def remap_key(key: str, prefix_map: dict) -> str:
    """Переименование ключа: заменяет старые префиксы на новые.
    
    Args:
        key: Исходный ключ state_dict
        prefix_map: Mapping {старый_префикс: новый_префикс}
        
    Returns:
        Переименованный ключ
        
    Example:
        >>> remap_key("model.diffusion_model.input_blocks.0.0.weight",
        ...           {"model.diffusion_model.": "model."})
        "model.input_blocks.0.0.weight"
    """
    for old_pfx, new_pfx in prefix_map.items():
        if key.startswith(old_pfx):
            return new_pfx + key[len(old_pfx):]
    return key


def remap_vae_keys(state_dict: dict, old_prefix: str = "vae.", new_prefix: str = "first_stage_model.") -> dict:
    """Ремап ключей VAE state_dict.
    
    Args:
        state_dict: Словарь весов VAE
        old_prefix: Старый префикс (по умолчанию "vae.")
        new_prefix: Новый префикс (по умолчанию "first_stage_model.")
        
    Returns:
        Новый state_dict с переименованными ключами
    """
    remapped = {}
    for key, value in state_dict.items():
        new_key = remap_key(key, {old_prefix: new_prefix})
        remapped[new_key] = value
    return remapped


# ============================================================================
# State dict splitting (заготовки)
# ============================================================================

def split_state_dict_by_component(
    state_dict: dict,
    component_prefixes: dict
) -> dict:
    """Разделяет state_dict на компоненты по префиксам.
    
    Args:
        state_dict: Полный state_dict
        component_prefixes: Mapping {именование_компонента: (префикс1, префикс2, ...)}
        
    Returns:
        Mapping {имя_компонента: sub_state_dict}
        
    Example:
        >>> split_state_dict_by_component(sd, {
        ...     "text_encoder": ("text_model.", "clip."),
        ...     "dit": ("double_blocks.", "single_blocks."),
        ... })
    """
    split = {name: {} for name in component_prefixes}
    for key, value in state_dict.items():
        placed = False
        for name, prefixes in component_prefixes.items():
            if any(key.startswith(pfx) for pfx in prefixes):
                split[name][key] = value
                placed = True
                break
        if not placed:
            split["_unplaced"][key] = value if "_unplaced" in split else {"_unplaced": {}}
    return split


def normalize_vae_state_dict(state_dict: dict) -> dict:
    """Нормализация VAE state_dict: приведение к формату diffusers.
    
    Diffusers ожидает префикс "first_stage_model." вместо "vae.".
    
    Args:
        state_dict: Исходный state_dict VAE
        
    Returns:
        Нормализованный state_dict
    """
    return remap_vae_keys(state_dict, old_prefix="vae.", new_prefix="first_stage_model.")


# ============================================================================
# detect_sdxl_from_weights — keys-based detection
# ============================================================================

def detect_sdxl_from_weights(model_path) -> bool:
    """Определяет SDXL по ключам в заголовке safetensors.
    
    SDXL: up_blocks + conditioner/embedders
    SD 1.5: input_blocks + output_blocks + middle_block, NO up_blocks
    
    Args:
        model_path: Путь к .safetensors файлу
        
    Returns:
        True если это SDXL
    """
    try:
        import json
        import struct
        
        model_path = Path(model_path)
        with model_path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n))
        
        keys = hdr.keys()
        # SDXL: up_blocks + conditioner embedders
        has_up_blocks = any(k.startswith("model.diffusion_model.up_blocks.") for k in keys)
        has_conditioner = any("conditioner" in k or "embedders" in k for k in keys)
        return has_up_blocks and has_conditioner
    except Exception:
        return False


# ============================================================================
# detect_from_keys — analysis of loaded state_dict
# ============================================================================

def detect_from_keys(state_dict: dict) -> Optional[str]:
    """Определяет тип модели по загруженному state_dict.
    
    Проверяет ключи и их shapes для fingerprint.
    
    Args:
        state_dict: Загруженный state_dict модели
        
    Returns:
        Строка типа модели или None
    """
    keys = list(state_dict.keys())
    if not keys:
        return None
    
    # FLUX.2: double_stream_modulation_img
    if any("double_stream_modulation_img" in k for k in keys):
        return "flux2"
    
    # FLUX.3: flux3_transformer
    if any("flux3_transformer" in k for k in keys):
        return "flux3"
    
    # Krea2: txtfusion + mod.lin
    if any("txtfusion" in k for k in keys) and any("mod.lin" in k for k in keys):
        return "krea2"
    
    # FLUX.1: double_blocks + single_transformer_blocks
    if any("double_blocks" in k for k in keys) and any("single_transformer_blocks" in k for k in keys):
        return "flux"
    
    # SDXL: up_blocks
    if any("up_blocks" in k for k in keys):
        return "sdxl"
    
    # SD 1.5
    if any("input_blocks" in k for k in keys) and any("output_blocks" in k for k in keys):
        return "sd15"
    
    return None


# ============================================================================
# remap_* / split_* — заготовки для будущего
# ============================================================================

def remap_flux_keys(state_dict: dict) -> dict:
    """Ремап ключей для FLUX моделей (заготовка).
    
    Diffusers FLUX pipeline ожидает определённые имена ключей.
    Эта функция будет расширена при необходимости.
    """
    # TODO: добавить реальные маппинги для FLUX
    return state_dict


def split_flux_state_dict(state_dict: dict) -> dict:
    """Разделение FLUX state_dict на компоненты (заготовка).
    
    Возвращает: {"text_encoder": ..., "transformer": ..., "vae": ...}
    """
    # TODO: добавить реальное разделение
    return {"transformer": state_dict}


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    print("model_keys.py — state_dict utilities")
    print(f"  parse_dtype('float16') = {parse_dtype('float16')}")
    print(f"  parse_dtype('bfloat16') = {parse_dtype('bfloat16')}")
    if torch and torch.cuda.is_available():
        print(f"  get_auto_dtype() = {get_auto_dtype()}")
    print("\nState dict utilities (stubs):")
    print("  remap_key(), remap_vae_keys(), split_state_dict_by_component()")
    print("  normalize_vae_state_dict(), detect_from_keys()")
