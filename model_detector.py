#!/usr/bin/env python3
"""model_detector.py — фасад: объединяет model_probe + model_keys.

Публичный API:
    probe_file(), probe_gpu() — из model_probe (fingerprint/RULES)
    detect_model_type(), detect_quantization() — convenience wrappers
    detect_sdxl_from_weights() — из model_keys (keys-based)
    parse_dtype(), get_auto_dtype() — из model_keys (dtype utils)
    RULES, fingerprint(), _match_rule() — из model_probe (продвинутое использование)
    remap_key(), remap_vae_keys(), split_state_dict_by_component() — из model_keys
    detect_from_keys() — из model_keys (state_dict analysis)

Потребители импортируют ОТСЮДА:
    from model_detector import probe_file, detect_sdxl_from_weights, parse_dtype, get_auto_dtype
"""
from __future__ import annotations

# ============================================================================
# Из model_probe — fingerprint/RULES engine
# ============================================================================

from model_probe import (
    # Основные функции
    probe_file,
    probe_gpu,
    read_header,
    
    # Fingerprint
    fingerprint,
    _normalize_prefix,
    
    # Rules
    RULES,
    PREFIXES,
    QUANT_DTYPES,
    SCALE_HINTS,
    _match_rule,
    detect_from_fingerprint,
    detect_quant_from_header,
    
    # Legacy fallback
    _detect_legacy,
    _build_evidence,
    _enrich_entry,
    
    # CLI
    cmd_detect_file,
    main,
)

# ============================================================================
# Из model_keys — state_dict utilities
# ============================================================================

from model_keys import (
    # dtype utilities
    parse_dtype,
    get_auto_dtype,
    detect_model_format,
    _DTYPE_MAP,
    
    # Key remapping
    remap_key,
    remap_vae_keys,
    remap_flux_keys,
    
    # State dict splitting
    split_state_dict_by_component,
    normalize_vae_state_dict,
    split_flux_state_dict,
    
    # Detection
    detect_sdxl_from_weights,
    detect_from_keys,
)

# ============================================================================
# Convenience wrappers (те же, что были в старом detector)
# ============================================================================

from pathlib import Path
from typing import Optional


def detect_model_type(model_path) -> str:
    """Быстрая детекция типа модели из safetensors заголовка.
    
    Args:
        model_path: Путь к .safetensors файлу
        
    Returns:
        Строка типа: "flux2", "krea2", "flux", "sdxl", "sd15", "unknown"
    """
    model_path = Path(model_path)
    try:
        import json
        import struct
        
        with model_path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n))
        
        suffixes, shapes = fingerprint(hdr)
        mt = detect_from_fingerprint(suffixes, shapes)
        # Имя файла больше не участвует в детекции — только ключи
        return mt or _detect_legacy(hdr, "") or "unknown"
    except Exception:
        return "unknown"


def detect_quantization(model_path) -> Optional[str]:
    """Быстрая детекция квантизации из safetensors заголовка.
    
    Args:
        model_path: Путь к .safetensors файлу
        
    Returns:
        "fp8", "nf4", "int8" или None
    """
    model_path = Path(model_path)
    try:
        import json
        import struct
        
        with model_path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n))
        
        return detect_quant_from_header(hdr)
    except Exception:
        return None


# ============================================================================
# __all__ — публичный API
# ============================================================================

__all__ = [
    # probe
    "probe_file",
    "probe_gpu",
    "read_header",
    "detect_model_type",
    "detect_quantization",
    "detect_sdxl_from_weights",
    
    # dtype
    "parse_dtype",
    "get_auto_dtype",
    "detect_model_format",
    
    # fingerprint/RULES
    "fingerprint",
    "RULES",
    "PREFIXES",
    "QUANT_DTYPES",
    "SCALE_HINTS",
    "_match_rule",
    "detect_from_fingerprint",
    "detect_quant_from_header",
    
    # state_dict
    "remap_key",
    "remap_vae_keys",
    "remap_flux_keys",
    "split_state_dict_by_component",
    "normalize_vae_state_dict",
    "split_flux_state_dict",
    "detect_from_keys",
    
    # legacy
    "_detect_legacy",
    "_build_evidence",
    "_enrich_entry",
    
    # CLI
    "cmd_detect_file",
    "main",
]

__version__ = "2.0.0"
