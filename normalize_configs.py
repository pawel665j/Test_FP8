#!/usr/bin/env python3
"""Нормализация и авто-создание конфигов с использованием config_defaults."""

import json
import os
import sys
from pathlib import Path
from collections import OrderedDict
from typing import Any

PROJECT_ROOT = Path(__file__).parent.resolve()
CONFIGS_DIR = PROJECT_ROOT / "configs"
BASE_CONFIGS_DIR = CONFIGS_DIR / "base"

DEFAULT_MODELS_DIR = os.environ.get("SD_MODELS_DIR", "S:/test/models/checkpoints")

TEMPLATE = {
    "model": {
        "models_dir": DEFAULT_MODELS_DIR,
        "model_filename": "",
        "torch_dtype": "float16",
        "force_fp32": False,
        "use_safetensors": True,
        "add_watermark": False,
    },
    "generation": {
        "prompt": "",
        "negative_prompt": "",
        "width": 512,
        "height": 768,
        "num_steps": 28,
        "guidance_scale": 5.5,
        "num_images": 1,
        "seed": None,
    },
    "scheduler": {
        "type": "DPMSolverMultistepScheduler",
        "algorithm_type": "sde-dpmsolver++",
        "use_karras_sigmas": True,
        "solver_order": 2,
        "clip_skip": 1,
    },
    "output": {
        "output_dir": "S:/test/output",
        "format": "PNG",
        "quality": 100,
    },
    "performance": {
        "enable_xformers": False,
        "enable_vae_slicing": True,
        "enable_vae_tiling": False,
        "enable_attention_slicing": True,
        "enable_cpu_offload": False,
        "enable_model_cpu_offload": False,
    },
    "presets_file": "",
    "upscale": {
        "enabled": False,
        "scale": 2,
        "tile_pad": 128,
        "parallel": True,
        "type": "model",
        "denoise_strength": 0.32,
        "num_steps": 24,
        "guidance_scale": 5.5,
        "tile_width": 512,
        "tile_height": 768,
        "offload_mode": "none",
        "enable_xformers": False,
    },
}

# === FUNCTIONS ===

_models_dir = DEFAULT_MODELS_DIR

def set_models_dir(path: str) -> None:
    """Set the global models directory path."""
    global _models_dir
    _models_dir = path
    os.environ["SD_MODELS_DIR"] = path

def get_models_dir() -> str:
    """Get the current models directory path."""
    return _models_dir

def _detect_model_type(filename: str) -> str:
    """Определяет тип модели по имени файла."""
    n = filename.lower()
    if "flux-2" in n or "flux2" in n:
        return "flux2"
    if "krea" in n:
        return "krea2"
    return "other"


def auto_create_configs_for_folder(folder: str) -> list[Path]:
    """Авто-создание/нормализация конфигов для всех моделей в папке.
    
    Использует config_defaults для корректных preset-значений.
    Возвращает список созданных/обновлённых конфигов.
    """
    from config_defaults import make_config, apply_defaults, is_converted

    folder_path = Path(folder)
    if not folder_path.is_dir():
        return []

    created_configs: list[Path] = []
    models = list(folder_path.glob("*.safetensors")) + list(folder_path.glob("*.ckpt"))

    for model_path in models:
        if is_converted(model_path.name):
            continue

        config_path = CONFIGS_DIR / f"{model_path.stem}_config.json"
        model_type = _detect_model_type(model_path.name)

        try:
            if not config_path.exists():
                # Создаём новый конфиг из шаблона
                cfg = make_config(model_path, model_type)
                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2, ensure_ascii=False)
                print(f"[+] Created: {config_path}")
                created_configs.append(config_path)
            else:
                # Нормализуем существующий — дозаполняем пустое, правим опасное
                with open(config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)

                changes = apply_defaults(cfg, model_type, model_path.name)
                if changes:
                    with open(config_path, "w", encoding="utf-8") as f:
                        json.dump(cfg, f, indent=2, ensure_ascii=False)
                    print(f"[~] Normalized {model_path.name}: {'; '.join(changes)}")
                    created_configs.append(config_path)
                else:
                    print(f"[✓] Already OK: {model_path.name}")

        except Exception as e:
            print(f"[!] Error processing {model_path.name}: {e}")

    return created_configs

