#!/usr/bin/env python3
"""Нормализация и авто-создание конфигов с использованием config_defaults."""

import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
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


def fix_scheduler() -> list[Path]:
    """Исправляет scheduler в конфигах FLUX2/KREA2: DPMSolver → FlowMatchEulerDiscrete.

    Для FLUX2 и KREA2 используется FlowMatchEulerDiscreteScheduler с dynamic shifting.
    DPMSolverMultistepScheduler — унаследованный из SD-эпохи, несовместим с FLUX.2.
    """
    from config_defaults import is_converted
    updated: list[Path] = []
    for cfg_path in CONFIGS_DIR.glob("*.json"):
        if "_presets" in cfg_path.name or is_converted(cfg_path.stem):
            continue
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

            sched = cfg.get("scheduler", {})
            old_type = sched.get("type", "")
            model_type = _detect_model_type(cfg.get("model", {}).get("model_filename", ""))

            if model_type in ("flux2", "krea2") and old_type == "DPMSolverMultistepScheduler":
                cfg.setdefault("scheduler", {})["type"] = "FlowMatchEulerDiscreteScheduler"
                cfg["scheduler"]["algorithm_type"] = None  # убрать — FlowMatchEuler не нужен
                cfg["scheduler"]["use_karras_sigmas"] = False
                cfg["scheduler"]["use_dynamic_shifting"] = True
                cfg["scheduler"].pop("solver_order", None)
                cfg["scheduler"].pop("clip_skip", None)
                with open(cfg_path, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2, ensure_ascii=False)
                print(f"[~] {cfg_path.name}: DPMSolverMultistepScheduler → FlowMatchEulerDiscreteScheduler")
                updated.append(cfg_path)
            else:
                print(f"[✓] {cfg_path.name}: scheduler OK")
        except Exception as e:
            print(f"[!] {cfg_path.name}: {e}")

    return updated


def fix_output_dirs() -> list[Path]:
    """Обновляет output_dir во всех конфигах: убирает суффикс типа модели.
    
    Было:  S:/test/output/flux2
    Стало: S:/test/output
    
    Возвращает список обновлённых файлов.
    """
    from config_defaults import is_converted
    updated: list[Path] = []
    for cfg_path in CONFIGS_DIR.glob("*.json"):
        if "_presets" in cfg_path.name or is_converted(cfg_path.stem):
            continue
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

            old_out = cfg.get("output", {}).get("output_dir", "")
            new_out = str(Path(old_out).parent) if old_out.startswith("S:/test/output/") else old_out

            if old_out and old_out != new_out:
                cfg.setdefault("output", {})["output_dir"] = new_out
                with open(cfg_path, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2, ensure_ascii=False)
                print(f"[~] {cfg_path.name}: output_dir '{old_out}' → '{new_out}'")
                updated.append(cfg_path)
            else:
                print(f"[✓] {cfg_path.name}: output_dir OK")
        except Exception as e:
            print(f"[!] {cfg_path.name}: {e}")

    return updated


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Normalize/update model configs")
    parser.add_argument("action", choices=["auto", "fix-output", "fix-scheduler"],
                        help="auto — create/update configs; fix-output — fix output_dir; fix-scheduler — DPMSolver → FlowMatchEulerDiscreteScheduler")
    parser.add_argument("--folder", default=DEFAULT_MODELS_DIR,
                        help="Models folder (for auto action)")
    args = parser.parse_args()

    if args.action == "auto":
        result = auto_create_configs_for_folder(args.folder)
        print(f"\nDone. {len(result)} config(s) created/updated.")
    elif args.action == "fix-output":
        result = fix_output_dirs()
        print(f"\nDone. {len(result)} config(s) updated.")
    elif args.action == "fix-scheduler":
        result = fix_scheduler()
        print(f"\nDone. {len(result)} config(s) updated.")

