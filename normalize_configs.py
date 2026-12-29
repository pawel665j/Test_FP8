#!/usr/bin/env python3
"""Нормализация и авто-создание конфигов с использованием config_defaults."""

import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
from collections import OrderedDict
from typing import Any

from config_loader import CONFIGS_DIR, load_config, save_config
from paths import MODELS_DIR, OUTPUT_DIR, resolve_path

BASE_CONFIGS_DIR = CONFIGS_DIR / "base"

DEFAULT_MODELS_DIR = str(MODELS_DIR)

# === FUNCTIONS ===

_models_dir = DEFAULT_MODELS_DIR

def set_models_dir(path: str) -> None:
    """Set the global models directory path."""
    global _models_dir
    _models_dir = path
    os.environ["SD_MODELS_DIR"] = path
    os.environ["FLUX_MODELS_DIR"] = path

def get_models_dir() -> str:
    """Get the current models directory path."""
    return _models_dir

def _detect_model_type(model_path: Path) -> str:
    """Семейство по структуре заголовка. Имя файла не участвует."""
    from model_detector import detect_model_type
    mt = detect_model_type(model_path)
    return mt if mt in ("flux2", "krea2") else "other"


def _type_from_config(cfg: dict) -> str:
    """Семейство из конфига; если нет — структурно по пути. Никогда по имени."""
    mt = cfg.get("model", {}).get("model_type", "")
    if mt in ("flux2", "krea2"):
        return mt
    m = cfg.get("model", {})
    p = Path(m.get("models_dir", DEFAULT_MODELS_DIR)) / m.get("model_filename", "")
    return _detect_model_type(p) if p.is_file() else "other"


def _create_config(model_path: Path, model_type: str, config_path: Path) -> None:
    from config_defaults import build_model_config
    save_config(build_model_config(model_path, model_type), config_path)


def _normalize_existing_config(model_path: Path, model_type: str, config_path: Path) -> list:
    from config_defaults import apply_defaults
    from model_variant import infer_variant

    cfg = load_config(config_path)
    changes = []
    stored = cfg.setdefault("model", {}).get("model_type", "")
    if stored != model_type:
        cfg["model"]["model_type"] = model_type
        changes.append(f"model_type: {stored or '∅'} → {model_type}")
    v, vsrc = infer_variant(model_type, model_path, cfg)
    if v and cfg["model"].get("variant") != v:
        cfg["model"]["variant"] = v
        changes.append(f"variant ← {v} ({vsrc})")
    changes += apply_defaults(cfg, model_type, model_path.name,
                              explicit=cfg["model"].get("variant") or None)
    if changes:
        save_config(cfg, config_path)
    return changes


def auto_create_configs_for_folder(folder: str) -> list[Path]:
    """Авто-создание/нормализация конфигов для всех моделей в папке.

    Использует config_defaults для корректных preset-значений.
    Возвращает список созданных/обновлённых конфигов.
    """
    from config_defaults import is_converted

    folder_path = Path(folder)
    if not folder_path.is_dir():
        return []
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    created_configs: list[Path] = []
    models = list(folder_path.glob("*.safetensors")) + list(folder_path.glob("*.ckpt"))

    for model_path in models:
        if is_converted(model_path.name):
            continue

        config_path = CONFIGS_DIR / f"{model_path.stem}_config.json"
        model_type = _detect_model_type(model_path)

        try:
            if not config_path.exists():
                _create_config(model_path, model_type, config_path)
                print(f"[+] Created: {config_path}")
                created_configs.append(config_path)
            else:
                changes = _normalize_existing_config(model_path, model_type, config_path)
                if changes:
                    print(f"[~] Normalized {model_path.name}: {'; '.join(changes)}")
                    created_configs.append(config_path)
                else:
                    print(f"[✓] Already OK: {model_path.name}")
        except Exception as e:
            print(f"[!] Error processing {model_path.name}: {type(e).__name__}: {e}")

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
            cfg = load_config(cfg_path)

            sched = cfg.get("scheduler", {})
            old_type = sched.get("type", "")
            model_type = _type_from_config(cfg)

            if model_type in ("flux2", "krea2") and old_type == "DPMSolverMultistepScheduler":
                cfg.setdefault("scheduler", {})["type"] = "FlowMatchEulerDiscreteScheduler"
                cfg["scheduler"]["algorithm_type"] = None  # убрать — FlowMatchEuler не нужен
                cfg["scheduler"]["use_karras_sigmas"] = False
                cfg["scheduler"]["use_dynamic_shifting"] = True
                cfg["scheduler"].pop("solver_order", None)
                cfg["scheduler"].pop("clip_skip", None)
                save_config(cfg, cfg_path)
                print(f"[~] {cfg_path.name}: DPMSolverMultistepScheduler → FlowMatchEulerDiscreteScheduler")
                updated.append(cfg_path)
            else:
                print(f"[✓] {cfg_path.name}: scheduler OK")
        except Exception as e:
            print(f"[!] {cfg_path.name}: {type(e).__name__}: {e}")

    return updated


def fix_output_dirs() -> list[Path]:
    """Чинит output_dir: суффикс модели долой, мёртвый диск → OUTPUT_DIR,
    относительный путь → от корня проекта. Живые явные пути не трогаем."""
    from config_defaults import is_converted
    updated: list[Path] = []
    for cfg_path in CONFIGS_DIR.glob("*.json"):
        if "_presets" in cfg_path.name or is_converted(cfg_path.stem):
            continue
        try:
            cfg = load_config(cfg_path)
            old_out = cfg.get("output", {}).get("output_dir", "")
            if not old_out:
                new_out = str(OUTPUT_DIR)
            else:
                p = Path(old_out)
                if p.name.lower() in ("flux2", "krea2", "flux", "sdxl"):
                    p = p.parent                      # …/output/flux2 → …/output
                if p.drive and not Path(p.drive + "/").exists():
                    p = OUTPUT_DIR                    # диска больше нет → дефолт
                new_out = str(resolve_path(p))
            if new_out != old_out:
                cfg.setdefault("output", {})["output_dir"] = new_out
                save_config(cfg, cfg_path)
                print(f"[~] {cfg_path.name}: output_dir '{old_out}' → '{new_out}'")
                updated.append(cfg_path)
            else:
                print(f"[✓] {cfg_path.name}: output_dir OK")
        except Exception as e:
            print(f"[!] {cfg_path.name}: {type(e).__name__}: {e}")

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

