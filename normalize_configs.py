#!/usr/bin/env python3
"""Test module"""

import json
import os
import sys
from pathlib import Path
from collections import OrderedDict
from typing import Any

PROJECT_ROOT = Path(__file__).parent.resolve()
CONFIGS_DIR = PROJECT_ROOT / "configs"
BASE_CONFIGS_DIR = CONFIGS_DIR / "base"

DEFAULT_MODELS_DIR = os.environ.get("SD_MODELS_DIR", "S:/SD_paint/sd-webui-forge-classic-neo/models/Stable-diffusion")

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

def auto_create_configs_for_folder(folder: str) -> list[Path]:
    """Auto-create config files for all models in the specified folder."""
    folder_path = Path(folder)
    if not folder_path.is_dir():
        return []
    
    created_configs = []
    models = list(folder_path.glob("*.safetensors")) + list(folder_path.glob("*.ckpt"))
    
    for model_path in models:
        config_path = CONFIGS_DIR / f"{model_path.stem}_config.json"
        if not config_path.exists():
            config = TEMPLATE.copy()
            config["model"]["model_filename"] = model_path.name
            config["model"]["models_dir"] = str(folder_path)
            
            try:
                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(config, f, indent=2, ensure_ascii=False)
                created_configs.append(config_path)
            except Exception as e:
                print(f"[!] Error creating config for {model_path.name}: {e}")
    
    return created_configs

