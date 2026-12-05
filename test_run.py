#!/usr/bin/env python3
"""Тест: загрузка BF16 модели → конвертация в FP8 → генерация."""
import os
import sys
from pathlib import Path

# UTF-8 encoding
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer, "strict")
    sys.stderr = codecs.getwriter("utf-8")(sys.stderr.buffer, "strict")

os.chdir(r"S:\test")
sys.path.insert(0, r"S:\test")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

import torch
torch.set_float32_matmul_precision('high')

from config_loader import load_config
from app_config import AppConfig
from run import start_worker

MODEL_PATH = r"S:\SD_paint\stable-diffusion-webui-forge-main\models\Stable-diffusion\Animosity_Krea2_V2.0_bf16.safetensors"
CONFIG_PATH = r"S:\test\configs\Animosity_Krea2_V2.0_bf16_config.json"

print(f"Model: {MODEL_PATH}")
print(f"Config: {CONFIG_PATH}")

app_config = AppConfig(CONFIG_PATH, model_path=MODEL_PATH)

print(f"\nModel path resolved: {app_config.model_path}")
print(f"Dtype: {app_config.torch_dtype}")
print(f"Is Krea2: {'krea' in app_config.model_path.name.lower()}")

print("\n" + "=" * 60)
print("STARTING GENERATION")
print("=" * 60 + "\n")

try:
    generator = start_worker(app_config, skip_cache=True)
    print("\n✅ Generation complete!")
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
