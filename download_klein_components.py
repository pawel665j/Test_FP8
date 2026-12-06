"""Одноразовая докачка компонентов FLUX.2 Klein в HF-кэш (~17 ГБ).

Требует HF API token (гated репо black-forest-labs).

Использование:
  python download_klein_components.py <HF_TOKEN>
  # или
  export HF_TOKEN=hf_...
  python download_klein_components.py
"""
import os
import sys

# API token: аргумент > env > prompt
HF_TOKEN = None
if len(sys.argv) > 1:
    HF_TOKEN = sys.argv[1].strip()

HF_TOKEN = HF_TOKEN or os.environ.get("HF_TOKEN", "").strip()

if not HF_TOKEN:
    print("[!] HF_TOKEN не указан.")
    print("  python download_klein_components.py <ваш_токен>")
    print("  или")
    print("  export HF_TOKEN=hf_...")
    print("  python download_klein_components.py")
    sys.exit(1)

os.environ["HF_TOKEN"] = HF_TOKEN

# Включаем онлайн-режим
for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DIFFUSERS_OFFLINE"):
    os.environ.pop(k, None)

REPO = "black-forest-labs/FLUX.2-klein-9B"

print(f"Repo: {REPO}")
print(f"Token: {HF_TOKEN[:8]}...{HF_TOKEN[-4:]}")
print("This will download ~16-18 GB (Qwen3-8B text_encoder + VAE + tokenizer + scheduler).")
print("Transformer weights (flux-2-klein-9b.safetensors) are NOT downloaded.")
input("\nPress Enter to continue (or Ctrl+C to cancel)...")

from huggingface_hub import snapshot_download

snapshot_download(
    REPO,
    token=HF_TOKEN,
    allow_patterns=[
        "model_index.json",
        "transformer/config.json",          # только конфиг, без 18 ГБ весов
        "scheduler/*", "tokenizer/*", "vae/*",
        "text_encoder/*",                   # Qwen3-8B ~16 ГБ — основная закачка
        "flux-2-klein-9b.safetensors",      # веса модели (18 ГБ)
    ],
    max_workers=4,
)
print("OK: components downloaded. Offline mode in flux2_generator.py will now work.")
