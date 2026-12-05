"""Одноразовая докачка компонентов FLUX.2 Klein в HF-кэш (~17 ГБ).

Запустить ОДИН раз с интернетом после:
  huggingface-cli login  (принять лицензию black-forest-labs/FLUX.2-klein-base-9B)

Скачает: model_index.json, transformer/config.json, scheduler, tokenizer,
         text_encoder (Qwen3-8B bf16 ~16 ГБ), vae.
После этого offline-режим в flux2_generator.py заработает.
"""
import os

REPO = "black-forest-labs/FLUX.2-klein-9B"

for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DIFFUSERS_OFFLINE"):
    os.environ.pop(k, None)

print(f"Downloading components from {REPO} ...")
print("This will download ~16-18 GB (Qwen3-8B text_encoder + VAE + tokenizer + scheduler).")
print("Transformer weights (flux-2-klein-9b.safetensors) are NOT downloaded.")
input("Press Enter to continue (or Ctrl+C to cancel)...")

from huggingface_hub import snapshot_download

snapshot_download(
    REPO,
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
