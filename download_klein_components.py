"""Одноразовый download компонентов FLUX.2 Klein из HF-репо.

Запустить ОДИН раз с интернетом после:
  huggingface-cli login  (принять лицензию black-forest-labs/FLUX.2-klein-base-9B)

Скачает: model_index.json, transformer/config.json, scheduler, tokenizer,
         text_encoder (Qwen3-8B bf16 ~16 ГБ), vae.
После этого offline-режим в flux2_generator.py заработает.
"""
import os
from huggingface_hub import snapshot_download

REPO = "black-forest-labs/FLUX.2-klein-base-9B"

print(f"Downloading components from {REPO} ...")
print("This will download ~16-18 GB (Qwen3-8B text_encoder + VAE + tokenizer + scheduler).")
print("Transformer weights are NOT downloaded (they come from the FP8 .safetensors file).")
input("Press Enter to continue (or Ctrl+C to cancel)...")

snapshot_download(
    REPO,
    allow_patterns=[
        "model_index.json",
        "transformer/config.json",
        "scheduler/*",
        "tokenizer/*",
        "vae/*",
        "text_encoder/*",
    ],
)
print("OK — components downloaded. Offline mode in flux2_generator.py will now work.")
