"""Одноразовая докачка компонентов Krea2 в HF-кэш.

Требует HF API token (гated репо).

Использование:
  python download_krea_components.py <HF_TOKEN>
  или
  export HF_TOKEN=hf_...
  python download_krea_components.py

Скачает компоненты для Krea2-Turbo и Krea2-Base:
  model_index.json, scheduler/*, tokenizer/*, vae/*, text_encoder/*
Трансформер берётся из локального файла (не скачивается).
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
    print("  python download_krea_components.py <ваш_токен>")
    print("  или")
    print("  export HF_TOKEN=hf_...")
    print("  python download_krea_components.py")
    sys.exit(1)

os.environ["HF_TOKEN"] = HF_TOKEN

# Включаем онлайн-режим
for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DIFFUSERS_OFFLINE"):
    os.environ.pop(k, None)

from huggingface_hub import snapshot_download

REPOS = [
    "CalamitousFelicitousness/Krea-2-Turbo-Diffusers",
    "CalamitousFelicitousness/Krea-2-Base-Diffusers",
]

for REPO in REPOS:
    print(f"\nDownloading from {REPO} ...")
    snapshot_download(
        REPO,
        token=HF_TOKEN,
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "vae/*",
            "text_encoder/*",
        ],
        max_workers=4,
    )
    print(f"OK: {REPO}")

print("\nOK: Krea2 components downloaded. Offline mode in krea_generator.py will now work.")
