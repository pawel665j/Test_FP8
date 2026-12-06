"""Одноразовая докачка компонентов Krea2 в HF-кэш.

Запускать ОТДЕЛЬНЫМ процессом, не из меню:
    python download_krea_components.py            # только Turbo
    python download_krea_components.py --all      # Turbo + Base
Токен: env HF_TOKEN или первый аргумент (для community-репо обычно не нужен).
"""
import os
import sys
from pathlib import Path

# Offline-флаги снять ДО импорта huggingface_hub (он читает env при импорте)
for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DIFFUSERS_OFFLINE"):
    os.environ.pop(k, None)

from huggingface_hub import snapshot_download, constants

TOKEN = os.environ.get("HF_TOKEN", "").strip() or None
args = [a for a in sys.argv[1:]]
if args and args[0].startswith("hf_"):
    TOKEN = args.pop(0)

REPOS = ["CalamitousFelicitousness/Krea-2-Turbo-Diffusers"]
if "--all" in args:
    REPOS.append("CalamitousFelicitousness/Krea-2-Base-Diffusers")

PATTERNS = [
    "model_index.json",
    "transformer/config.json",      # ~1 КБ, нужен для фолбэка from_config
    "scheduler/*",
    "tokenizer/*",
    "vae/*",
    "text_encoder/*",
]

NEED = [
    "model_index.json",
    "transformer/config.json",
    "scheduler/scheduler_config.json",
    "tokenizer/tokenizer_config.json",
    "vae/config.json",
    "text_encoder/config.json",
]

print(f"HF cache: {constants.HF_HUB_CACHE}")
failed = []

for repo in REPOS:
    print(f"\n=== {repo} ===")
    try:
        snap = Path(snapshot_download(repo, token=TOKEN,
                                      allow_patterns=PATTERNS, max_workers=4))
    except Exception as e:
        print(f"[FAIL] {type(e).__name__}: {e}")
        failed.append(repo)
        continue

    missing = [f for f in NEED if not (snap / f).exists()]
    weights = [p for sub in ("vae", "text_encoder")
               for p in (snap / sub).glob("*.safetensors")]
    size = sum(p.stat().st_size for p in snap.rglob("*") if p.is_file()) / 1024**3

    print(f"  snapshot: {snap}")
    print(f"  размер:   {size:.2f} GB")
    print(f"  весов:    {len(weights)} safetensors")
    if missing:
        print(f"[FAIL] нет конфигов: {missing}")
        failed.append(repo)
    elif not weights:
        print("[FAIL] конфиги есть, весов VAE/TE нет — паттерны не сработали")
        failed.append(repo)
    else:
        print("[OK] компоненты готовы к offline-загрузке")

sys.exit(1 if failed else 0)