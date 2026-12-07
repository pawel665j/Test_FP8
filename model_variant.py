"""model_variant.py — вариант модели: config → metadata → вопрос (один раз).

Имя файла не участвует в новых решениях; name-legacy живёт только внутри
config_defaults.variant() для конфигов без поля variant (миграция).
"""
from __future__ import annotations

import json
from pathlib import Path

VARIANTS = {"flux2": ("base", "distilled"), "krea2": ("turbo",)}
REPOS = {
    ("flux2", "base"): "black-forest-labs/FLUX.2-klein-base-9B",
    ("flux2", "distilled"): "black-forest-labs/FLUX.2-klein-9B",
    ("krea2", "turbo"): "krea2-turbo",
    ("krea2", "raw"): "krea2-raw",
}


def metadata_hint(model_path: Path) -> str:
    """Подсказка из __metadata__ чекпойнта. Только подсказка."""
    from model_detector import read_header
    try:
        meta = read_header(model_path).get("__metadata__", {}) or {}
    except Exception:
        return ""
    flag = meta.get("krea2_is_distilled", meta.get("is_distilled"))
    if flag is not None:
        return "turbo" if str(flag).lower() != "false" else ""
    blob = json.dumps(meta, ensure_ascii=False).lower()
    if "distill" in blob:
        return "distilled"
    for tok in ("turbo", "raw", "base"):
        if tok in blob:
            return tok
    return ""


def infer_variant(model_type: str, model_path: Path, cfg: dict) -> tuple:
    """Неинтерактивно: config → metadata → ('', 'none')."""
    v = (cfg.get("model", {}) or {}).get("variant", "")
    if v in VARIANTS.get(model_type, ()):
        return v, "config"
    hint = metadata_hint(model_path)
    if hint in VARIANTS.get(model_type, ()):
        return hint, "metadata"
    return "", "none"


def repo_for(model_type: str, variant_name: str) -> str:
    return REPOS.get((model_type, variant_name), f"{model_type}:{variant_name}")
