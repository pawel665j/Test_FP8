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
HF_REPOS = {
    ("flux2", "base"): "black-forest-labs/FLUX.2-klein-base-9B",
    ("flux2", "distilled"): "black-forest-labs/FLUX.2-klein-9B",
    ("krea2", "turbo"): "CalamitousFelicitousness/Krea-2-Turbo-Diffusers",
    ("krea2", "raw"): "CalamitousFelicitousness/Krea-2-Base-Diffusers",
}


def hf_repo_id(model_type: str, variant_name: str):
    """Канонический HF-id репозитория компонентов."""
    return HF_REPOS.get((model_type, variant_name))


def _read_metadata(model_path: Path):
    from model_detector import read_header
    try:
        return read_header(model_path).get("__metadata__", {}) or {}
    except Exception:
        return None


def metadata_hint(model_path: Path) -> str:
    """Подсказка из __metadata__ чекпойнта. Только подсказка."""
    meta = _read_metadata(model_path)
    if meta is None:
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


def is_distilled_flag(model_path: Path):
    """Явный флаг is_distilled из metadata: True/False или None, если его нет."""
    meta = _read_metadata(model_path)
    if meta is None:
        return None
    flag = meta.get("krea2_is_distilled", meta.get("is_distilled"))
    if flag is None:
        return None
    return str(flag).lower() != "false"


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


def find_local_repo(base_dirs, repo_name: str):
    """Первая локальная папка репо с model_index.json или transformer/config.json."""
    for base in base_dirs:
        cand = Path(base) / repo_name
        if (cand / "model_index.json").exists() or (cand / "transformer" / "config.json").exists():
            return cand
    return None


def resolve_repo(model_type: str, is_base: bool, models_dir, components_dir=None):
    """(repo, local_path) для генераторов. Локальная папка приоритетнее HF-id."""
    models_dir = Path(models_dir)
    if model_type == "flux2":
        hf_id = hf_repo_id("flux2", "base" if is_base else "distilled")
        name = hf_id.split("/")[-1]
        candidates = [models_dir.parent, models_dir]
    elif model_type == "krea2":
        hf_id = hf_repo_id("krea2", "turbo" if is_base else "raw")
        name = hf_id.split("/")[-1]
        components_dir = Path(components_dir) if components_dir else models_dir.parent
        candidates = [components_dir.parent, components_dir, models_dir.parent]
    else:
        return f"{model_type}:unknown", None
    local = find_local_repo(candidates, name)
    return (str(local), local) if local is not None else (hf_id, None)
