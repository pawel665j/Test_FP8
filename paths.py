"""paths.py — единый источник путей проекта. Букв дисков в коде нет.

Приоритет: env > дефолт от корня проекта.
Относительные пути в конфигах резолвятся от PROJECT_ROOT, а не от CWD.
Импортировать можно отовсюду — модуль ничего проектное не тянет (без циклов).
"""
from __future__ import annotations
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

def _env_path(*names: str, default: Path) -> Path:
    for name in names:
        v = os.environ.get(name, "").strip().strip('"')
        if v:
            return Path(v).expanduser()
    return default

CONFIGS_DIR = PROJECT_ROOT / "configs"
REPORTS_DIR = PROJECT_ROOT / "reports"
# SD_MODELS_DIR — совместимость со старым кодом
MODELS_DIR  = _env_path("FLUX_MODELS_DIR", "SD_MODELS_DIR", default=PROJECT_ROOT / "models")
OUTPUT_DIR  = _env_path("FLUX_OUTPUT_DIR", default=PROJECT_ROOT / "output")

def resolve_path(p, base: Path = PROJECT_ROOT) -> Path:
    """Абсолютный — как есть; относительный — от base (по умолчанию корень проекта)."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else (base / p)
