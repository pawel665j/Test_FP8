"""
Сессийное хранилище параметров генерации.
Последние введённые значения по модели — предлагаются по умолчанию.
"""
import json
from pathlib import Path

STORE = Path(__file__).parent / ".session_params.json"
KEYS = ("prompt", "negative_prompt", "width", "height",
        "num_steps", "guidance_scale", "seed", "num_images")


def _read() -> dict:
    try:
        return json.loads(STORE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load(model_name: str) -> dict:
    """Загружает сессионные параметры для модели."""
    return _read().get(model_name, {})


def save(model_name: str, params: dict):
    """Сохраняет сессионные параметры для модели."""
    data = _read()
    data[model_name] = {k: params[k] for k in KEYS if k in params}
    STORE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
