"""
Сессийное хранилище параметров генерации.
Последние введённые значения по модели — предлагаются по умолчанию.
"""
import json
import logging
import os
import threading
from pathlib import Path

from config_defaults import GEN_KEYS

logger = logging.getLogger(__name__)
_LOCK = threading.Lock()

STORE = Path(__file__).parent / ".session_params.json"
KEYS = GEN_KEYS


def _read() -> dict:
    try:
        return json.loads(STORE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except Exception as e:
        logger.warning("session_store read failed: %s", e)
        return {}


def load(model_name: str) -> dict:
    """Загружает сессионные параметры для модели."""
    return _read().get(model_name, {})


def save(model_name: str, params: dict):
    """Сохраняет сессионные параметры для модели (атомарно, под lock)."""
    with _LOCK:
        data = _read()
        data[model_name] = {k: params[k] for k in KEYS if k in params}
        tmp = STORE.with_name(STORE.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, STORE)
