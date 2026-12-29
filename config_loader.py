"""
Модуль загрузки конфигурации из JSON-файлов.
Поддерживает SDgen.json (SD 1.5) и SDXLgen.json (SDXL).
"""

import json
import os
from pathlib import Path
from typing import Any, Optional

_SENTINEL = object()   # уникальное значение для отличия None от "не найдено"


def _split_key(key: str) -> list[str]:
    """'a.b.c' → ['a', 'b', 'c']"""
    return key.split(".")


def get_config_value(config: dict, key: str, default: Any = _SENTINEL) -> Any:
    """Получить значение по dot-ключу. Если default не указан и ключа нет — KeyError."""
    parts = _split_key(key)
    node = config
    for p in parts:
        if not isinstance(node, dict) or p not in node:
            if default is _SENTINEL:
                raise KeyError(key)
            return default
        node = node[p]
    return node


def set_config_value(config: dict, key: str, value: Any) -> None:
    """Установить значение по dot-ключу. Создаёт промежуточные секции."""
    parts = _split_key(key)
    node = config
    for p in parts[:-1]:
        if p not in node or not isinstance(node.get(p), dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = value

# Ре-экспорт из paths.py — остальные модули импортируют CONFIGS_DIR отсюда
from paths import CONFIGS_DIR, REPORTS_DIR, resolve_path


def _strict_pairs(pairs):
    """Ловит дубликаты ключей в JSON — json.load молча берёт последний."""
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"Дубликат ключа '{k}' в JSON (json.load взял бы последний молча)")
        d[k] = v
    return d


def load_config(config_path: str | Path) -> dict[str, Any]:
    """
    Загружает конфигурацию из JSON-файла.

    Args:
        config_path: Путь к JSON-файлу конфигурации.

    Returns:
        Словарь с конфигурацией.

    Raises:
        FileNotFoundError: Если файл не найден.
        json.JSONDecodeError: Если файл содержит невалидный JSON.
        ValueError: Если найден дубликат ключа.
    """
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f, object_pairs_hook=_strict_pairs)

    return config


def get_model_path(config: dict[str, Any]) -> Path:
    """
    Формирует полный путь к файлу модели из конфигурации.
    
    Args:
        config: Словарь конфигурации.
        
    Returns:
        Path к файлу модели.
    """
    models_dir = Path(config["model"]["models_dir"])
    model_filename = config["model"]["model_filename"]
    return models_dir / model_filename


def get_output_dir(config: dict[str, Any]) -> Path:
    """
    Получает директорию для вывода из конфигурации, создаёт если нужно.
    
    Args:
        config: Словарь конфигурации.
        
    Returns:
        Path к директории вывода.
    """
    output_dir = resolve_path(config["output"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def get_torch_dtype(config: dict[str, Any]):
    """
    Возвращает torch dtype из строки конфигурации.
    """
    import torch
    dtype_str = config["model"].get("torch_dtype", "float16")
    if dtype_str == "float16":
        return torch.float16
    elif dtype_str == "float32":
        return torch.float32
    elif dtype_str == "bfloat16":
        return torch.bfloat16
    else:
        raise ValueError(f"Unsupported torch_dtype: {dtype_str}")


def get_vae_dtype(config: dict[str, Any]):
    """
    Возвращает VAE dtype из строки конфигурации.
    Если не указан — использует тот же dtype что и модель.
    """
    import torch
    vae_dtype_str = config["model"].get("vae_dtype", None)
    if vae_dtype_str is None:
        return get_torch_dtype(config)
    if vae_dtype_str == "float16":
        return torch.float16
    elif vae_dtype_str == "float32":
        return torch.float32
    elif vae_dtype_str == "bfloat16":
        return torch.bfloat16
    else:
        raise ValueError(f"Unsupported vae_dtype: {vae_dtype_str}")


def get_device_config(config: dict[str, Any]) -> dict[str, str]:
    """
    Возвращает конфиг устройств из раздела 'devices'.
    """
    devices = config.get("devices", {})
    return {
        "generation": devices.get("generation", "cuda:0")
    }


def validate_config(config: dict[str, Any], pipeline_type: str = "sd") -> None:
    """
    Валидирует конфигурацию на наличие обязательных полей.
    
    Args:
        config: Словарь конфигурации.
        pipeline_type: Тип пайплайна — "sd" или "sdxl".
        
    Raises:
        ValueError: Если отсутствуют обязательные поля.
    """
    required_sections = ["model", "generation", "scheduler", "output", "performance"]
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required config section: '{section}'")
    
    required_model_fields = ["models_dir", "model_filename"]
    for field in required_model_fields:
        if field not in config["model"]:
            raise ValueError(f"Missing required model field: '{field}'")
    
    required_gen_fields = ["prompt", "negative_prompt", "width", "height", 
                           "num_steps", "guidance_scale", "num_images"]
    for field in required_gen_fields:
        if field not in config["generation"]:
            raise ValueError(f"Missing required generation field: '{field}'")
    
    model_path = get_model_path(config)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")


def save_config(config: dict, config_path: str | Path) -> None:
    """Записать конфиг в JSON атомарно (temp + os.replace)."""
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = config_path.with_name(config_path.name + ".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, config_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def is_converted(name: str) -> bool:
    """Имя конвертированной/промежуточной модели, которую не считаем пользовательской."""
    n = name.lower()
    return "_bf16" in n or "_converted" in n


def find_configs_for_model(model_name: str, model_type: str, configs_dir=None) -> list[Path]:
    """Единый поиск конфигов для консоли и Web-UI.

    Порядок: точное `<stem>_config.json` → совпадение model_filename →
    конфиги того же model_type. Случайный первый файл не берётся.
    """
    root = Path(configs_dir) if configs_dir is not None else CONFIGS_DIR
    if not root.is_dir():
        return []
    exact = root / f"{Path(model_name).stem}_config.json"
    ordered, rest = [], []
    if exact.is_file():
        ordered.append(exact)
    for cfg_path in sorted(root.glob("*.json")):
        if cfg_path == exact or "_presets" in cfg_path.name or is_converted(cfg_path.stem):
            continue
        try:
            model_cfg = load_config(cfg_path).get("model", {}) or {}
        except Exception:
            continue
        if model_cfg.get("model_filename") == model_name:
            ordered.append(cfg_path)
        elif model_cfg.get("model_type") == model_type:
            rest.append(cfg_path)
    return ordered + rest


def find_config_for_model(model_name: str, model_type: str, configs_dir=None):
    """Первый конфиг из find_configs_for_model() или None."""
    found = find_configs_for_model(model_name, model_type, configs_dir)
    return found[0] if found else None
