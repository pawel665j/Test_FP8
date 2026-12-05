"""
Модуль загрузки конфигурации из JSON-файлов.
Поддерживает SDgen.json (SD 1.5) и SDXLgen.json (SDXL).
"""

import json
from pathlib import Path
from typing import Any, Optional

# Папка с конфигами (относительно корня проекта)
CONFIGS_DIR = Path(__file__).parent / "configs"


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
    """
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    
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
    output_dir = Path(config["output"]["output_dir"])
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


def _migrate_upscale_settings(config: dict[str, Any]) -> dict[str, Any]:
    """
    Мигрирует настройки апскейла из раздела 'output' в отдельный раздел 'upscale'.
    Поддерживает обратную совместимость со старыми конфигами.
    """
    out_cfg = config.get("output", {})
    upscale_cfg = config.get("upscale", {})
    
    # Если upscale уже отдельный раздел и не пустой — ничего не делаем
    if upscale_cfg and any(k in upscale_cfg for k in ("enabled", "scale", "device", "type")):
        return config
    
    # Миграция из output (обратная совместимость)
    migrated = False
    if any(k.startswith("upscale") for k in out_cfg.keys()):
        config["upscale"] = {
            "enabled": out_cfg.get("upscale", False),
            "scale": out_cfg.get("upscale_scale", 4),
            "device": out_cfg.get("upscale_device", "cuda:0"),
            "tile": out_cfg.get("upscale_tile", 1344),
            "tile_pad": out_cfg.get("upscale_tile_pad", 10),
            "parallel": out_cfg.get("upscale_parallel", True),
            "type": out_cfg.get("upscale_type", "realesrgan")  # "realesrgan" или "model"
        }
        migrated = True
        # Удаляем старые ключи из output
        for key in list(out_cfg.keys()):
            if key.startswith("upscale"):
                del out_cfg[key]
    
    return config


def get_device_config(config: dict[str, Any]) -> dict[str, str]:
    """
    Возвращает конфиг устройств из раздела 'devices'.
    """
    devices = config.get("devices", {})
    return {
        "generation": devices.get("generation", "cuda:0"),
        "upscale": devices.get("upscale", "cuda:1")
    }


def get_upscale_config(config: dict[str, Any]) -> dict[str, Any]:
    """
    Возвращает нормализованный конфиг апскейла.
    Поддерживает как новый раздел 'upscale', так и старые ключи в 'output'.
    """
    config = _migrate_upscale_settings(config)
    
    upscale = config.get("upscale", {})
    devices = config.get("devices", {})
    
    return {
        "enabled": upscale.get("enabled", False),
        "scale": upscale.get("scale", 4),
        "device": devices.get("upscale", upscale.get("device", "cuda:0")),
        "tile": upscale.get("tile", 1344),
        "tile_width": upscale.get("tile_width", upscale.get("tile", 1344)),
        "tile_height": upscale.get("tile_height", upscale.get("tile", 1344)),
        "tile_pad": upscale.get("tile_pad", 10),
        "parallel": upscale.get("parallel", True),
        "type": upscale.get("type", "realesrgan"),  # "realesrgan" или "model"
        "denoise_strength": upscale.get("denoise_strength", 0.35),
        "num_steps": upscale.get("num_steps", 20),
        "guidance_scale": upscale.get("guidance_scale", 5.5)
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


def find_config_for_model(model_filename: str, models_dir: str = "") -> tuple[Path, dict]:
    """
    Ищет подходящий конфиг для модели по имени файла.
    
    Логика:
    1. Ищем конфиг с именем <model_name>_config.json в configs/
    2. Если нет — ищем любой конфиг где model_filename совпадает
    3. Если нет — возвращаем дефолтный SDXLgen.json или SDgen.json
    
    Returns:
        (path_to_config, config_dict)
    """
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    
    model_name = Path(model_filename).stem
    
    # 1. Точное совпадение: <model_name>_config.json
    exact = CONFIGS_DIR / f"{model_name}_config.json"
    if exact.exists():
        cfg = load_config(exact)
        return exact, cfg
    
    # 2. Ищем среди всех конфигов в configs/
    for cfg_file in CONFIGS_DIR.glob("*.json"):
        # Пропускаем пресеты
        if "_presets" in cfg_file.name:
            continue
        try:
            cfg = load_config(cfg_file)
            if cfg.get("model", {}).get("model_filename") == model_filename:
                return cfg_file, cfg
        except:
            continue
    
    # 3. Дефолтный конфиг по типу модели
    if "xl" in model_filename.lower() or "sdxl" in model_filename.lower():
        default = CONFIGS_DIR / "SDXLgen.json"
    else:
        default = CONFIGS_DIR / "SDgen.json"
    
    if default.exists():
        cfg = load_config(default)
        # Обновляем путь к модели в дефолтном конфиге
        if models_dir:
            cfg["model"]["models_dir"] = models_dir
            cfg["model"]["model_filename"] = model_filename
        return default, cfg
    
    raise FileNotFoundError(f"No config found for model: {model_filename}")
