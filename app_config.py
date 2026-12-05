"""
Централизованная конфигурация приложения.
Загружается один раз в main_menu.py и передаётся во все модули.
"""
import json
from pathlib import Path
from typing import Any, Dict, Optional
import torch

from config_loader import load_config, get_upscale_config, get_device_config


class AppConfig:
    """
    Единый объект конфигурации.
    Содержит все параметры модели, генерации, апскейла и т.д.
    """
    def __init__(self, config_path: str, model_path: Optional[str] = None):
        """
        Args:
            config_path: Путь к JSON конфигу (например, конфиг модели).
            model_path: Опционально, путь к файлу модели (если не указан в конфиге).
        """
        self.config_path = Path(config_path).resolve()
        self.raw_config = load_config(self.config_path)
        
        # Обновляем путь модели, если передан отдельно
        if model_path:
            self.raw_config["model"]["models_dir"] = str(Path(model_path).parent)
            self.raw_config["model"]["model_filename"] = Path(model_path).name
        
        # Нормализованные параметры
        self.device_config = get_device_config(self.raw_config)
        self.upscale_config = get_upscale_config(self.raw_config)
        
        # Параметры модели
        self.model_path = self._get_model_path()
        self.model_name = self.model_path.name
        self.is_sdxl = self._detect_sdxl()
        self.torch_dtype = self._get_dtype()
        
        # Параметры генерации (копируем для удобства)
        self.gen = self.raw_config.get("generation", {})
        self.output = self.raw_config.get("output", {})
        self.scheduler = self.raw_config.get("scheduler", {})
        self.performance = self.raw_config.get("performance", {})
        
        # Пресеты и safety
        self.presets_path = self._find_presets_path()
        self.safety_filter = None  # будет загружен позже по требованию
    
    def _get_model_path(self) -> Path:
        models_dir = Path(self.raw_config["model"]["models_dir"])
        filename = self.raw_config["model"]["model_filename"]
        return models_dir / filename
    
    def _detect_sdxl(self) -> bool:
        # Определяем SDXL по конфигу или по весам
        from model_detector import detect_sdxl_from_weights
        detected = detect_sdxl_from_weights(self.model_path)
        return detected
    
    def _get_dtype(self) -> torch.dtype:
        from model_detector import parse_dtype
        dtype_str = self.raw_config["model"].get("torch_dtype", "auto")
        force_fp32 = self.raw_config["model"].get("force_fp32", False)
        if dtype_str.lower() == "auto":
            from model_detector import get_auto_dtype
            return get_auto_dtype(self.model_path, force_fp32=force_fp32)
        else:
            return parse_dtype(dtype_str)
    
    def _find_presets_path(self) -> Optional[Path]:
        presets_file = self.raw_config.get("presets_file")
        if presets_file:
            candidates = [
                Path(presets_file),
                Path("configs") / presets_file,
                Path("configs/presets") / presets_file,
            ]
            for c in candidates:
                if c.exists():
                    return c
        # Автопоиск по имени конфига
        cfg_stem = self.config_path.stem
        auto_presets = Path("configs") / f"{cfg_stem}_presets.json"
        if auto_presets.exists():
            return auto_presets
        auto_presets_sub = Path("configs/presets") / f"{cfg_stem}_presets.json"
        if auto_presets_sub.exists():
            return auto_presets_sub
        return None
    
    def get_safety_config_path(self) -> Optional[Path]:
        """Возвращает путь к конфигу для SafetyFilter, если есть секция safety."""
        if "safety" in self.raw_config:
            return self.config_path
        return None
    
    def get_upscale_params(self) -> Dict[str, Any]:
        """Возвращает словарь параметров апскейла для передачи в UpscaleManager."""
        return self.upscale_config.copy()
    
    def get_generation_params(self) -> Dict[str, Any]:
        """Возвращает словарь параметров генерации."""
        return {
            "prompt": self.gen.get("prompt", ""),
            "negative_prompt": self.gen.get("negative_prompt", ""),
            "width": self.gen.get("width", 1024),
            "height": self.gen.get("height", 1344),
            "num_steps": self.gen.get("num_steps", 40),
            "guidance_scale": self.gen.get("guidance_scale", 5.5),
            "num_images": self.gen.get("num_images", 1),
            "seed": self.gen.get("seed"),
        }
    
    def get_output_dir(self) -> Path:
        """Возвращает директорию вывода (создаёт при необходимости)."""
        out_dir = Path(self.output.get("output_dir", "output"))
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir
    
    def get_output_format(self) -> str:
        return self.output.get("format", "JPEG").upper()
    
    def get_output_quality(self) -> int:
        return self.output.get("quality", 95)
