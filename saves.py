"""
Модуль сохранения изображений.
Поддерживает форматы: JPEG, PNG, WEBP.
"""

from pathlib import Path
from datetime import datetime

from PIL import Image
from PIL.PngImagePlugin import PngInfo


class ImageSaver:
    """Сохраняет изображения с метаданными в указанном формате."""
    
    def __init__(
        self,
        output_dir: Path,
        fmt: str = "JPEG",
        quality: int = 95
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fmt = fmt.upper()
        self.quality = quality
    
    def save_image(
        self,
        image: Image.Image,
        prompt: str,
        negative_prompt: str,
        model_name: str,
        num_steps: int,
        guidance_scale: float,
        seed: int,
        width: int,
        height: int,
        sampler_name: str,
        is_sdxl: bool = False
    ) -> Path:
        """Сохраняет изображение с метаданными в папке модели."""
        # Только время, только "%H%M%S")
        timestamp = datetime.now().strftime("%H%M%S")   
        
        seed_short = str(seed)[:6]
        suffix = "_xl" if is_sdxl else ""

        ext_map = {"JPEG": ".jpeg", "JPG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
        ext = ext_map.get(self.fmt, ".jpeg")

        filename = f"{timestamp}_{seed_short}{suffix}{ext}"
        
        # ---- изменение 2: подпапка с именем модели ----
        # Очищаем имя модели от недопустимых символов (опционально)
        safe_model_name = model_name.replace('/', '_').replace('\\', '_')
        model_folder = self.output_dir / safe_model_name
        model_folder.mkdir(parents=True, exist_ok=True)
        output_path = model_folder / filename

        # Метаданные остаются без изменений
        sd_metadata = (
            f"{prompt}\n"
            f"Negative prompt: {negative_prompt}\n"
            f"Steps: {num_steps}, Sampler: {sampler_name}, Schedule type: Karras, "
            f"CFG scale: {guidance_scale}, Seed: {seed}, Size: {width}x{height}, "
            f"Model: {model_name}, RNG: CPU"
        )

        # Сохранение (без изменений)
        if self.fmt == "PNG":
            pnginfo = PngInfo()
            pnginfo.add_text("Comment", sd_metadata)
            image.save(output_path, "PNG", pnginfo=pnginfo)
        elif self.fmt == "WEBP":
            image.save(output_path, "WEBP", quality=self.quality, method=6)
        else:
            image.save(
                output_path, "JPEG",
                quality=min(self.quality, 100),
                comment=sd_metadata.encode('utf-8'),
                optimize=True
            )

        return output_path
