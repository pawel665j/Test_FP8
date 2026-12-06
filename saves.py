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
        output_path = self.output_dir / filename

        # Метаданные остаются без изменений
        sd_metadata = (
            f"{prompt}\n"
            f"Negative prompt: {negative_prompt}\n"
            f"Steps: {num_steps}, Sampler: {sampler_name}, "
            f"Schedule: flow-match (dynamic shift), "
            f"CFG scale: {guidance_scale}, Seed: {seed}, Size: {width}x{height}, "
            f"Model: {model_name}"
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
