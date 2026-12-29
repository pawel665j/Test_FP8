"""
Модуль сохранения изображений.
Форматы: PNG (дефолт), JPEG, WEBP.
Метаданные совместимы с Forge/A1111 (вкладка PNG Info):
    PNG  -> текстовый чанк "parameters"
    JPEG -> EXIF UserComment (piexif)
    WEBP -> EXIF UserComment (piexif)
"""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from preview import Previewer
_PREVIEW = Previewer()


def set_preview_enabled(enabled: bool) -> None:
    """Публичный переключатель Tk-превью (использует web-UI)."""
    _PREVIEW.enabled = bool(enabled)

try:
    import piexif
    import piexif.helper
except ImportError:
    piexif = None


@dataclass(frozen=True)
class GenerationMetadata:
    """Parameter Object для ImageSaver.save_image."""
    prompt: str
    negative_prompt: str = ""
    model_name: str = ""
    num_steps: int = 0
    guidance_scale: float = 0.0
    seed: int = 0
    width: int = 0
    height: int = 0
    sampler_name: str = ""
    is_sdxl: bool = False


class ImageSaver:
    """Сохраняет изображения с метаданными, читаемыми Forge/A1111."""

    def __init__(self, output_dir: Path, fmt: str = "PNG", quality: int = 95):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fmt = fmt.upper()
        self.quality = quality
        if piexif is None and self.fmt in ("JPEG", "JPG", "WEBP"):
            print("[ImageSaver] ВНИМАНИЕ: piexif не установлен — метаданные "
                  "JPEG/WEBP не будут видны в Forge. Установи: "
                  "pip install piexif -i https://pypi.tuna.tsinghua.edu.cn/simple")

    def _unique_path(self, stem: str, ext: str) -> Path:
        """Никогда не перезаписывать: 142530_123456.png -> 142530_123456_1.png"""
        path = self.output_dir / f"{stem}{ext}"
        n = 1
        while path.exists():
            path = self.output_dir / f"{stem}_{n}{ext}"
            n += 1
        return path

    @staticmethod
    def _exif_bytes(metadata: str) -> bytes | None:
        """EXIF UserComment в кодировке unicode — кириллица переживает round-trip."""
        if piexif is None:
            return None
        return piexif.dump({
            "Exif": {
                piexif.ExifIFD.UserComment: piexif.helper.UserComment.dump(
                    metadata, encoding="unicode"
                )
            }
        })

    def save_image(self, image: Image.Image, meta: GenerationMetadata) -> Path:
        """Сохраняет изображение с метаданными. Возвращает путь к файлу."""
        timestamp = datetime.now().strftime("%d%m%y_%H%M")
        suffix = "_xl" if meta.is_sdxl else ""
        ext_map = {"JPEG": ".jpeg", "JPG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
        ext = ext_map.get(self.fmt, ".png")
        output_path = self._unique_path(f"{timestamp}{suffix}", ext)

        sd_metadata = (
            f"{meta.prompt}\n"
            f"Negative prompt: {meta.negative_prompt}\n"
            f"Steps: {meta.num_steps}, Sampler: {meta.sampler_name}, "
            f"Schedule: flow-match (dynamic shift), "
            f"CFG scale: {meta.guidance_scale}, Seed: {meta.seed}, "
            f"Size: {meta.width}x{meta.height}, "
            f"Model: {meta.model_name}"
        )

        if self.fmt == "PNG":
            pnginfo = PngInfo()
            pnginfo.add_text("parameters", sd_metadata)
            image.save(output_path, "PNG", pnginfo=pnginfo)
        elif self.fmt == "WEBP":
            exif = self._exif_bytes(sd_metadata)
            opts = {"quality": self.quality, "method": 6}
            if exif:
                opts["exif"] = exif
            image.save(output_path, "WEBP", **opts)
        else:
            if image.mode != "RGB":
                image = image.convert("RGB")
            exif = self._exif_bytes(sd_metadata)
            if exif:
                image.save(output_path, "JPEG", quality=min(self.quality, 100),
                           exif=exif, optimize=True)
            else:
                # запасной вариант без piexif: хотя бы COM-комментарий
                image.save(output_path, "JPEG", quality=min(self.quality, 100),
                           comment=sd_metadata.encode("utf-8"), optimize=True)
        _PREVIEW.show(output_path)
        return output_path
