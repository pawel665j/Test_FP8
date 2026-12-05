"""
Модуль апскейла изображений.
R-ESRGAN 4x+ (RealESRGAN_x4plus) — лучший для фотореализма.
Реализован ручной тайлинг с перекрытием (overlap) и feathering для корректной склейки.
"""

import os
import torch
from pathlib import Path
from PIL import Image
import numpy as np

from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from tiling_utils import paste_with_feather, compute_tiles

_UPSCALER_CACHE = {}
MODEL_NAME = "RealESRGAN_x4plus"
MODEL_URL = f"https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/{MODEL_NAME}.pth"



def get_upscaler(scale: int = 4, device: str = "cuda:0"):
    """
    Загружает RealESRGAN без внутреннего тайлинга (tile=0).
    Тайлинг будем делать сами.
    """
    cache_key = f"{scale}|{device}"
    if cache_key in _UPSCALER_CACHE:
        return _UPSCALER_CACHE[cache_key]

    model_path = f"models/upscale/{MODEL_NAME}.pth"
    if not os.path.exists(model_path):
        os.makedirs("models/upscale", exist_ok=True)
        print(f"[UPSCALE] Downloading {MODEL_NAME}...")
        torch.hub.download_url_to_file(MODEL_URL, model_path)
        print(f"[UPSCALE] Downloaded: {model_path}")

    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    upsampler = RealESRGANer(
        scale=scale,
        model_path=model_path,
        model=model,
        tile=0,           # отключаем встроенный тайлинг
        tile_pad=0,
        pre_pad=0,
        half=torch.cuda.is_available(),
        device=torch.device(device)
    )
    _UPSCALER_CACHE[cache_key] = upsampler
    return upsampler


def upscale_image(
    input_path: str,
    output_path: str = "",
    scale: int = 4,
    device: str = "cuda:0",
    tile: int = 0,          # игнорируется, используем tile_width/tile_height
    tile_pad: int = 10,     # будет использоваться как overlap
    tile_width: int = 0,
    tile_height: int = 0
) -> str:
    """
    Апскейл через R-ESRGAN с ручным тайлингом и feathering.
    Параметры tile_width/tile_height задают размер тайла (обычно 1344).
    tile_pad = overlap в пикселях (рекомендуется 64-128).
    """
    input_p = Path(input_path)
    if not input_p.exists():
        raise FileNotFoundError(f"Image not found: {input_path}")

    if not output_path:
        output_path = str(input_p.with_suffix('')) + f"_upscaled{input_p.suffix}"

    # Определяем размер тайла и перекрытие
    if tile_width > 0 and tile_height > 0:
        tile_w = tile_width
        tile_h = tile_height
    elif tile_width > 0:
        tile_w = tile_h = tile_width
    elif tile_height > 0:
        tile_w = tile_h = tile_height
    else:
        tile_w = tile_h = 1344      # стандарт для 16GB VRAM

    overlap = tile_pad if tile_pad > 0 else 64   # перекрытие (64-128)

    print(f"[UPSCALE] Loading: {input_p.name}")
    img = Image.open(input_path).convert("RGB")
    w, h = img.size
    print(f"[UPSCALE] Input: {w}x{h}")

    # Предварительный апскейл через Lanczos (целевое разрешение)
    target_w = w * scale
    target_h = h * scale
    img_large = img.resize((target_w, target_h), Image.LANCZOS)
    print(f"[UPSCALE] Pre-upscale (Lanczos): {target_w}x{target_h}")

    # Загружаем upscaler (без внутреннего тайлинга)
    upscaler = get_upscaler(scale=scale, device=device)
    print(f"[UPSCALE] R-ESRGAN 4x+ | Manual tiling | Tile: {tile_w}x{tile_h} | Overlap: {overlap}")

    # Если изображение помещается в один тайл — обрабатываем целиком
    if target_w <= tile_w and target_h <= tile_h:
        print(f"[UPSCALE] Single tile processing...")
        img_np = np.array(img_large)
        output_np, _ = upscaler.enhance(img_np, outscale=1)   # outscale=1 т.к. уже увеличены
        result = Image.fromarray(output_np)
        result.save(output_path, "PNG")
        print(f"[UPSCALE] Saved: {output_path}")
        return output_path

    # Ручной тайлинг
    coords, tiles_x, tiles_y = compute_tiles(target_w, target_h, tile_w, tile_h, overlap)
    total_tiles = len(coords)
    print(f"[UPSCALE] Tiles: {tiles_x}x{tiles_y} = {total_tiles}")

    result_img = Image.new("RGB", (target_w, target_h))

    for tile_count, (x1, y1, x2, y2, tx, ty) in enumerate(coords, 1):
        tile = img_large.crop((x1, y1, x2, y2))
        print(f"  Tile {tile_count}/{total_tiles}: {x1},{y1} -> {x2},{y2} ({tile.size[0]}x{tile.size[1]})")

        # Апскейл тайла (outscale=1, т.к. изображение уже увеличено до целевого разрешения)
        tile_np = np.array(tile)
        enhanced_np, _ = upscaler.enhance(tile_np, outscale=1)
        enhanced = Image.fromarray(enhanced_np)

        # Вставка с feathering
        paste_with_feather(result_img, enhanced, x1, y1, overlap, tx, ty)

    result_img.save(output_path, "PNG")
    print(f"[UPSCALE] Done: {result_img.size[0]}x{result_img.size[1]}")
    print(f"[UPSCALE] Saved: {output_path}")
    return output_path


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python upscale.py <image_path> [scale] [tile_width] [output_path]")
        sys.exit(1)
    img_path = sys.argv[1]
    scale = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    tile_sz = int(sys.argv[3]) if len(sys.argv) > 3 else 1344
    out_path = sys.argv[4] if len(sys.argv) > 4 else ""
    upscale_image(img_path, out_path, scale=scale, tile_width=tile_sz, tile_height=tile_sz, tile_pad=64)
