"""
Апскейл через ту же модель (img2img tile).
Поддерживает SD 1.5 и SDXL (включая Pony). FLUX не поддерживает img2img.
Использует готовые prompt_data от генератора, или создаёт новые через PromptProcessor.
"""

import sys
import json
import torch
from pathlib import Path
from PIL import Image
from tiling_utils import paste_with_feather, compute_tiles
from model_detector import detect_sdxl_from_weights

from diffusers import (
    StableDiffusionImg2ImgPipeline,
    StableDiffusionXLImg2ImgPipeline,
)


def tile_upscale(
    input_path: str,
    model_path: str,
    output_path: str = "",
    config: dict = None,
    config_path: str = "",
    device: str = "cuda:0",
    prompt_data: dict = None,
    is_sdxl: bool = None
) -> str:
    # === ЗАГРУЗКА КОНФИГА ===
    if config is not None:
        cfg = config
    elif config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = {}

    up = cfg.get("upscale", {})
    scale = up.get("scale", 2)
    tile_width = up.get("tile_width", 1024)
    tile_height = up.get("tile_height", 1024)
    tile_overlap = up.get("tile_pad", 128)
    denoise_strength = up.get("denoise_strength", 0.35)
    num_steps = up.get("num_steps", 20)
    guidance_scale = up.get("guidance_scale", 5.5)
    offload_mode = up.get("offload_mode", "none")
    enable_xformers = up.get("enable_xformers", False)

    dtype_str = cfg.get("model", {}).get("torch_dtype", "float16")
    if dtype_str == "float32" or cfg.get("model", {}).get("force_fp32", False):
        torch_dtype = torch.float32
    else:
        torch_dtype = torch.float16

    input_p = Path(input_path)
    if not input_p.exists():
        raise FileNotFoundError(f"Image not found: {input_path}")

    if not output_path:
        output_path = str(input_p.with_suffix('')) + f"_upscaled{input_p.suffix}"

    print(f"[MODEL_UPSCALE] Loading image: {input_p.name}")
    img = Image.open(input_path).convert("RGB")
    w, h = img.size
    print(f"[MODEL_UPSCALE] Input: {w}x{h}")

    target_w = int(round(w * scale))
    target_h = int(round(h * scale))
    img_upscaled = img.resize((target_w, target_h), Image.LANCZOS)
    print(f"[MODEL_UPSCALE] Pre-upscale: {target_w}x{target_h}")

    # Определяем тип модели по весам (только если не передан явно)
    if is_sdxl is None:
        is_sdxl = detect_sdxl_from_weights(Path(model_path))
    print(f"[MODEL_UPSCALE] Detected model type: {'SDXL' if is_sdxl else 'SD 1.5'}")

    # Проверка на FLUX
    if "flux" in Path(model_path).name.lower():
        raise NotImplementedError(
            "FLUX does not support img2img upscale. Use 'realesrgan' type in config."
        )

    # === ЗАГРУЗКА ПАЙПЛАЙНА ===
    if is_sdxl:
        print(f"[MODEL_UPSCALE] Loading SDXL model on {device} (dtype: {torch_dtype})...")
        pipe = StableDiffusionXLImg2ImgPipeline.from_single_file(
            model_path, torch_dtype=torch_dtype, use_safetensors=True
        )
    else:
        print(f"[MODEL_UPSCALE] Loading SD 1.5 model on {device} (dtype: {torch_dtype})...")
        pipe = StableDiffusionImg2ImgPipeline.from_single_file(
            model_path, torch_dtype=torch_dtype, use_safetensors=True
        )

    pipe = pipe.to(device)

    if up.get("enable_vae_slicing", False):
        pipe.enable_vae_slicing()
    else:
        pipe.disable_vae_slicing()
    if enable_xformers:
        print(f"[MODEL_UPSCALE] Using PyTorch SDPA")

    if offload_mode == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif offload_mode == "model":
        pipe.enable_model_cpu_offload()

    # === ПРОМПТЫ / EMBEDDINGS ===
    # Если есть готовые embeddings от генератора — используем их (переносим на нужный GPU)
    # Если нет — создаём через PromptProcessor
    if prompt_data is not None and len(prompt_data) > 0:
        print(f"[MODEL_UPSCALE] Reusing precomputed embeddings from generation")
        # Переносим тензоры на нужный device
        for key in list(prompt_data.keys()):
            val = prompt_data[key]
            if hasattr(val, 'to') and hasattr(val, 'device'):
                if str(val.device) != device:
                    prompt_data[key] = val.to(device)
                    print(f"  [MODEL_UPSCALE] Moved {key} from {val.device} to {device}")
        # Проверяем, что данные валидны (есть embeddings или строки)
        has_embeds = any(k in prompt_data for k in ["prompt_embeds", "prompt"])
        if not has_embeds:
            print(f"  [MODEL_UPSCALE] prompt_data invalid, regenerating...")
            prompt_data = None
    
    if prompt_data is None or len(prompt_data) == 0:
        print(f"[MODEL_UPSCALE] Generating via PromptProcessor")
        from prompt import PromptProcessor
        gen = cfg.get("generation", {})
        prompt = gen.get("prompt", "")
        negative_prompt = gen.get("negative_prompt", "")
        clip_skip = cfg.get("scheduler", {}).get("clip_skip", 1)
        processor = PromptProcessor(
            pipe=pipe,
            presets_path=None,
            safety_config_path=None,
            is_pony=False,
            clip_skip=clip_skip,
            dtype=torch_dtype,
            device=device
        )
        prompt_data = processor.process_prompts(prompt, negative_prompt)

    base_seed = 42

    # === ОДИН ТАЙЛ ===
    if target_w <= tile_width and target_h <= tile_height:
        print(f"[MODEL_UPSCALE] Single tile processing...")
        generator = torch.Generator(device=device).manual_seed(base_seed)
        with torch.inference_mode():
            result = pipe(
                **prompt_data,
                image=img_upscaled,
                strength=denoise_strength,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                generator=generator
            ).images[0]
        result.save(output_path, "PNG")
        print(f"[MODEL_UPSCALE] Saved: {output_path}")
        del pipe
        torch.cuda.empty_cache()
        return output_path

    # === ТАЙЛИНГ ===
    print(f"[MODEL_UPSCALE] Tiling: {tile_width}x{tile_height} | Overlap: {tile_overlap}")
    result_img = Image.new("RGB", (target_w, target_h))
    coords, tiles_x, tiles_y = compute_tiles(target_w, target_h, tile_width, tile_height, tile_overlap)
    total_tiles = len(coords)
    print(f"[MODEL_UPSCALE] Tiles: {tiles_x}x{tiles_y} = {total_tiles}")

    for tile_count, (x1, y1, x2, y2, tx, ty) in enumerate(coords, 1):
        tile = img_upscaled.crop((x1, y1, x2, y2))
        print(f"  Tile {tile_count}/{total_tiles}: {x1},{y1} -> {x2},{y2} ({tile.size[0]}x{tile.size[1]})")

        tile_seed = base_seed + tile_count
        tile_generator = torch.Generator(device=device).manual_seed(tile_seed)
        with torch.inference_mode():
            tile_result = pipe(
                **prompt_data,
                image=tile,
                strength=denoise_strength,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                generator=tile_generator
            ).images[0]

        paste_with_feather(result_img, tile_result, x1, y1, tile_overlap, tx, ty)

    result_img.save(output_path, "PNG")
    print(f"[MODEL_UPSCALE] Done: {result_img.size[0]}x{result_img.size[1]}")
    print(f"[MODEL_UPSCALE] Saved: {output_path}")

    del pipe
    torch.cuda.empty_cache()
    return output_path


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python model_upscale.py <input_image> <model_path> [output_path] [config_path] [device]")
        sys.exit(1)

    input_img = sys.argv[1]
    model = sys.argv[2]
    output = sys.argv[3] if len(sys.argv) > 3 else ""
    config_path = sys.argv[4] if len(sys.argv) > 4 else ""
    device = sys.argv[5] if len(sys.argv) > 5 else "cuda:0"

    tile_upscale(input_img, model, output, config_path=config_path, device=device)
