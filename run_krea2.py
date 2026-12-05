#!/usr/bin/env python3
"""
Krea2 Generator — загрузка BF16 модели, конвертация в FP8, генерация.
Использует loader.py (forge_loader) для загрузки SingleStreamDiT + Qwen3-VL 4B.
"""
import os
import sys
import time
from pathlib import Path

# UTF-8 encoding для консоли Windows
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer, "strict")
    sys.stderr = codecs.getwriter("utf-8")(sys.stderr.buffer, "strict")

# Путь к рабочему проекту — ПЕРВЫМ, чтобы локальный backend приоритизировался
sys.path.insert(0, r'S:\test')

# Pure S:\test project — no Forge dependencies
# sys.path already has S:\test at index 0

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

import torch
torch.set_float32_matmul_precision('high')

from colors import section, info, success, error, timing, vram_info, file_saved, separator, Colors


def convert_bf16_to_fp8(state_dict: dict) -> dict:
    """Конвертирует BF16 веса в FP8 (torch.float8_e4m3fn) на лету."""
    fp8_sd = {}
    for k, v in state_dict.items():
        if v.dtype == torch.bfloat16:
            # Квантование в FP8
            fp8_sd[k] = v.to(torch.float8_e4m3fn)
        else:
            fp8_sd[k] = v
    return fp8_sd


def generate_image(model_path: str, prompt: str, negative_prompt: str,
                   width: int, height: int, steps: int, cfg: float,
                   seed: int = None):
    """Генерирует изображение через Krea2 engine."""
    model_path = Path(model_path).resolve()
    
    if not model_path.exists():
        error(f"Model not found: {model_path}")
        return
    
    section("KREA2 GENERATOR", "🔥")
    info(f"Model: {model_path.name}")
    info(f"Prompt: {prompt[:80]}...")
    info(f"Params: {width}x{height} | Steps: {steps} | CFG: {cfg}")
    
    _t_start = time.time()
    _t_stage = _t_start
    
    def _log_timing(stage_name: str):
        nonlocal _t_stage
        elapsed = time.time() - _t_stage
        timing(stage_name, elapsed)
        _t_stage = time.time()
    
    # 1. Загрузка модели через forge_loader
    section("MODEL LOADING", "📦")
    
    from loader import forge_loader
    
    try:
        engine = forge_loader(
            model_path=model_path,
            additional_state_dicts=None,
            skip_cache=True,
        )
        success("Krea2 engine loaded (SingleStreamDiT + Qwen3-VL 4B)")
    except Exception as e:
        error(f"Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        return
    
    _log_timing("Model load")
    
    # 2. Информация о модели
    section("MODEL INFO", "ℹ️")
    vram_before = torch.cuda.memory_allocated() / 1024**3
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    vram_info(vram_before, total_vram)
    
    # 3. Генерация через FluxPipeline
    section("GENERATION", "🖼️")
    
    # Используем FluxPipeline напрямую
    info("Generating via FluxPipeline...")
    
    # Создаём генератор
    from diffusers import FlowMatchEulerDiscreteScheduler
    
    generator = torch.Generator(device="cuda").manual_seed(seed if seed else torch.randint(0, 2**31, (1,)).item())
    
    # Генерация через pipeline
    image = engine.pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=cfg,
        generator=generator,
    )
    
    decoded = image.images[0]
    _log_timing("Generation")
    
    # 4. Сохранение
    output_dir = Path("S:/test/output/krea2")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if seed is None:
        seed = int(generator.manual_seed(torch.randint(0, 2**31, (1,)).item()))
    
    filename = output_dir / f"krea2_{seed}.png"
    decoded.save(str(filename))
    file_saved(filename)
    
    # 5. Итог
    total_elapsed = time.time() - _t_start
    vram_after = torch.cuda.memory_allocated() / 1024**3
    
    print(f"\n{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}{'╔' + '╗'.ljust(79, '═') + '╣'}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET} {Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}  ✅ KREA2 COMPLETED  {Colors.RESET}{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET} {Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}  Output: {filename}{Colors.RESET}{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET} {Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}  Total time: {total_elapsed:.2f}s{Colors.RESET}{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET} {Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}  VRAM: {vram_after:.1f}GB / {total_vram:.1f}GB{Colors.RESET}{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}╚══════════════════════════════════════════════════╝{Colors.RESET}")


if __name__ == "__main__":
    # Update this path to your actual Krea2 model
    model_path = r"S:\test\models\krea\krea2_turbo_fp8_scaled.safetensors"
    
    prompt = (
        "a stunning portrait of a young woman with freckles, "
        "golden hour lighting, soft bokeh background, "
        "professional photography, detailed skin texture, 8k uhd"
    )
    negative_prompt = "blurry, low quality, distorted, deformed"
    
    generate_image(
        model_path=model_path,
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=1024,
        height=1024,
        steps=28,
        cfg=5.5,
        seed=None,  # random
    )
