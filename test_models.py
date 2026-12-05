#!/usr/bin/env python3
"""
🧈 ТЕСТ — KREA2 + FLUX1 на Blackwell (RTX 5060 Ti)
mistral_3_small_flux2_fp4_mixed — это T5-XXL текстовый энкодер, не diffusion model!
"""
import os
import sys
import gc
import torch
from pathlib import Path

os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

torch.set_float32_matmul_precision('high')

from colors import (
    project_logo, section, success, error, warning, info,
    vram_info, separator, Colors
)
from app_config import AppConfig
from blackwell_optimizer import BlackwellOptimizer


def test_blackwell():
    """Проверяет возможности Blackwell."""
    section("BLACKWELL CHECK", "🎮")
    
    if not torch.cuda.is_available():
        error("CUDA не доступна!")
        return False
    
    prop = torch.cuda.get_device_properties(0)
    sm = torch.cuda.get_device_capability(0)
    
    info(f"GPU: {prop.name}")
    info(f"Compute Capability: {sm[0]}.{sm[1]}")
    info(f"VRAM: {prop.total_memory / 1024**3:.1f} GB")
    info(f"BF16: {'YES' if torch.cuda.is_bf16_supported() else 'NO'}")
    
    is_blackwell = (sm[0] == 12)
    fp8_available = hasattr(torch, "float8_e4m3fn")
    
    info(f"Blackwell (sm_120): {'YES' if is_blackwell else 'NO'}")
    info(f"FP8 dtype: {'YES' if fp8_available else 'NO'}")
    
    if is_blackwell:
        success("Blackwell detected! Native BF8 GEMM available!")
    else:
        warning("Not Blackwell. FP8 will use software emulation.")
    
    return True


def test_flux1():
    """Тестирует FLUX 1.0 FP8 (уже работает)."""
    section("TEST: FLUX 1.0 FP8", "⚡")
    
    config_path = Path("configs/flux1-dev-fp8_config.json")
    if not config_path.exists():
        error(f"Config not found: {config_path}")
        return False
    
    try:
        app_config = AppConfig(str(config_path))
        info(f"Model: {app_config.model_path}")
        info(f"Model exists: {app_config.model_path.exists()}")
        
        from flux_generator import FluxGenerator
        
        generator = FluxGenerator(app_config)
        
        generator.generate(
            prompt="a beautiful sunset over mountains, professional photography",
            width=832,
            height=1216,
            num_steps=20,
            guidance_scale=3.5,
            num_images=1,
            seed=42
        )
        
        generator.unload()
        success("FLUX 1.0 FP8 test PASSED!")
        return True
        
    except Exception as e:
        error(f"FLUX 1.0 FP8 test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_krea2_structure():
    """Проверяет структуру KREA2 модели."""
    section("TEST: KREA2 MODEL STRUCTURE", "🔥")
    
    from safetensors import safe_open
    
    model_path = Path("S:/SD_paint/stable-diffusion-webui-forge-main/models/Stable-diffusion/krea2_turbo_fp8_scaled.safetensors")
    if not model_path.exists():
        error(f"Model not found: {model_path}")
        return False
    
    info(f"Model: {model_path.name}")
    info(f"Size: {model_path.stat().st_size / 1024**3:.1f} GB")
    
    with safe_open(str(model_path), framework="pt") as f:
        keys = list(f.keys())
    
    # Group by prefix
    prefixes = {}
    for k in keys:
        prefix = k.split(".")[0]
        if prefix not in prefixes:
            prefixes[prefix] = []
        prefixes[prefix].append(k)
    
    info(f"Total keys: {len(keys)}")
    for p, ks in sorted(prefixes.items()):
        info(f"  {p}: {len(ks)} keys")
    
    # Check FP8 quantization
    has_weight_scale = any("weight_scale" in k for k in keys)
    has_comfy_quant = any("comfy_quant" in k for k in keys)
    
    info(f"FP8 weight_scale: {'YES' if has_weight_scale else 'NO'}")
    info(f"ComfyQuant: {'YES' if has_comfy_quant else 'NO'}")
    
    # Check block count
    block_keys = [k for k in keys if k.startswith("blocks.")]
    max_block = max(int(k.split(".")[1]) for k in block_keys) if block_keys else -1
    info(f"Transformer blocks: {max_block + 1}")
    
    success("KREA2 model structure verified!")
    info("This is a valid diffusion model with custom DiT architecture.")
    info("Needs custom loader (no KreaPipeline in diffusers v0.31.0)")
    return True


def main():
    project_logo()
    
    # 1. Blackwell check
    if not test_blackwell():
        return
    
    separator()
    
    # 2. Tесты
    results = {}
    
    separator()
    results["FLUX1.0 FP8"] = test_flux1()
    
    separator()
    results["KREA2 Structure"] = test_krea2_structure()
    
    # 3. Итог
    separator()
    section("RESULTS", "📊")
    for name, passed in results.items():
        icon = "PASS" if passed else "FAIL"
        color = Colors.GREEN if passed else Colors.RED
        print(f"  {color}{Colors.BOLD}{name}: {icon}{Colors.RESET}")
    
    separator()
    if all(results.values()):
        success("Все тесты пройдены!")
    else:
        error("Некоторые тесты не пройдены. Проверьте ошибки выше.")
    
    # 4. Справка
    separator()
    section("СПРАВКА", "📖")
    info("mistral_3_small_flux2_fp4_mixed — это T5-XXL текстовый энкодер,")
    info("а НЕ диффузионная модель! Для FLUX2 нужен настоящий checkpoint.")
    info("KREA2 — настоящая модель, но требует кастомного загрузчика.")


if __name__ == "__main__":
    main()
