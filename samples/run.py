#!/usr/bin/env python3
"""
🧈 ХРЕНЬ НА ПОСТНОМ МАСЛЕ 🧈
ДВИЖОК ГЕНЕРАЦИИ.
Принимает AppConfig. Не содержит input() или меню.
Безопасен для запуска в потоках (threading).
БЕЗ FORGE — все генераторы автономные (diffusers + custom).
"""
import os
import time
import threading
from pathlib import Path

import torch
torch.set_float32_matmul_precision('high')

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

# Отключаем torch.compile/dynamo полностью (нет Triton на Windows)
import torch._dynamo
torch._dynamo.config.disable = True

from config_loader import validate_config, CONFIGS_DIR
from model_loader import ModelLoader
from prompt.processor import PromptProcessor
from generator import ImageGenerator
from app_config import AppConfig
from monitor import SystemMonitor
from flux_generator import FluxGenerator
from krea_generator import KreaGenerator
from colors import (
    project_logo, banner, section, success, error, warning, info, debug,
    stage, progress_bar, timing, vram_info, cpu_info, ram_info,
    file_saved, model_loaded, separator, Colors
)

# ============================================================================
# Krea2 Generator — использует KreaGenerator (standalone, без Forge)
# ============================================================================

class Krea2Generator:
    """Krea2 generator — standalone KreaGenerator (SingleStreamDiT, FP8 on Blackwell)."""
    
    def __init__(self, app_config):
        self.app_config = app_config
        self._generator = None
        self._loaded = False
    
    def _load_generator(self):
        """Loads KreaGenerator (standalone, no Forge)."""
        if self._loaded:
            return self._generator
        
        self._generator = KreaGenerator(self.app_config)
        self._loaded = True
        return self._generator
    
    def generate(self, prompt, negative_prompt="", width=1024, height=1024, num_steps=28,
                  guidance_scale=5.5, num_images=1, seed=None, model_name="KREA2"):
        """Generate image using standalone KreaGenerator."""
        gen = self._load_generator()
        gen.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            num_images=num_images,
            seed=seed,
            model_name=model_name
        )
    
    def unload(self):
        if self._generator:
            self._generator.unload()
            self._generator = None
            self._loaded = False
            torch.cuda.empty_cache()


class SDLoaderWrapper:
    """Wrapper for ModelLoader (SD/SDXL)."""
    
    def __init__(self, model_path, torch_dtype, device):
        self.model_path = model_path
        self.torch_dtype = torch_dtype
        self.device = device
        self.pipe = None
        self._loader = None
    
    def load(self, performance_config):
        from model_loader import ModelLoader
        self._loader = ModelLoader(
            model_path=self.model_path,
            torch_dtype=self.torch_dtype,
            use_safetensors=True,
            is_sdxl=False,
            add_watermark=False,
            scheduler_config={},
            device=self.device
        )
        self.pipe = self._loader.load(performance_config=performance_config)
        return self.pipe
    
    def reload_for_generation(self):
        if self._loader:
            self._loader.reload_for_generation()
    
    def offload_to_ram(self, keep_vae_on_gpu=True):
        if self._loader:
            self._loader.offload_to_ram(keep_vae_on_gpu=keep_vae_on_gpu)
    
    def unload(self):
        if self._loader:
            self._loader.unload()
        self.pipe = None
        torch.cuda.empty_cache()


# КЭШ загрузчиков: ключ = (model_path, device) -> ModelLoader
_LOADER_CACHE: dict = {}
_LOADER_LOCK = threading.Lock()


def _get_cache_key(model_path: str, device: str) -> str:
    return f"{Path(model_path).resolve()}|{device}"


def start_worker(app_config: AppConfig, skip_cache: bool = False):
    """
    Основная функция рабочего процесса.
    
    Args:
        app_config: Централизованный объект конфигурации.
        skip_cache: Если True — не кэшировать модель.
    """
    config = app_config.raw_config
    device = app_config.device_config["generation"]
    model_p = app_config.model_path
    is_sdxl = app_config.is_sdxl
    
    # Определяем тип модели
    model_name_lower = model_p.name.lower()
    is_flux = "flux" in model_name_lower
    is_krea = "krea" in model_name_lower or "krea2" in model_name_lower
    
    # Красивый запуск воркера
    if is_krea:
        pipeline_type = "KREA2"
    elif is_flux:
        pipeline_type = "FLUX"
    else:
        pipeline_type = "SDXL" if is_sdxl else "SD 1.5"
    section(f"WORKER START — {pipeline_type}", "🚀")
    info(f"Device: {device} | Pipeline: {pipeline_type}")
    
    monitor = SystemMonitor(device)
    section("SYSTEM STATUS", "💻")
    cpu = monitor.get_cpu_info()
    ram = monitor.get_ram_info()
    vram = monitor.get_vram_info()
    cpu_info(cpu['usage_percent'])
    ram_info(ram['used_gb'], ram['total_gb'])
    if vram['available']:
        vram_info(vram['allocated_gb'], vram['total_gb'])
    
    _t_start = time.time()
    _t_stage = _t_start
    
    def _log_timing(stage_name: str):
        nonlocal _t_stage
        elapsed = time.time() - _t_stage
        total = time.time() - _t_start
        timing(stage_name, elapsed)
        _t_stage = time.time()

    loader = None
    krea_generator = None
    flux_generator = None
    try:
        # 1. Валидация конфига для FLUX
        if not is_flux:
            validate_config(config, pipeline_type="sdxl" if is_sdxl else "sd")
        
        output_p = app_config.get_output_dir()
        
        section("MODEL INFO", "📦")
        info(f"Model: {model_p.name}")
        info(f"Config: {app_config.config_path.name}")
        _log_timing("Config load + safety check")

        # 2. Инициализация загрузчика (с кэшированием)
        cache_key = _get_cache_key(str(model_p), device)
        
        with _LOADER_LOCK:
            if not skip_cache and cache_key in _LOADER_CACHE:
                info("Model found in cache. Fast reload...")
                loader = _LOADER_CACHE[cache_key]
                loader.reload_for_generation()
                pipe = loader.pipe
            else:
                # SD/SDXL: используем ModelLoader (diffusers)
                loader = SDLoaderWrapper(
                    model_path=model_p,
                    torch_dtype=app_config.torch_dtype,
                    device=device,
                )
                pipe = loader.load(performance_config=config["performance"])
                
                if not skip_cache:
                    _LOADER_CACHE[cache_key] = loader
        
        load_stage = "Model load" if (skip_cache or cache_key not in _LOADER_CACHE) else "Model reload from cache"
        _log_timing(load_stage)
        
        # 3. Инициализация умного процессора с пресетами
        presets_path = config.get("presets_path")
        if presets_path is None:
            config_name = app_config.config_path.stem
            auto_presets = CONFIGS_DIR / f"{config_name}_presets.json"
            if auto_presets.exists():
                presets_path = str(auto_presets)
            else:
                auto_presets_sub = CONFIGS_DIR / "presets" / f"{config_name}_presets.json"
                if auto_presets_sub.exists():
                    presets_path = str(auto_presets_sub)
                else:
                    auto_presets_root = Path(f"{config_name}_presets.json")
                    if auto_presets_root.exists():
                        presets_path = str(auto_presets_root)
        
        is_pony_model = "pony" in model_p.name.lower()
        if is_pony_model:
            warning(f"Auto score_ tags enabled for {model_p.name}")
        
        # Получаем параметры из конфига
        gen = config["generation"]
        
        # Инициализация нового PromptProcessor со всеми параметрами
        processor = PromptProcessor(
            pipe=pipe,
            presets_path=presets_path,
            safety_config_path=str(app_config.config_path) if "safety" in config else None,
            is_pony=is_pony_model,
            clip_skip=config.get("scheduler", {}).get("clip_skip", 1),
            dtype=app_config.torch_dtype,
            device=device
        )
        
        # Обработка промптов через новый процессор (создаёт эмбеддинги)
        final_prompt = gen["prompt"]
        final_negative = gen.get("negative_prompt", "")
        
        # Параметры генерации
        width = gen.get("width", 1024)
        height = gen.get("height", 1344)
        guidance = gen.get("guidance_scale", 5.5)
        steps = gen.get("num_steps", 40)
        
        section("PROMPT PROCESSING", "✍️")
        info(f"Prompt: {final_prompt[:80]}...")
        info(f"Params: {width}x{height} | CFG:{guidance} | Steps:{steps}")
        
        # Создаём эмбеддинги через процессор
        embeddings = processor.process_prompts(final_prompt, final_negative)
        
        if is_krea:
            # Krea2 pipeline initialization
            section("KREA2 PIPELINE", "⚡")
            krea_generator = Krea2Generator(app_config)
        elif is_flux:
            # FLUX pipeline initialization
            section("FLUX PIPELINE", "⚡")
            flux_generator = FluxGenerator(app_config)
        else:
            # SD/SDXL pipeline initialization
            section("SD PIPELINE", "🎨")
            generator = ImageGenerator(
                pipe=pipe,
                prompt_processor=processor,
                output_dir=output_p,
                is_sdxl=is_sdxl,
                model_loader=loader,
                offload_after_generation=True,
                output_config={
                    "format": app_config.get_output_format(),
                    "quality": app_config.get_output_quality()
                },
                upscale_config=app_config.upscale_config,
                config_path=str(app_config.config_path)
            )
        
        _log_timing("Prompt processing + generator init")
        
        if is_krea:
            # Krea2 generation
            section("GENERATION", "🖼️")
            krea_generator.generate(
                prompt=final_prompt,
                negative_prompt=final_negative,
                width=width,
                height=height,
                num_steps=steps,
                guidance_scale=guidance,
                num_images=gen.get("num_images", 1),
                seed=gen.get("seed"),
                model_name=model_p.name
            )
            return krea_generator
        elif is_flux:
            # FLUX generation
            section("GENERATION", "🖼️")
            flux_generator.generate(
                prompt=final_prompt,
                negative_prompt=final_negative,
                width=width,
                height=height,
                num_steps=steps,
                guidance_scale=guidance,
                num_images=gen.get("num_images", 1),
                seed=gen.get("seed"),
                model_name=model_p.name
            )
            return flux_generator
        else:
            # SD/SDXL generation
            section("GENERATION", "🖼️")
            generator.generate(
                prompt=final_prompt,
                negative_prompt=final_negative,
                prompt_embeds=embeddings.get("prompt_embeds"),
                negative_prompt_embeds=embeddings.get("negative_prompt_embeds"),
                pooled_prompt_embeds=embeddings.get("pooled_prompt_embeds"),
                negative_pooled_prompt_embeds=embeddings.get("negative_pooled_prompt_embeds"),
                width=width,
                height=height,
                num_steps=steps,
                guidance_scale=guidance,
                num_images=gen.get("num_images", 1),
                seed=gen.get("seed"),
                model_name=model_p.name,
                sampler_name="DPM++ 2M SDE Karras"
            )
            
            if hasattr(generator, 'wait_for_upscale'):
                generator.wait_for_upscale()
            return generator

    except Exception as e:
        print(f"\n{Colors.BOLD}{Colors.RED}╔══════════════════════════════════════════════════╗{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.RED}║{Colors.RESET} {Colors.BOLD}{Colors.RED}  💥 CRITICAL ERROR: {e}{Colors.RESET}{Colors.BOLD}{Colors.RED}║{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.RED}╚══════════════════════════════════════════════════╝{Colors.RESET}")
        import traceback
        traceback.print_exc()
        if loader is not None:
            cache_key = _get_cache_key(str(model_p), device)
            with _LOADER_LOCK:
                _LOADER_CACHE.pop(cache_key, None)
            section("CLEANUP", "🧹")
            info(f"Unloading worker on {device}...")
            loader.unload()
        if krea_generator is not None:
            krea_generator.unload()
        if flux_generator is not None:
            flux_generator.unload()
    finally:
        _log_timing("Generation complete")
        
        if loader is not None:
            if not skip_cache:
                section("CACHE OFFLOAD", "💾")
                info("Offloading model to RAM for reuse...")
                loader.offload_to_ram(keep_vae_on_gpu=False)
            else:
                section("FULL UNLOAD", "🗑️")
                info(f"Skip cache mode — full unload on {device}...")
                cache_key = _get_cache_key(str(model_p), device)
                with _LOADER_LOCK:
                    _LOADER_CACHE.pop(cache_key, None)
                loader.unload()
        if krea_generator is not None:
            krea_generator.unload()
        if flux_generator is not None:
            flux_generator.unload()
        _log_timing("Cleanup / offload")
        total_elapsed = time.time() - _t_start
        
        # Финальный баннер
        print(f"\n{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}{'╔' + '╗'.ljust(79, '═') + '╣'}{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET} {Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}  ✅ WORKER COMPLETED ON {device.upper()}  {Colors.RESET}{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET} {Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}  Total time: {total_elapsed:.2f}s{Colors.RESET}{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}║{Colors.RESET}")
        print(f"{Colors.BOLD}{Colors.BG_GREEN}{Colors.BLACK}╚══════════════════════════════════════════════════╝{Colors.RESET}")
