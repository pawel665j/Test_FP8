"""
FLUX 2 Generator — standalone (NO FORGE)
FLUX.2 Klein (9B) FP8 checkpoint for Blackwell (RTX 50xx) on 2x GPU 16GB.

GPU 0: Transformer (FP8 storage / BF16 compute, layerwise casting) + VAE
GPU 1: Qwen3-8B Text Encoder (NF4)

Архитектура модели:
┌─────────────────────────────────────────────────┐
│  flux-2-klein-base-9b-fp8.safetensors          │
│  └── Transformer keys (double_blocks, etc.)    │
├─────────────────────────────────────────────────┤
│  GPU 0: Transformer (FP8/BF16) + VAE (BF16)   │
│  GPU 1: Qwen3-8B Text Encoder (NF4 ~5-6 GB)   │
└─────────────────────────────────────────────────┘
"""
import gc
import random
import torch
from pathlib import Path

torch.set_float32_matmul_precision('high')

from colors import section, info, warning, success, error, timing, vram_info, file_saved, separator, Colors
from blackwell_optimizer import BlackwellOptimizer
from convert_fp8_checkpoint import convert_checkpoint
from safetensors.torch import load_file as safe_load_file, save_file


class Flux2Generator:
    """
    FLUX 2 Klein — standalone generator (NO FORGE).
    FP8 checkpoint + Qwen3-8B TE on 2x GPU 16GB.
    """
    
    def __init__(self, app_config):
        self.app_config = app_config
        self.cfg = app_config.raw_config
        self._pipe = None
        self._loaded = False
        self._device_0 = "cuda:0"
        self._device_1 = "cuda:1"
        self._blackwell = None
        self._parked = False
        
        # Пути к моделям — без Forge
        self._models_dir = Path(self.cfg.get("model", {}).get("models_dir", "S:/test/models/checkpoints"))
        self._model_filename = self.cfg.get("model", {}).get("model_filename", "flux-2-klein-base-9b-fp8.safetensors")
        self.model_path = self._models_dir / self._model_filename
        
        # REPO = источник конфигов, TE, VAE, tokenizers (BF16, gated — нужен HF-токен)
        # base = недистиллированная (CFG нужен), distilled = дистиллированная (CFG отключён)
        is_base = "base" in self._model_filename.lower()
        components_dir = Path(self.cfg.get("model", {}).get("components_dir", "S:/test/models"))
        name = "FLUX.2-klein-base-9B" if is_base else "FLUX.2-klein-9B"
        self._repo = str(components_dir / name)
        self._is_base = is_base
        
        # Путь к конвертированному BF16 чекпоинту (сохраняется в _converted/ subdir)
        self._bf16_path = None
        self._converted_dir = self._models_dir / "_converted"
    
    def _init_blackwell(self, gpu_id: int):
        """Инициализирует Blackwell оптимизатор."""
        self._blackwell = BlackwellOptimizer(f"cuda:{gpu_id}")
        self._blackwell.initialize()
        self._blackwell.optimize_vram_for_16gb()
        
        info(f"Blackwell: {'YES' if self._blackwell.is_blackwell else 'NO'}")
        info(f"FP8: {'YES' if self._blackwell.fp8_supported else 'NO'}")
        info(f"BF16: {'YES' if self._blackwell.bf16_supported else 'NO'}")
    
    def _report_vram(self):
        """Report VRAM usage on all GPUs."""
        for i in range(torch.cuda.device_count()):
            total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            info(f"GPU{i}: {allocated:.1f}/{total:.1f} GB allocated, {reserved:.1f} GB reserved")
    
    def _build_pipeline(self):
        """Build FLUX.2 Klein pipeline with 2x GPU placement.

        Called once on cold start (disk → RAM → VRAM). Subsequent calls
        use the cached pipeline.
        """
        # ОЧИСТКА ПАМЯТИ
        
        # ОЧИСТКА ПАМЯТИ
        gc.collect()
        torch.cuda.empty_cache()
        section("VRAM CLEANUP", "🧹")
        info("VRAM cleared before FLUX 2 load")
        
        # Проверка: компоненты из HF-репо должны быть в кэше.
        # Если нет — запустите download_klein_components.py один раз с интернетом.
        
        # Blackwell оптимизации
        self._init_blackwell(0)
        
        # VRAM check
        free_mem = (torch.cuda.get_device_properties(0).total_memory - 
                    torch.cuda.memory_reserved(0)) / 1024**3
        section("GPU INFO", "🎮")
        info(f"GPU 0 free before load: {free_mem:.2f} GB")
        if torch.cuda.device_count() > 1:
            free_mem1 = (torch.cuda.get_device_properties(1).total_memory - 
                        torch.cuda.memory_reserved(1)) / 1024**3
            info(f"GPU 1 free before load: {free_mem1:.2f} GB")
        
        # Проверяем модель
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"FLUX 2 Klein model not found: {self.model_path}\n"
                f"Проверьте путь в конфиге или скопируйте модель в эту папку."
            )
        
        model_size = self.model_path.stat().st_size / 1024**3
        # Определяем dtype из probe
        from model_detector import probe_file
        try:
            probe = probe_file(self.model_path, detect=False)
            quant = probe.get("quantization", "")
            dt_label = quant if quant else "BF16"
        except Exception:
            dt_label = "BF16"
        section("MODEL LOADING", "📦")
        info(f"Model: {self._model_filename}")
        info(f"Size: {model_size:.1f} GB ({dt_label})")
        info(f"Path: {self.model_path}")
        
        # Проверяем наличие конвертированного BF16 файла в _converted/ поддиректории
        bf16_filename = self.model_path.name.replace('.safetensors', '_bf16_v3.safetensors')
        self._converted_dir.mkdir(parents=True, exist_ok=True)
        self._bf16_path = self._converted_dir / bf16_filename

        # Конвертируем и используем dict напрямую — БЕЗ записи на диск и повторного чтения
        if self._bf16_path.exists():
            from safetensors.torch import load_file as safe_load_file
            bf16_sd = safe_load_file(str(self._bf16_path))
            info(f"Using BF16 checkpoint from disk: {self._bf16_path.name}")
        else:
            info(f"Converting FP8 → BF16 (first time, ~3 min)...")
            bf16_sd = convert_checkpoint(str(self.model_path))
            from safetensors.torch import save_file
            save_file(bf16_sd, str(self._bf16_path))
            size_mb = sum(t.numel() * t.element_size() for t in bf16_sd.values()) / 1e6
            info(f"Saved BF16 → {self._bf16_path} ({size_mb:.0f} MB)")
            info(f"Using BF16 checkpoint from RAM: {len(bf16_sd)} tensors")

        # ===== ЗАГРУЗКА FLUX.2 KLEIN (2x GPU 16GB) =====
        try:
            from diffusers import (
                Flux2KleinPipeline,
                Flux2Transformer2DModel,
                AutoencoderKLFlux2,
            )
            from diffusers.utils import logging as dlogging
            from transformers import (
                BitsAndBytesConfig,
                Qwen3ForCausalLM,
            )
            
            # Подавить спам от diffusers
            dlogging.set_verbosity_error()
            
            REPO = self._repo
            
            # --- GPU 0: Transformer (FP8 checkpoint) ---
            # diffusers 0.43.0 from_single_file ломается на FP8 Klein
            # (конвертер пытается torch.chunk от 0-d тензора).
            # from_pretrained с subfolder ищет веса в корне репо — не находит.
            # Фикс: грузим конфиг из HF-репо, создаём модель, подменяем веса.
            # Фолбэк: base и distilled имеют идентичную архитектуру, конфиг от distilled подойдёт.
            info("Loading transformer config from local folder...")
            import json
            config_path = Path(REPO) / "transformer" / "config.json"
            if not config_path.exists():
                raise FileNotFoundError(
                    f"Transformer config not found: {config_path}\n"
                    f"Проверьте что папка {REPO}/transformer/config.json существует"
                )
            config = json.loads(config_path.read_text("utf-8"))
            
            # Загружаем конвертированный BF16 state_dict (233/233 match с HF)
            info("Loading converted BF16 weights from checkpoint...")
            bf16_sd = safe_load_file(str(self._bf16_path))
            transformer = Flux2Transformer2DModel.from_config(config)
            transformer.load_state_dict(bf16_sd, strict=True, assign=True)
            del bf16_sd
            info(f"Loaded {len(transformer.state_dict())} keys (strict=True, assign=True)")
            
            # Layerwise casting: fp8-хранение + bf16-вычисление
            # ~10-12 ГБ VRAM на GPU0 вместо ~18 ГБ
            # Исключаем модуляцию из каста: pos_embed, norm, modulation, time_guidance_embed,
            # x_embedder, context_embedder, proj_out — они должны остаться bf32/bf16
            transformer.enable_layerwise_casting(
                storage_dtype=torch.float8_e4m3fn,
                compute_dtype=torch.bfloat16,
                skip_modules_pattern=("pos_embed", "norm", "modulation", "time_guidance_embed",
                                      "x_embedder", "context_embedder", "proj_out"),
            )
            
            transformer = transformer.to(self._device_0)
            success("Transformer loaded on GPU 0 (FP8 storage / BF16 compute)")
            
            # --- GPU 0: VAE (на том же GPU, что transformer!) ---
            # VAE обязан быть на cuda:0 — иначе device-mismatch на prepare_latents
            # (_execution_device берётся от первого модуля = vae)
            info("Loading VAE on GPU 0...")
            vae = AutoencoderKLFlux2.from_pretrained(
                str(Path(REPO) / "vae"),
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
            vae = vae.to(self._device_0)
            vae.enable_slicing()
            # vae.enable_tiling() — не нужен при 832x1216, тратит VRAM
            
            # Страховка: VAE ходит в SDPA напрямую, оборачиваем decode
            from torch.nn.attention import sdpa_kernel, SDPBackend
            _orig_decode = vae.decode
            def _safe_decode(*a, **kw):
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION,
                                  SDPBackend.EFFICIENT_ATTENTION,
                                  SDPBackend.MATH]):
                    return _orig_decode(*a, **kw)
            vae.decode = _safe_decode
            
            success("VAE loaded on GPU 0")
            
            # --- GPU 1: Text Encoder (Qwen3-8B, NF4 quantized) ---
            # BF16 ≈ 16.4 ГБ не влезет в 15.9 ГБ → NF4 ≈ 5-6 ГБ
            info("Loading Qwen3-8B text encoder on GPU 1 (NF4)...")
            text_encoder = Qwen3ForCausalLM.from_pretrained(
                str(Path(REPO) / "text_encoder"),
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                ),
                device_map={"": 1},
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
            success("Text encoder loaded on GPU 1 (NF4 ~5-6 GB)")
            
            # --- Pipeline: from_pretrained подтянет scheduler/tokenizer/vae из репо ---
            # Конструктор принимает: transformer, text_encoder, vae (torch_dtype НЕ нужен)
            info("Creating Flux2KleinPipeline (2x GPU)...")
            self._pipe = Flux2KleinPipeline.from_pretrained(
                str(Path(REPO)),
                transformer=transformer,
                text_encoder=text_encoder,
                vae=vae,
                local_files_only=True,
            )
            
            # Устанавливаем is_distilled: base=False (CFG нужен), distilled=True (CFG отключён)
            self._pipe.register_to_config(is_distilled=not self._is_base)
            info(f"is_distilled={not self._is_base} (base={'base' in self._model_filename.lower()})")
            
            # Нормализуем шедулер: rectified flow требует FlowMatchEuler с dynamic shifting
            from diffusers import FlowMatchEulerDiscreteScheduler
            self._pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
                self._pipe.scheduler.config, use_dynamic_shifting=True, use_karras_sigmas=False
            )
            info("Scheduler normalized: FlowMatchEulerDiscrete with dynamic shifting")
            
            # 🔥 ЖЁСТКИЙ ФИКС: переопределяем _execution_device, чтобы пайплайн
            # ВСЕГДА считал главным устройством cuda:0 (transformer), а не cuda:1 (TE)
            class Flux2KleinPipeline2GPU(Flux2KleinPipeline):
                @property
                def _execution_device(self):
                    return torch.device("cuda:0")

            self._pipe.__class__ = Flux2KleinPipeline2GPU

            # Применяем фиксы: dynamic padding (min 512, cap 4096), no 512-cut
            from flux2_fixes import apply_flux2_fixes
            apply_flux2_fixes(self._pipe)

            # pipe.to() НЕ вызывать — компоненты уже разнесены вручную
            
            self._loaded = True
            success("FLUX 2 Klein ready! 2x GPU placement:")
            info(f"  GPU 0: Transformer (FP8/BF16 layerwise) + VAE")
            info(f"  GPU 1: Text Encoder (NF4)")
            self._report_vram()
            
            return self._pipe

        except Exception as e:
            error(f"Failed to load FLUX 2 Klein: {e}")
            import traceback
            traceback.print_exc()
            raise

    def ensure_on_gpu(self):
        """Ensure transformer+VAE are on GPU0. Reloads from RAM if parked.

        TE (Qwen3 NF4) stays on GPU1 permanently — never moved.
        """
        if self._pipe is None:
            self._pipe = self._build_pipeline()
            self._loaded = True
            self._parked = False
        elif getattr(self, "_parked", False):
            self._pipe.transformer.to(self._device_0)
            self._pipe.vae.to(self._device_0)
            self._parked = False
            info("Transformer+VAE: RAM → GPU0")
        return self._pipe

    def park_to_ram(self):
        """Move transformer+VAE to RAM, freeing GPU0. TE stays on GPU1.

        Transformer fp8 weights stay in RAM (~8.9 GB). Next ensure_on_gpu()
        reloads them to GPU0 in ~1-2 s.
        """
        if self._pipe is None or self._parked:
            return
        self._pipe.transformer.to("cpu")
        self._pipe.vae.to("cpu")
        self._parked = True
        torch.cuda.empty_cache()
        info("Transformer+VAE: GPU0 → RAM")

    def _load_pipeline(self):  # backward compatibility
        """Backward-compatible wrapper — delegates to ensure_on_gpu."""
        return self.ensure_on_gpu()

    def generate(self, prompt, negative_prompt="", width=832, height=1216, num_steps=28,
                 guidance_scale=3.5, num_images=1, seed=None, model_name="FLUX2", **kwargs):
        """Generate images using FLUX.2 Klein pipeline on 2x GPU.

        Pipeline сам кодирует текст (Qwen3-8B, chat-template, скрытые состояния слоёв 9/18/27).
        Негатив работает только при guidance_scale > 1 и is_distilled=False.
        """
        section("FLUX 2 KLEIN GENERATION", "⚡")
        info(f"Prompt: {prompt[:80]}...")
        info(f"Params: {width}x{height} | Steps: {num_steps} | CFG: {guidance_scale} | Images: {num_images}")
        info(f"Base model: {self._is_base} | is_distilled={not self._is_base}")
        info("2x GPU: GPU0=Transformer(FP8)+VAE, GPU1=TE(NF4)")
        
        pipe = self._load_pipeline()
        
        from saves import ImageSaver
        
        out_dir = Path(self.app_config.get_output_dir())
        out_dir.mkdir(parents=True, exist_ok=True)
        
        fmt = self.app_config.get_output_format()
        quality = self.app_config.get_output_quality()
        saver = ImageSaver(output_dir=out_dir, fmt=fmt, quality=quality)
        
        generated = []
        
        for i in range(num_images):
            if seed is not None:
                current_seed = seed + i
            else:
                current_seed = random.SystemRandom().randint(10**15, 10**16 - 1)
            
            section(f"IMAGE {i+1}/{num_images}", "🖼️")
            info(f"Seed: {current_seed} | {width}x{height} | Steps: {num_steps}")
            
            start_time = torch.cuda.Event(enable_timing=True)
            end_time = torch.cuda.Event(enable_timing=True)
            start_time.record()
            
            with torch.inference_mode():
                gen = (
                    torch.Generator(device=self._device_0).manual_seed(current_seed)
                    if current_seed is not None else None
                )
                
                # Pipeline сам вызывает encode_prompt → берёт скрытые состояния слоёв 9/18/27
                # Негатив работает только у base: там настоящий CFG и есть второй проход.
                # У distilled проход один — вычитать нечего, поэтому честно предупреждаем.
                neg_embeds = None
                if negative_prompt and guidance_scale > 1:
                    if self._is_base:
                        neg_embeds, _ = pipe.encode_prompt(
                            prompt=negative_prompt, device=torch.device(self._device_0),
                            max_sequence_length=4096,
                        )
                    else:
                        warning("Негатив проигнорирован: distilled-модель, CFG не применяется")
                info(f"Negative: {'ON' if neg_embeds is not None else 'off'}")
                
                result = pipe(
                    prompt=prompt,
                    negative_prompt_embeds=neg_embeds,
                    width=width,
                    height=height,
                    num_inference_steps=num_steps,
                    guidance_scale=guidance_scale,
                    generator=gen,
                    output_type="pil",
                )
            
            end_time.record()
            torch.cuda.synchronize()
            elapsed = start_time.elapsed_time(end_time) / 1000.0
            
            # VRAM
            for gi in range(torch.cuda.device_count()):
                vram_alloc = torch.cuda.memory_allocated(gi) / 1024**3
                vram_peak = torch.cuda.max_memory_allocated(gi) / 1024**3
                total_vram = torch.cuda.get_device_properties(gi).total_memory / 1024**3
                info(f"GPU{gi}: {vram_alloc:.1f}/{total_vram:.1f} GB (peak: {vram_peak:.1f})")
            
            image = result.images[0]
            
            output_path = saver.save_image(
                image=image,
                prompt=prompt,
                negative_prompt=negative_prompt or "",
                model_name=model_name,
                num_steps=num_steps,
                guidance_scale=guidance_scale,
                seed=current_seed,
                width=width,
                height=height,
                sampler_name="euler (flow-match)",
                is_sdxl=False
            )
            
            generated.append(str(output_path))
            success(f"{elapsed:.1f}s -> {output_path}")
            
            # Очистка между итерациями — НЕ empty_cache()
            # empty_cache() отдаёт блоки драйверу, следующий кадр делает новый cudaMalloc
            # gc.collect() нужен только если есть явные циклы ссылок
        
        return generated
    
    def unload(self):
        """Unload FLUX 2 from VRAM and RAM.

        Called only by model_cache.evict_all() — not per-generation.
        """
        if self._pipe is not None:
            self._pipe = None
        self._loaded = False
        self._parked = False
