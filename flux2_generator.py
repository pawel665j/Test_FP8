"""
🧈 FLUX 2 Generator — standalone (NO FORGE)
FP4 mixed / FP8 checkpoint for Blackwell (RTX 50xx) on 2x GPU 16GB.

GPU 0: Transformer (FP4 mixed → BF16)
GPU 1: Text Encoder (FP8) + VAE

Архитектура модели:
┌─────────────────────────────────────────────────┐
│  mistral_3_small_flux2_fp4_mixed.safetensors   │
│  ├── Transformer/UNet (FP4 mixed)              │
│  └── [опционально text encoder weights]        │
├─────────────────────────────────────────────────┤
│  Text Encoders (отдельно):                      │
│  ├── CLIP-L  (models/text_encoder/clip_l)       │
│  └── Mistral Small 3.x / Qwen3 4B/8B           │
├─────────────────────────────────────────────────┤
│  VAE: models/vae/FLUX.VAE.safetensors           │
├─────────────────────────────────────────────────┤
│  Tokenizers: HF-формат или из diffusers         │
└─────────────────────────────────────────────────┘
"""
import os
import gc
import random
import torch
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

torch.set_float32_matmul_precision('high')

from safetensors.torch import load_file as safe_load_file
from safetensors import safe_open

from colors import section, info, warning, success, error, timing, vram_info, file_saved, separator, Colors
from blackwell_optimizer import BlackwellOptimizer


class Flux2Generator:
    """
    FLUX 2 — standalone generator (NO FORGE).
    FP4 mixed / FP8 on 2x GPU 16GB.
    """
    
    def __init__(self, app_config):
        self.app_config = app_config
        self.cfg = app_config.raw_config
        self._pipe = None
        self._loaded = False
        self._device_0 = "cuda:0"
        self._device_1 = "cuda:1"
        self._blackwell = None
        
        # Пути к моделям — без Forge
        self._models_dir = Path(self.cfg.get("model", {}).get("models_dir", "S:/test/models/flux2"))
        self._model_filename = self.cfg.get("model", {}).get("model_filename", "mistral_3_small_flux2_fp4_mixed.safetensors")
        self.model_path = self._models_dir / self._model_filename
        
        # Текстовые энкодеры
        self._text_encoder_dir = Path("S:/test/models/text_encoder")
        
        # VAE
        self._vae_path = Path("S:/test/models/vae/FLUX.VAE.safetensors")
        
        # Config для transformer
        self._transformer_config_path = Path("S:/test/models/flux/transformer_config/config.json")
    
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
    
    def _load_pipeline(self):
        """Load FLUX.2 pipeline with 2x GPU placement."""
        if self._loaded:
            return self._pipe
        
        # ОЧИСТКА ПАМЯТИ
        gc.collect()
        torch.cuda.empty_cache()
        section("VRAM CLEANUP", "🧹")
        info("VRAM cleared before FLUX 2 load")
        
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
                f"FLUX 2 model not found: {self.model_path}\n"
                f"Проверьте путь в конфиге или скопируйте модель в эту папку."
            )
        
        model_size = self.model_path.stat().st_size / 1024**3
        section("MODEL LOADING", "📦")
        info(f"Model: {self._model_filename}")
        info(f"Size: {model_size:.1f} GB (FP4 mixed)")
        info(f"Path: {self.model_path}")
        
        # Проверяем VAE
        if not self._vae_path.exists():
            warning(f"VAE not found: {self._vae_path}")
        
        # ===== ЗАГРУЗКА =====
        try:
            from diffusers import FluxTransformer2DModel, AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxPipeline
            from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast
            
            # --- GPU 0: Transformer ---
            info("Loading transformer on GPU 0 (FP4 mixed → BF16)...")
            transformer = FluxTransformer2DModel.from_single_file(
                str(self.model_path),
                config=str(self._transformer_config_path) if self._transformer_config_path.exists() else None,
                torch_dtype=torch.bfloat16 if self._blackwell and self._blackwell.bf16_supported else torch.float16,
                local_files_only=True,
            )
            transformer = transformer.to(self._device_0)
            success("Transformer loaded on GPU 0")
            
            # --- GPU 1: VAE ---
            info("Loading VAE on GPU 1...")
            vae = None
            if self._vae_path.exists():
                try:
                    vae = AutoencoderKL.from_single_file(
                        str(self._vae_path),
                        torch_dtype=torch.float16,
                    )
                    vae = vae.to(self._device_1)
                    info("VAE loaded from single file on GPU 1")
                except Exception as e:
                    warning(f"VAE from file failed: {e}")
            
            if vae is None:
                info("Trying to extract VAE from checkpoint...")
                try:
                    vae = AutoencoderKL.from_single_file(
                        str(self.model_path),
                        subfolder="vae",
                        torch_dtype=torch.float16,
                    )
                    vae = vae.to(self._device_1)
                    info("VAE loaded from checkpoint subfolder on GPU 1")
                except Exception:
                    warning("VAE from checkpoint failed, using HF default")
            
            if vae is None:
                # Fallback: HF default VAE
                info("Loading HF default VAE on GPU 1...")
                vae = AutoencoderKL.from_pretrained(
                    "black-forest-labs/FLUX.1-schnell",
                    subfolder="vae",
                    torch_dtype=torch.float16,
                )
                vae = vae.to(self._device_1)
            
            # --- GPU 1: Text Encoders ---
            info("Loading text encoders on GPU 1...")
            
            # CLIP-L
            clip_l_path = self._text_encoder_dir / "clip_l.safetensors"
            if clip_l_path.exists():
                info(f"Loading CLIP-L from safetensors: {clip_l_path.name}")
                from transformers import CLIPTextConfig
                config = CLIPTextConfig.from_pretrained("openai/clip-vit-large-patch14")
                text_encoder = CLIPTextModel(config)
                state_dict = {}
                with safe_open(str(clip_l_path), framework="pt") as f:
                    for k in f.keys():
                        if k.startswith("text_model."):
                            new_k = k.replace("text_model.", "")
                            state_dict[new_k] = f.get_tensor(k)
                        elif k.startswith("embeddings."):
                            state_dict[k] = f.get_tensor(k)
                text_encoder.load_state_dict(state_dict, strict=False)
                text_encoder = text_encoder.to(self._device_1, dtype=torch.float16)
            else:
                info("Loading CLIP-L from HF default")
                text_encoder = CLIPTextModel.from_pretrained(
                    "openai/clip-vit-large-patch14",
                    torch_dtype=torch.float16,
                ).to(self._device_1)
            
            tokenizer = CLIPTokenizer.from_pretrained(
                "openai/clip-vit-large-patch14",
                local_files_only=True,
            )
            
            # T5-XXL / Mistral Small 3.x / Qwen3
            # Пробуем FP8 T5, затем HF default
            t5xxl_path = self._text_encoder_dir / "t5xxl_fp8_e4m3fn.safetensors"
            if not t5xxl_path.exists():
                t5xxl_path = self._text_encoder_dir / "t5xxl_fp8_e4m3fn_scaled.safetensors"
            if not t5xxl_path.exists():
                t5xxl_path = self._text_encoder_dir / "t5xxl_fp16.safetensors"
            
            if t5xxl_path.exists():
                info(f"Loading T5-XXL from safetensors: {t5xxl_path.name}")
                from transformers import T5Config
                config = T5Config.from_pretrained("google/t5-v1_1-xxl")
                text_encoder_2 = T5EncoderModel(config)
                state_dict = safe_load_file(str(t5xxl_path))
                text_encoder_2.load_state_dict(state_dict, strict=False)
                text_encoder_2 = text_encoder_2.to(self._device_1, dtype=torch.float16)
            else:
                info("Loading T5-XXL from HF default")
                text_encoder_2 = T5EncoderModel.from_pretrained(
                    "google/t5-v1_1-xxl",
                    torch_dtype=torch.float16,
                ).to(self._device_1)
            
            tokenizer_2 = T5TokenizerFast.from_pretrained(
                "google/t5-v1_1-xxl",
                local_files_only=True,
            )
            
            # --- Scheduler ---
            info("Creating scheduler...")
            scheduler = FlowMatchEulerDiscreteScheduler()
            
            # --- Pipeline ---
            info("Creating FluxPipeline (2x GPU)...")
            self._pipe = FluxPipeline(
                text_encoder=text_encoder,
                text_encoder_2=text_encoder_2,
                tokenizer=tokenizer,
                tokenizer_2=tokenizer_2,
                vae=vae,
                transformer=transformer,
                scheduler=scheduler,
            )
            
            # VAE оптимизации (критично для 16GB)
            self._pipe.vae.enable_slicing()
            self._pipe.vae.enable_tiling()
            success("VAE optimizations: slicing + tiling")
            
            # НЕ включаем model_cpu_offload — мы вручную разместили компоненты на GPU
            # Pipeline будет перемещать тензоры между GPU при необходимости
            
            self._loaded = True
            success("FLUX 2 ready! 2x GPU placement:")
            info(f"  GPU 0: Transformer")
            info(f"  GPU 1: Text Encoders + VAE")
            self._report_vram()
            
        except Exception as e:
            error(f"Failed to load FLUX 2: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def generate(self, prompt, negative_prompt="", width=832, height=1216, num_steps=20,
                 guidance_scale=3.5, num_images=1, seed=None, model_name="FLUX2", **kwargs):
        """Generate images using FLUX.2 pipeline on 2x GPU."""
        section("FLUX 2 GENERATION", "⚡")
        info(f"Prompt: {prompt[:80]}...")
        info(f"Params: {width}x{height} | Steps: {num_steps} | CFG: {guidance_scale} | Images: {num_images}")
        info("2x GPU: GPU0=Transformer, GPU1=TE+VAE")
        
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
                result = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt or None,
                    width=width,
                    height=height,
                    num_inference_steps=num_steps,
                    guidance_scale=guidance_scale,
                    generator=torch.Generator(device=self._device_0).manual_seed(current_seed) if current_seed else None,
                    max_sequence_length=512,
                    output_type="pil",
                )
            
            end_time.record()
            torch.cuda.synchronize()
            elapsed = end_time.elapsed_time(start_time) / 1000.0
            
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
                sampler_name="FlowMatchEulerDiscrete",
                is_sdxl=False
            )
            
            generated.append(str(output_path))
            success(f"{elapsed:.1f}s -> {output_path}")
            
            # Очистка между итерациями
            if num_images > 1 and i < num_images - 1:
                gc.collect()
                torch.cuda.empty_cache()
        
        return generated
    
    def unload(self):
        """Unload FLUX 2 from VRAM and RAM."""
        if self._pipe is not None:
            self._pipe = None
        self._loaded = False
        
        gc.collect()
        torch.cuda.empty_cache()
        section("UNLOAD COMPLETE", "✅")
        info("VRAM cleared")
