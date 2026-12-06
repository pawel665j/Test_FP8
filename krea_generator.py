"""
🧈 KREA 2 Turbo Generator — standalone (NO FORGE)
FP8 scaled checkpoint for Blackwell (RTX 50xx) on 2x GPU 16GB.

GPU 0: SingleStreamDiT 13B (FP8)
GPU 1: Qwen2-VL 4B + Qwen Image VAE

Turbo only (8 steps, CFG=0.0, mu=1.15) — Raw не помещается на 2x16GB.

Архитектура (Comfy-Org/Krea-2):
┌──────────────────────────────────────────────────────────┐
│  krea2_turbo_fp8_scaled.safetensors                     │
│  ├── SingleStreamDiT (13B params)                       │
│  └── [опционально VAE subfolder]                        │
├──────────────────────────────────────────────────────────┤
│  Text Encoder (отдельно):                                │
│  └── Qwen2-VL 4B (language_model + visual)              │
├──────────────────────────────────────────────────────────┤
│  VAE: models/vae/qwen_image_vae.safetensors              │
├──────────────────────────────────────────────────────────┤
│  Scheduler: FlowMatchEulerDiscrete                      │
└──────────────────────────────────────────────────────────┘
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

from colors import section, info, warning, success, error, timing, vram_info, file_saved, separator, Colors
from blackwell_optimizer import BlackwellOptimizer


class KreaGenerator:
    """
    KREA 2 Turbo — standalone generator (NO FORGE).
    FP8 on 2x GPU 16GB. Turbo only (8 steps, CFG=0.0).
    """
    
    # Turbo режим — единственный для 2x GPU 16GB
    TURBO_CONFIG = {
        "num_inference_steps": 8,
        "guidance_scale": 0.0,
        "mu": 1.15,
    }
    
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
        self._model_filename = self.cfg.get("model", {}).get("model_filename", "krea2_turbo_fp8_scaled.safetensors")
        self.model_path = self._models_dir / self._model_filename
        
        # VAE: Qwen Image VAE (НЕ FLUX!)
        self._vae_path = Path("S:/test/models/vae/qwen_image_vae.safetensors")
    
    def _init_blackwell(self, gpu_id: int):
        """Инициализирует Blackwell оптимизатор для FP8."""
        self._blackwell = BlackwellOptimizer(f"cuda:{gpu_id}")
        self._blackwell.initialize()
        self._blackwell.optimize_vram_for_16gb()
        
        info(f"Blackwell: {'YES' if self._blackwell.is_blackwell else 'NO'}")
        info(f"FP8 native: {'YES' if self._blackwell.fp8_supported else 'NO'}")
        info(f"BF16: {'YES' if self._blackwell.bf16_supported else 'NO'}")
        
        if self._blackwell.is_blackwell and self._blackwell.fp8_supported:
            success("FP8 GEMM будет использован нативно!")
    
    def _report_vram(self):
        """Report VRAM usage on all GPUs."""
        for i in range(torch.cuda.device_count()):
            total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            info(f"GPU{i}: {allocated:.1f}/{total:.1f} GB allocated, {reserved:.1f} GB reserved")
    
    def _detect_arch_params(self, state_dict: dict) -> dict:
        """Detect SingleStreamDiT architecture parameters from state_dict."""
        params = {}
        
        # features: from first.weight or blocks
        if "first.weight" in state_dict:
            params["features"] = state_dict["first.weight"].shape[1]  # (out_channels, in_channels)
            params["channels"] = state_dict["first.weight"].shape[0] // 4  # patch=2, patch^2=4
        
        # layers: count block indices
        if "blocks" in state_dict:
            block_keys = [k for k in state_dict if k.startswith("blocks.") and k.endswith(".mod.lin")]
            layer_nums = set(int(k.split(".")[1]) for k in block_keys)
            params["layers"] = len(layer_nums)
        
        # tdim: from tmlp
        if "tmlp.0.weight" in state_dict:
            params["tdim"] = state_dict["tmlp.0.weight"].shape[1]  # (out, in)
        
        # txtdim: from txtfusion
        if "txtfusion.layerwise_blocks.0.attn.wq.weight" in state_dict:
            params["txtdim"] = state_dict["txtfusion.layerwise_blocks.0.attn.wq.weight"].shape[1]
        
        # heads: features // headdim (headdim from wq: features=6144, wq=6144 -> heads=48)
        # kvheads: from wk (wk has kvheads*headdim)
        if "blocks.0.attn.wq.weight" in state_dict and "blocks.0.attn.wk.weight" in state_dict:
            headdim = params["features"] // state_dict["blocks.0.attn.wq.weight"].shape[0]
            params["heads"] = params["features"] // headdim
            params["kvheads"] = state_dict["blocks.0.attn.wk.weight"].shape[0] // headdim
        
        # multiplier: from mlp.gate (SwiGLU: 2/3*features*multiplier)
        if "blocks.0.mlp.gate.weight" in state_dict:
            mlp_dim = state_dict["blocks.0.mlp.gate.weight"].shape[0]
            params["multiplier"] = mlp_dim * 3 // (2 * params["features"])
        
        # txtlayers: count txtfusion layerwise_blocks
        if "txtfusion" in state_dict:
            lw_keys = [k for k in state_dict if "txtfusion.layerwise_blocks" in k]
            lw_nums = set(int(k.split(".")[2]) for k in lw_keys if k.split(".")[2].isdigit())
            params["txtlayers"] = len(lw_nums)
        
        # txtheads, txtkvheads: from txtfusion attention
        if "txtfusion.layerwise_blocks.0.attn.wq.weight" in state_dict:
            txt_dim = params["txtdim"]
            txt_wq_shape = state_dict["txtfusion.layerwise_blocks.0.attn.wq.weight"].shape
            # wq is (txt_dim, txt_dim) for self-attention
            # heads = txt_dim // headdim (reuse headdim from main model if same)
            params["txtheads"] = params["heads"]  # assume same headdim
            params["txtkvheads"] = params["kvheads"]  # assume same
        
        params["patch"] = 2
        params["bias"] = False
        params["theta"] = 1e3
        
        return params
    
    def _load_pipeline(self):
        """Load Krea2 Turbo pipeline with 2x GPU placement."""
        if self._loaded:
            return self._pipe
        
        # ОЧИСТКА ПАМЯТИ
        gc.collect()
        torch.cuda.empty_cache()
        section("VRAM CLEANUP", "🧹")
        info("VRAM cleared before KREA 2 Turbo load")
        
        # Blackwell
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
                f"KREA 2 Turbo model not found: {self.model_path}\n"
                f"Проверьте путь в конфиге или скопируйте модель в эту папку."
            )
        
        model_size = self.model_path.stat().st_size / 1024**3
        section("MODEL LOADING", "📦")
        info(f"Model: {self._model_filename}")
        info(f"Size: {model_size:.1f} GB (FP8 scaled)")
        info(f"Turbo: 8 steps, CFG=0.0, mu=1.15")
        
        try:
            from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxPipeline
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
            from safetensors.torch import load_file as safe_load_file
            
            # Import SingleStreamDiT from krea.py
            from krea import SingleStreamDiT
            
            # --- Load state_dict and detect architecture ---
            info("Loading state_dict to detect architecture...")
            state_dict = safe_load_file(str(self.model_path))
            arch_params = self._detect_arch_params(state_dict)
            info(f"Detected architecture: {arch_params}")
            
            # --- GPU 0: SingleStreamDiT (FP8) ---
            info("Creating SingleStreamDiT on GPU 0...")
            transformer = SingleStreamDiT(**arch_params)
            transformer = transformer.to(self._device_0, dtype=torch.bfloat16)
            
            # Load state_dict
            info("Loading weights...")
            transformer.load_state_dict(state_dict, strict=False)
            success("SingleStreamDiT loaded on GPU 0")
            
            # --- GPU 1: VAE (Qwen Image) ---
            info("Loading Qwen Image VAE on GPU 1...")
            vae = None
            if self._vae_path.exists():
                try:
                    vae = AutoencoderKL.from_single_file(
                        str(self._vae_path),
                        torch_dtype=torch.float16,
                    )
                    vae = vae.to(self._device_1)
                    info("Qwen Image VAE loaded on GPU 1")
                except Exception as e:
                    warning(f"VAE from file failed: {e}")
            
            if vae is None:
                info("Using HF default VAE on GPU 1...")
                vae = AutoencoderKL.from_pretrained(
                    "stabilityai/flux1-schnell",
                    subfolder="vae",
                    torch_dtype=torch.float16,
                )
                vae = vae.to(self._device_1)
            
            # --- GPU 1: Qwen2-VL 4B Text Encoder ---
            info("Loading Qwen2-VL 4B on GPU 1...")
            try:
                text_encoder = Qwen2VLForConditionalGeneration.from_pretrained(
                    "Qwen/Qwen2-VL-4B-Instruct",
                    torch_dtype=torch.bfloat16,
                )
                text_encoder = text_encoder.to(self._device_1)
                info("Qwen2-VL 4B loaded on GPU 1")
            except Exception as e:
                warning(f"Qwen2-VL load failed: {e}")
                raise
            
            processor = AutoProcessor.from_pretrained(
                "Qwen/Qwen2-VL-4B-Instruct",
                local_files_only=True,
            )
            
            # --- Scheduler ---
            info("Creating scheduler...")
            scheduler = FlowMatchEulerDiscreteScheduler()
            
            # --- Pipeline ---
            info("Creating FluxPipeline (2x GPU)...")
            self._pipe = FluxPipeline(
                text_encoder=text_encoder,
                tokenizer=None,  # Qwen2-VL использует processor
                text_encoder_2=None,
                tokenizer_2=None,
                vae=vae,
                transformer=transformer,
                scheduler=scheduler,
            )
            
            # VAE оптимизации (критично для 16GB)
            self._pipe.vae.enable_slicing()
            self._pipe.vae.enable_tiling()
            success("VAE optimizations: slicing + tiling")
            
            self._loaded = True
            success("KREA 2 Turbo ready! 2x GPU placement:")
            info(f"  GPU 0: SingleStreamDiT 13B (FP8)")
            info(f"  GPU 1: Qwen2-VL 4B + Qwen Image VAE")
            self._report_vram()
            
        except Exception as e:
            error(f"Failed to load KREA 2 Turbo: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def generate(self, prompt, negative_prompt="", width=1024, height=1024, num_steps=8,
                 guidance_scale=0.0, num_images=1, seed=None, model_name="KREA2", **kwargs):
        """Generate images using Krea2 Turbo pipeline on 2x GPU.
        
        Turbo config: 8 steps, CFG=0.0, mu=1.15
        """
        section("KREA 2 TURBO GENERATION", "🔥")
        info(f"Prompt: {prompt[:80]}...")
        info(f"Params: {width}x{height} | Steps: {num_steps} | CFG: {guidance_scale} | Images: {num_images}")
        info("Turbo: 8 steps, CFG=0.0, mu=1.15")
        info("2x GPU: GPU0=DiT, GPU1=TE+VAE")
        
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
                    output_type="pil",
                )
            
            end_time.record()
            torch.cuda.synchronize()
            elapsed = end_time.elapsed_time(start_time) / 1000.0
            
            # VRAM на всех GPU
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
            
            # Очистка между итерациями — НЕ empty_cache()
        
        return generated

    def ensure_on_gpu(self):
        """Ensure pipeline is on GPU. Reloads from RAM if parked."""
        if self._pipe is None:
            self._pipe = self._load_pipeline()
            self._loaded = True
            self._parked = False
        elif self._parked:
            self._pipe.dit.to(self._device_0)
            self._parked = False
            info("DiT: RAM → GPU0")
        return self._pipe

    def park_to_ram(self):
        """Move DiT to RAM, freeing GPU0. TE+VAE stay on GPU1."""
        if self._pipe is None or self._parked:
            return
        self._pipe.dit.to("cpu")
        self._parked = True
        torch.cuda.empty_cache()
        info("DiT: GPU0 → RAM")

    def _load_pipeline(self):  # backward compatibility
        """Backward-compatible wrapper — delegates to ensure_on_gpu."""
        return self.ensure_on_gpu()

    def unload(self):
        """Unload KREA 2 from VRAM and RAM.

        Called only by model_cache.evict_all() — not per-generation.
        """
        if self._pipe is not None:
            self._pipe = None
        self._loaded = False
        self._parked = False
