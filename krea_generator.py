"""
🧈 KREA 2 Turbo Generator — standalone (NO FORGE)
Native diffusers Krea2Pipeline + Krea2Transformer2DModel on 2x GPU 16GB.

GPU 0: Krea2Transformer2DModel 13B (FP8 storage / BF16 compute) + Qwen-Image VAE
GPU 1: Qwen3-VL 4B Text Encoder

Turbo: 8 steps, CFG=0.0, mu=1.15
Raw/Base: 28 steps, CFG=4.5, mu from resolution

Архитектура (diffusers native):
┌──────────────────────────────────────────────────────────┐
│  krea2_turbo_fp8_scaled.safetensors                     │
│  ├── Krea2Transformer2DModel (13B params)               │
│  └── from_single_file (нативный, без Forge)             │
├──────────────────────────────────────────────────────────┤
│  GPU 0: Transformer (FP8/BF16) + VAE                   │
│  GPU 1: Qwen3-VL 4B TE                                 │
└──────────────────────────────────────────────────────────┘
"""
import gc
import random
import torch
from pathlib import Path

torch.set_float32_matmul_precision('high')

from colors import section, info, warning, success, error, timing, vram_info, file_saved, separator, Colors
from blackwell_optimizer import BlackwellOptimizer


class KreaGenerator:
    """
    KREA 2 Turbo — standalone generator (NO FORGE).
    Native diffusers Krea2Pipeline on 2x GPU 16GB.
    FP8 scaled checkpoint -> layerwise casting.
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

        self._models_dir = Path(self.cfg.get("model", {}).get("models_dir", "S:/test/models/checkpoints"))
        self._model_filename = self.cfg.get("model", {}).get("model_filename", "krea2_turbo_fp8_scaled.safetensors")
        self.model_path = self._models_dir / self._model_filename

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

    def _build_pipeline(self):
        """Build Krea2 Turbo pipeline with 2x GPU placement.

        Uses native diffusers Krea2Pipeline + Krea2Transformer2DModel.
        Transformer from local single-file checkpoint.
        Components (TE/VAE/tokenizer/scheduler) from HF repo.
        """
        gc.collect()
        torch.cuda.empty_cache()
        section("VRAM CLEANUP", "🧹")
        info("VRAM cleared before KREA 2 Turbo load")

        self._init_blackwell(0)

        free_mem = (torch.cuda.get_device_properties(0).total_memory -
                    torch.cuda.memory_reserved(0)) / 1024**3
        section("GPU INFO", "🎮")
        info(f"GPU 0 free before load: {free_mem:.2f} GB")
        if torch.cuda.device_count() > 1:
            free_mem1 = (torch.cuda.get_device_properties(1).total_memory -
                        torch.cuda.memory_reserved(1)) / 1024**3
            info(f"GPU 1 free before load: {free_mem1:.2f} GB")

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"KREA 2 Turbo model not found: {self.model_path}\n"
                f"Проверьте путь в конфиге или скопируйте модель в эту папку."
            )

        model_size = self.model_path.stat().st_size / 1024**3
        section("MODEL LOADING", "📦")
        info(f"Model: {self._model_filename}")
        info(f"Size: {model_size:.1f} GB (FP8 scaled)")

        try:
            from diffusers import (
                Krea2Pipeline,
                Krea2Transformer2DModel,
                AutoencoderKLQwenImage,
                FlowMatchEulerDiscreteScheduler,
            )
            from diffusers.utils import logging as dlogging
            from transformers import Qwen3VLModel, AutoTokenizer
            from safetensors.torch import load_file as safe_load_file

            dlogging.set_verbosity_error()

            REPO = "CalamitousFelicitousness/Krea-2-Turbo-Diffusers"
            is_turbo = "turbo" in self._model_filename.lower()

            # --- GPU 0: Transformer (нативный from_single_file) ---
            info("Loading Krea2Transformer2DModel from single-file...")
            transformer = Krea2Transformer2DModel.from_single_file(
                str(self.model_path), torch_dtype=torch.bfloat16
            )

            # Layerwise casting: fp8-хранение + bf16-вычисление
            transformer.enable_layerwise_casting(
                storage_dtype=torch.float8_e4m3fn,
                compute_dtype=torch.bfloat16,
                skip_modules_pattern=("norm", "mod", "txtfusion", "first", "last"),
            )
            transformer = transformer.to(self._device_0)
            success("Transformer loaded on GPU 0 (FP8 storage / BF16 compute)")

            # --- GPU 0: VAE (Qwen-Image) ---
            info("Loading Qwen-Image VAE on GPU 0...")
            vae = AutoencoderKLQwenImage.from_pretrained(
                REPO, subfolder="vae",
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
            vae = vae.to(self._device_0)
            vae.enable_slicing()
            vae.enable_tiling()
            success("VAE loaded on GPU 0")

            # --- GPU 1: Text Encoder (Qwen3-VL 4B) ---
            info("Loading Qwen3-VL 4B text encoder on GPU 1...")
            text_encoder = Qwen3VLModel.from_pretrained(
                REPO, subfolder="text_encoder",
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
            text_encoder = text_encoder.to(self._device_1)
            tokenizer = AutoTokenizer.from_pretrained(
                REPO, subfolder="tokenizer",
                local_files_only=True,
            )
            success("Text encoder loaded on GPU 1 (Qwen3-VL 4B)")

            # --- Scheduler ---
            info("Loading scheduler...")
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                REPO, subfolder="scheduler",
                local_files_only=True,
            )

            # --- Pipeline ---
            info("Creating Krea2Pipeline (2x GPU)...")
            pipe = Krea2Pipeline(
                scheduler=scheduler,
                vae=vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                transformer=transformer,
                is_distilled=is_turbo,
            )

            # ЖЁСТКИЙ ФИКС: _execution_device = cuda:0
            class _K2_2GPU(Krea2Pipeline):
                @property
                def _execution_device(self):
                    return torch.device("cuda:0")
            pipe.__class__ = _K2_2GPU

            self._loaded = True
            success("KREA 2 Turbo ready! 2x GPU placement:")
            info(f"  GPU 0: Transformer (FP8/BF16) + VAE (Qwen-Image)")
            info(f"  GPU 1: Text Encoder (Qwen3-VL 4B)")
            self._report_vram()
            return pipe

        except Exception as e:
            error(f"Failed to load KREA 2 Turbo: {e}")
            import traceback
            traceback.print_exc()
            raise

    def generate(self, prompt, negative_prompt="", width=1024, height=1024, num_steps=8,
                 guidance_scale=0.0, num_images=1, seed=None, model_name="KREA2", **kwargs):
        """Generate images using Krea2 Turbo pipeline on 2x GPU.

        Turbo config: 8 steps, CFG=0.0, mu=1.15
        Krea2 CFG: velocity = cond + guidance_scale*(cond-uncond), >0 включается
        """
        section("KREA 2 TURBO GENERATION", "🔥")
        info(f"Prompt: {prompt[:80]}...")
        info(f"Params: {width}x{height} | Steps: {num_steps} | CFG: {guidance_scale} | Images: {num_images}")
        info("2x GPU: GPU0=Transformer+VAE, GPU1=TE")

        pipe = self.ensure_on_gpu()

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
                # Пред-кодирование на GPU1, перенос на GPU0
                pe, pm = pipe.encode_prompt(
                    prompt, device=torch.device(self._device_1)
                )
                pe, pm = pe.to(self._device_0), pm.to(self._device_0)

                npe = npm = None
                # Krea2: CFG включается при guidance_scale > 0
                if guidance_scale > 0 and negative_prompt:
                    npe, npm = pipe.encode_prompt(
                        negative_prompt, device=torch.device(self._device_1)
                    )
                    npe, npm = npe.to(self._device_0), npm.to(self._device_0)

                gen = (
                    torch.Generator(device=self._device_0).manual_seed(current_seed)
                    if current_seed is not None else None
                )

                result = pipe(
                    prompt=None,
                    prompt_embeds=pe,
                    prompt_embeds_mask=pm,
                    negative_prompt_embeds=npe,
                    negative_prompt_embeds_mask=npm,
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
                sampler_name="euler (flow-match)",
                is_sdxl=False,
            )

            generated.append(str(output_path))
            success(f"{elapsed:.1f}s -> {output_path}")

        return generated

    def ensure_on_gpu(self):
        """Ensure transformer is on GPU0. Reloads from RAM if parked."""
        if self._pipe is None:
            self._pipe = self._build_pipeline()
            self._loaded = True
            self._parked = False
        elif getattr(self, "_parked", False):
            self._pipe.transformer.to(self._device_0)
            self._parked = False
            info("Transformer: RAM -> GPU0")
        return self._pipe

    def park_to_ram(self):
        """Move transformer to RAM, freeing GPU0."""
        if self._pipe is None or getattr(self, "_parked", False):
            return
        self._pipe.transformer.to("cpu")
        self._parked = True
        torch.cuda.empty_cache()
        info("Transformer: GPU0 -> RAM")

    def unload(self):
        """Unload KREA 2 from VRAM and RAM."""
        if self._pipe is not None:
            self._pipe = None
        self._loaded = False
        self._parked = False
