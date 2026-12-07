"""
🧈 KREA 2 Generator — standalone (NO FORGE), нативный diffusers Krea2.
GPU 0: Krea2Transformer2DModel (FP8 storage / BF16 compute) + Qwen-Image VAE
GPU 1: Qwen3-VL-4B text encoder (BF16)
Turbo: 8 steps, CFG 0.0, mu=1.15.  Raw/Base: 28 steps, CFG 4.5.
"""
import gc
import random
import torch
from pathlib import Path

torch.set_float32_matmul_precision('high')

from colors import section, info, warning, success, error
from blackwell_optimizer import BlackwellOptimizer
from cpu_workers import configure


class KreaGenerator:
    # Компоненты (TE/VAE/tokenizer/scheduler) — из diffusers-репо Krea2.
    # Трансформер — из локального single-file.
    REPO_TURBO = "CalamitousFelicitousness/Krea-2-Turbo-Diffusers"
    REPO_RAW   = "CalamitousFelicitousness/Krea-2-Base-Diffusers"

    def __init__(self, app_config):
        self.app_config = app_config
        self.cfg = app_config.raw_config
        self._pipe = None
        self._loaded = False
        self._parked = False
        self._device_0 = "cuda:0"
        self._device_1 = "cuda:1"
        self._blackwell = None

        self._models_dir = Path(self.cfg.get("model", {}).get("models_dir", "S:/test/models/checkpoints"))
        self._converted_dir = self._models_dir / "_converted"
        configure(self.cfg.get("performance", {}), str(self._models_dir))
        self._model_filename = self.cfg.get("model", {}).get("model_filename", "krea2_turbo_fp8_scaled.safetensors")
        self.model_path = self._models_dir / self._model_filename

        # Определяем variant по метаданным чекпоинта, а не по имени
        components_dir = Path(self.cfg.get("model", {}).get("components_dir", "S:/test/models"))
        name = "Krea-2-Turbo-Diffusers" if self._is_turbo else "Krea-2-Base-Diffusers"
        self._is_turbo = True  # fallback
        try:
            from safetensors import safe_open
            with safe_open(str(self.model_path), framework="pt") as f:
                md = f.metadata() or {}
            flag = md.get("krea2_is_distilled") or md.get("is_distilled")
            if flag is not None:
                self._is_turbo = str(flag).lower() != "false"
        except Exception:
            pass
        # Определяем имя по метаданным или имени файла
        if not ("raw" in self._model_filename.lower() or "base" in self._model_filename.lower()):
            self._is_turbo = True
        _name = "Krea-2-Turbo-Diffusers" if self._is_turbo else "Krea-2-Base-Diffusers"
        # Приоритет: локальная папка > HF-кэш
        self._repo = f"CalamitousFelicitousness/{_name}"
        for _cand in (components_dir.parent / _name,  # S:\test\models\Krea-2-...
                      components_dir / _name,         # S:\test\models\Krea-2-...
                      self._models_dir.parent / _name):
            if (_cand / "model_index.json").exists() or (_cand / "transformer" / "config.json").exists():
                self._repo = str(_cand)
                info(f"is_distilled={self._is_turbo} (источник: локальная папка {self._repo})")
                break
        else:
            info(f"is_distilled={self._is_turbo} (источник: HF-кэш {self._repo})")

    def _init_blackwell(self, gpu_id: int):
        self._blackwell = BlackwellOptimizer(f"cuda:{gpu_id}")
        self._blackwell.initialize()
        self._blackwell.optimize_vram_for_16gb()
        info(f"Blackwell: {'YES' if self._blackwell.is_blackwell else 'NO'} | "
             f"FP8: {'YES' if self._blackwell.fp8_supported else 'NO'}")

    def _report_vram(self):
        for i in range(torch.cuda.device_count()):
            total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            alloc = torch.cuda.memory_allocated(i) / 1024**3
            info(f"GPU{i}: {alloc:.1f}/{total:.1f} GB allocated")

    def _build_pipeline(self):
        from diffusers import (Krea2Pipeline, Krea2Transformer2DModel,
                               AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler)
        from transformers import Qwen3VLModel, AutoTokenizer
        from diffusers.utils import logging as dlogging
        from safetensors.torch import load_file as safe_load_file, save_file
        dlogging.set_verbosity_error()

        gc.collect(); torch.cuda.empty_cache()
        self._init_blackwell(0)

        if not self.model_path.exists():
            raise FileNotFoundError(f"KREA 2 model not found: {self.model_path}")

        section("MODEL LOADING", "📦")
        info(f"Model: {self._model_filename}  ({self.model_path.stat().st_size/1024**3:.1f} GB)")
        info(f"Variant: {'turbo (8/0.0)' if self._is_turbo else 'raw (28/4.5)'}  repo={self._repo}")

        # --- GPU 0: transformer ---
        # Пробуем нативный from_single_file. Если падает (offline / fp8 scales) —
        # грузим из конвертированного BF16 чекпоинта.
        bf16_path = self._converted_dir / (self.model_path.name.replace('.safetensors', '_bf16_v2.safetensors'))
        self._converted_dir.mkdir(parents=True, exist_ok=True)

        transformer = None
        if bf16_path.exists():
            info(f"Loading BF16 checkpoint: {bf16_path.name}")
            bf16_sd = load_file(str(bf16_path))
            transformer = Krea2Transformer2DModel.from_config()
            transformer.load_state_dict(bf16_sd, strict=True, assign=True)
            del bf16_sd
            success("Transformer loaded from BF16 checkpoint")
        else:
            info("Loading transformer (from_single_file)...")
            try:
                transformer = Krea2Transformer2DModel.from_single_file(
                    str(self.model_path), torch_dtype=torch.bfloat16)
            except Exception as e:
                warning(f"from_single_file failed: {e}")
                info("Converting FP8 → BF16 (first time, ~5 min)...")
                bf16_sd = convert_krea2_fp8_to_bf16(str(self.model_path))
                save_file(bf16_sd, str(bf16_path))
                size_mb = sum(t.numel() * t.element_size() for t in bf16_sd.values()) / 1e6
                info(f"Saved BF16 → {bf16_path.name} ({size_mb:.0f} MB)")
                transformer = Krea2Transformer2DModel.from_config()
                transformer.load_state_dict(bf16_sd, strict=True, assign=True)
                del bf16_sd

        transformer.enable_layerwise_casting(
            storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16,
            skip_modules_pattern=("norm", "scale_shift", "text_fusion", "img_in", "txt_in",
                                  "time_embed", "time_mod_proj", "final_layer"))
        transformer = transformer.to(self._device_0)
        success("Transformer on GPU 0 (FP8 storage / BF16 compute)")

        # --- GPU 0: Qwen-Image VAE (декод латентов) ---
        info("Loading Qwen-Image VAE on GPU 0...")
        vae = AutoencoderKLQwenImage.from_pretrained(
            self._repo, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True)
        vae = vae.to(self._device_0)
        vae.enable_slicing(); vae.enable_tiling()
        success("VAE on GPU 0")

        # --- GPU 1: Qwen3-VL-4B (BF16 ~8 ГБ влезает) ---
        info("Loading Qwen3-VL-4B on GPU 1...")
        text_encoder = Qwen3VLModel.from_pretrained(
            self._repo, subfolder="text_encoder", torch_dtype=torch.bfloat16,
            local_files_only=True).to(self._device_1)
        tokenizer = AutoTokenizer.from_pretrained(
            self._repo, subfolder="tokenizer", local_files_only=True)
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            self._repo, subfolder="scheduler", local_files_only=True)
        success("Text encoder on GPU 1")

        pipe = Krea2Pipeline(
            scheduler=scheduler, vae=vae, text_encoder=text_encoder,
            tokenizer=tokenizer, transformer=transformer, is_distilled=self._is_turbo)

        # Главное устройство — cuda:0 (transformer+VAE), не cuda:1 (TE)
        class _K2_2GPU(Krea2Pipeline):
            @property
            def _execution_device(self):
                return torch.device("cuda:0")
        pipe.__class__ = _K2_2GPU

        self._loaded = True
        success("KREA 2 ready! GPU0=Transformer+VAE, GPU1=Qwen3-VL")
        self._report_vram()
        return pipe

    def generate(self, prompt, negative_prompt="", width=1024, height=1024, num_steps=8,
                 guidance_scale=0.0, num_images=1, seed=None, model_name="KREA2", **kwargs):
        section("KREA 2 GENERATION", "🔥")
        info(f"Prompt: {prompt[:80]}...")
        info(f"Params: {width}x{height} | Steps: {num_steps} | CFG: {guidance_scale} | Images: {num_images}")
        pipe = self.ensure_on_gpu()

        from saves import ImageSaver
        out_dir = Path(self.app_config.get_output_dir()); out_dir.mkdir(parents=True, exist_ok=True)
        saver = ImageSaver(output_dir=out_dir, fmt=self.app_config.get_output_format(),
                           quality=self.app_config.get_output_quality())
        generated = []

        for i in range(num_images):
            current_seed = seed + i if seed is not None else random.SystemRandom().randint(10**15, 10**16 - 1)
            section(f"IMAGE {i+1}/{num_images}", "🖼️")
            info(f"Seed: {current_seed} | {width}x{height} | Steps: {num_steps}")

            t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            with torch.inference_mode():
                gen = torch.Generator(device=self._device_0).manual_seed(current_seed)
                # Пред-кодирование на cuda:1 -> перенос на cuda:0 (иначе device-mismatch в цикле)
                pe, pm = pipe.encode_prompt(prompt, device=torch.device(self._device_1))
                pe, pm = pe.to(self._device_0), pm.to(self._device_0)
                npe = npm = None
                if guidance_scale > 0 and negative_prompt:      # Krea2: CFG при >0
                    npe, npm = pipe.encode_prompt(negative_prompt, device=torch.device(self._device_1))
                    npe, npm = npe.to(self._device_0), npm.to(self._device_0)
                result = pipe(
                    prompt=None, prompt_embeds=pe, prompt_embeds_mask=pm,
                    negative_prompt_embeds=npe, negative_prompt_embeds_mask=npm,
                    width=width, height=height, num_inference_steps=num_steps,
                    guidance_scale=guidance_scale, generator=gen, output_type="pil")
            t1.record(); torch.cuda.synchronize()
            elapsed = t0.elapsed_time(t1) / 1000.0              # знак исправлен

            for gi in range(torch.cuda.device_count()):
                info(f"GPU{gi}: {torch.cuda.memory_allocated(gi)/1024**3:.1f}/"
                     f"{torch.cuda.get_device_properties(gi).total_memory/1024**3:.1f} GB "
                     f"(peak: {torch.cuda.max_memory_allocated(gi)/1024**3:.1f})")

            image = result.images[0]
            output_path = saver.save_image(
                image=image, prompt=prompt, negative_prompt=negative_prompt or "",
                model_name=model_name, num_steps=num_steps, guidance_scale=guidance_scale,
                seed=current_seed, width=width, height=height,
                sampler_name="euler (flow-match)", is_sdxl=False)
            generated.append(str(output_path))
            success(f"{elapsed:.1f}s -> {output_path}")

            if self.cfg.get("output", {}).get("auto_view", True):
                try:
                    from image_viewer import notify as viewer_notify
                    viewer_notify({
                        "image": str(output_path), "prompt": prompt,
                        "negative_prompt": negative_prompt or "",
                        "model": self._model_filename,
                        "variant": "turbo" if self._is_turbo else "raw",
                        "num_steps": num_steps, "guidance_scale": guidance_scale,
                        "seed": current_seed, "width": width, "height": height,
                        "sampler": "euler (flow-match)",
                        "schedule": "mu=1.15" if self._is_turbo else "resolution shift",
                        "elapsed": elapsed,
                        "spool": str(Path(self.app_config.get_output_dir()).parent / "_viewer"),
                    })
                except Exception as e:
                    warning(f"viewer: {e}")
        return generated

    def ensure_on_gpu(self):
        if self._pipe is None:
            self._pipe = self._build_pipeline()
            self._parked = False
        elif self._parked:
            self._pipe.transformer.to(self._device_0)
            self._pipe.vae.to(self._device_0)
            self._parked = False
            info("Transformer+VAE: RAM -> GPU0")
        return self._pipe

    def park_to_ram(self):
        if self._pipe is None or self._parked:
            return
        self._pipe.transformer.to("cpu")
        self._pipe.vae.to("cpu")
        self._parked = True
        torch.cuda.empty_cache()
        info("Transformer+VAE: GPU0 -> RAM")

    def unload(self):
        self._pipe = None
        self._loaded = False
        self._parked = False
        gc.collect(); torch.cuda.empty_cache()
        section("UNLOAD COMPLETE", "✅")
        info("VRAM cleared")


def convert_krea2_fp8_to_bf16(checkpoint_path: str) -> dict:
    """Convert Krea2 FP8 scaled checkpoint to BF16.

    Krea2 uses per-channel FP8 scales (weight_scale) for each linear layer.
    Dequant: weight * weight_scale (row-wise).
    """
    from safetensors.torch import load_file as safe_load_file

    sd = safe_load_file(checkpoint_path)
    bf16_sd = {}

    for key, tensor in sd.items():
        if not isinstance(tensor, torch.Tensor):
            bf16_sd[key] = tensor
            continue

        base = key[:-len(".weight")] if key.endswith(".weight") else key
        ws = sd.get(base + "weight_scale")

        if ws is not None and tensor.dtype == torch.float8_e4m3fn:
            weight_fp16 = tensor.float()
            scale = ws.float()
            weight_bf16 = (weight_fp16 * scale.unsqueeze(1)).to(torch.bfloat16)
            bf16_sd[key] = weight_bf16
        else:
            bf16_sd[key] = tensor.to(torch.bfloat16)

    return bf16_sd
