"""
🧈 KREA 2 Generator — standalone (NO FORGE), нативный diffusers Krea2.
GPU 0: Krea2Transformer2DModel (FP8 storage / BF16 compute) + Qwen-Image VAE
GPU 1: Qwen3-VL-4B text encoder (BF16)
Turbo: 8 steps, CFG 0.0, mu=1.15.  Raw/Base: 28 steps, CFG 4.5.
"""
import gc
import random
import time
import torch
from pathlib import Path

torch.set_float32_matmul_precision('high')

from colors import section, info, warning, success
from blackwell_optimizer import BlackwellOptimizer
from cpu_workers import configure
from krea2_fp8_native import load_krea2_native, restore_devices, w8a8_report


class KreaGenerator:
    # Потолок декодера Qwen-Image на 16 ГБ: ~3.95 GiB/Мп, свободно ~14.5 → 3.63 Мп.
    # Измерено: 3.54 Мп прошло (пик 14.2), 4.19 Мп упало. Временно, до flux2_fp8_native.
    MAX_MP = 3.63

    # Компоненты (TE/VAE/tokenizer/scheduler) — из diffusers-репо Krea2.
    # Трансформер — из локального single-file.

    def __init__(self, app_config):
        self.app_config = app_config
        self.cfg = app_config.raw_config
        self._pipe = None
        self._loaded = False
        self._parked = False
        self._device_0 = "cuda:0"
        self._device_1 = "cuda:1"
        self._blackwell = None

        self._te_parked = False
        self._lat_sink = None
        self._lat_meta = {}

        self._models_dir = Path(self.cfg.get("model", {}).get("models_dir", "S:/test/models/checkpoints"))
        configure(self.cfg.get("performance", {}), str(self._models_dir))
        self._model_filename = self.cfg.get("model", {}).get("model_filename", "krea2_turbo_fp8_scaled.safetensors")
        self.model_path = self._models_dir / self._model_filename

        # Определяем variant: config → metadata → default
        components_dir = Path(self.cfg.get("model", {}).get("components_dir", "S:/test/models"))
        v = self.cfg.get("model", {}).get("variant", "")
        flag = None
        try:
            from safetensors import safe_open
            with safe_open(str(self.model_path), framework="pt") as f:
                md = f.metadata() or {}
            flag = md.get("krea2_is_distilled") or md.get("is_distilled")
        except Exception:
            pass
        if v == "turbo":
            self._is_turbo, src = True, "config"
        elif flag is not None:
            self._is_turbo, src = str(flag).lower() != "false", "metadata"
        else:
            self._is_turbo, src = True, "default(turbo)"
        info(f"is_distilled={self._is_turbo} (источник: {src})")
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
        dlogging.set_verbosity_error()

        gc.collect(); torch.cuda.empty_cache()
        self._init_blackwell(0)

        if not self.model_path.exists():
            raise FileNotFoundError(f"KREA 2 model not found: {self.model_path}")

        section("MODEL LOADING", "📦")
        info(f"Model: {self._model_filename}  ({self.model_path.stat().st_size/1024**3:.1f} GB)")
        info(f"Variant: {'turbo (8/0.0)' if self._is_turbo else 'raw (28/4.5)'}  repo={self._repo}")

        # --- GPU 0/1: transformer (нативный FP8 W8A8) ---
        k_cfg = Krea2Transformer2DModel.load_config(
            self._repo, subfolder="transformer")
        mc = self.cfg.get("model", {})
        transformer, rep = load_krea2_native(
            self.model_path, k_cfg, dev0=self._device_0, dev1=self._device_1,
            w8a8=bool(mc.get("w8a8", False)),
            blocks_on_gpu1=int(mc.get("blocks_on_gpu1", 0)))
        success(f"Transformer: {rep['storage_gib']} GiB | W8A8={rep['w8a8']} | "
                f"sensitive→bf16={rep['sensitive']} | per-channel→bf16={rep['deq']} | "
                f"bit-exact={rep['bitexact']}")

        # --- GPU 1: Qwen-Image VAE (декод латентов) ---
        info("Loading Qwen-Image VAE on GPU 1...")
        vae = AutoencoderKLQwenImage.from_pretrained(
            self._repo, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True)
        vae = vae.to(self._device_1)
        vae.enable_slicing()
        if mc.get("vae_tiling", False):
            vae.enable_tiling()
        info(f"VAE tiling: use_tiling={getattr(vae, 'use_tiling', None)}, "
             f"tile_latent_min={getattr(vae, 'tile_latent_min_size', None)}")
        _dec = vae.decode
        vae.decode = lambda z, *a, **kw: self._decode_safe(vae, _dec, z, *a, **kw)
        success("VAE on GPU 1 (декод с фолбэком)")

        # --- GPU 1: Qwen3-VL-4B (BF16 ~8 ГБ влезает) ---
        info("Loading Qwen3-VL-4B on GPU 1...")
        text_encoder = Qwen3VLModel.from_pretrained(
            self._repo, subfolder="text_encoder", torch_dtype=torch.bfloat16,
            local_files_only=True).to(self._device_1)
        tokenizer = AutoTokenizer.from_pretrained(
            self._repo, subfolder="tokenizer", local_files_only=True,
            fix_mistral_regex=True)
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

            # TE на cuda:1: любой внутренний энкод гоняем туда, результат обратно на cuda:0
            def get_text_hidden_states(self, prompt, max_sequence_length, device):
                pe, pm = super().get_text_hidden_states(
                    prompt, max_sequence_length, torch.device("cuda:1"))
                return pe.to("cuda:0"), pm.to("cuda:0")
        pipe.__class__ = _K2_2GPU

        self._loaded = True
        success("KREA 2 ready! GPU0=Transformer+VAE, GPU1=Qwen3-VL")
        self._report_vram()
        return pipe

    def _te_to_cpu(self):
        """Декоду TE не нужен — отдаём ему всю GPU1."""
        if self._te_parked or self._pipe is None:
            return
        self._pipe.text_encoder.to("cpu")
        self._te_parked = True
        gc.collect(); torch.cuda.empty_cache()
        info("TE: GPU1 → RAM, декод получает всю карту")

    def _te_to_gpu(self):
        if not self._te_parked or self._pipe is None:
            return
        self._pipe.text_encoder.to(self._device_1)
        self._te_parked = False
        info("TE: RAM → GPU1")

    def _decode_safe(self, vae, orig, z, *a, **kw):
        """GPU1 → GPU1 без TE → CPU. Латенты в RAM, на диск — только при провале."""
        keep = z.detach().to("cpu")     # 1.7 МБ, живёт до конца декода

        mp = self._lat_meta.get("width", 0) * self._lat_meta.get("height", 0) / 1e6
        attempts = [(self._device_1, True), ("cpu", True)] if mp > 2.0 else \
                   [(self._device_1, False), (self._device_1, True), ("cpu", True)]
        last = None
        for dev, park in attempts:
            try:
                if park:
                    self._te_to_cpu()
                if hasattr(vae, "clear_cache"):
                    vae.clear_cache()
                if str(vae.device) != dev:
                    vae.to(dev)
                if dev == "cpu":
                    warning("декод на CPU — медленно, но картинка будет")
                else:
                    info(f"декод на {dev}: свободно "
                         f"{torch.cuda.mem_get_info(dev)[0] / 1024**3:.1f} GiB")
                out = orig(z.to(dev), *a, **kw)
                if isinstance(out, tuple):
                    return (out[0].to(self._device_0),) + out[1:]
                out.sample = out.sample.to(self._device_0)
                return out
            except Exception as e:
                if "out of memory" not in str(e).lower():
                    raise
                last = e
                warning(f"декод на {dev} (TE в RAM={park}): OOM → следующий вариант")
                if hasattr(vae, "clear_cache"):
                    vae.clear_cache()
                torch.cuda.empty_cache()
        if self._lat_sink is not None:
            try:
                torch.save({"latents": keep, **self._lat_meta}, self._lat_sink)
                warning(f"декод провален; латенты сохранены: {self._lat_sink}")
            except Exception as e:
                warning(f"латенты не сохранены: {e}")
            self._lat_sink = None
        raise RuntimeError("декод не удался ни на одном устройстве") from last

    def generate(self, prompt, negative_prompt="", width=1024, height=1024, num_steps=8,
                 guidance_scale=0.0, num_images=1, seed=None, model_name="KREA2", **kwargs):
        # Пайплайн округляет стороны ВВЕРХ до vae_scale_factor(8) × patch_size(2) = 16.
        # Бюджет считаем по тому, что реально будет выделено, а не по запросу.
        w = (width + 15) // 16 * 16
        h = (height + 15) // 16 * 16
        mp = w * h / 1e6
        if mp > self.MAX_MP:
            warning(f"{width}x{height} → {w}x{h} = {mp:.2f} Мп > {self.MAX_MP} Мп — "
                    f"декод не влезет в 16 ГБ. Понизь размер (r).")
            return []
        if (w, h) != (width, height):
            info(f"Округлено до кратного 16: {width}x{height} → {w}x{h}")
        width, height = w, h

        section("KREA 2 GENERATION", "🔥")
        info(f"Prompt: {prompt[:80]}...")
        info(f"Params: {width}x{height} | Steps: {num_steps} | CFG: {guidance_scale} | Images: {num_images}")
        pipe = self.ensure_on_gpu()

        from saves import ImageSaver
        out_dir = Path(self.app_config.get_output_dir()); out_dir.mkdir(parents=True, exist_ok=True)
        saver = ImageSaver(output_dir=out_dir, fmt=self.app_config.get_output_format(),
                           quality=self.app_config.get_output_quality())
        self.last_seeds = []
        generated = []

        for i in range(num_images):
            current_seed = seed + i if seed is not None else random.SystemRandom().randint(10**15, 10**16 - 1)
            self.last_seeds.append(current_seed)
            section(f"IMAGE {i+1}/{num_images}", "🖼️")
            info(f"Seed: {current_seed} | {width}x{height} | Steps: {num_steps}")

            t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            with torch.inference_mode():
                self._te_to_gpu()
                gen = torch.Generator(device=self._device_0).manual_seed(current_seed)
                pe, pm = pipe.encode_prompt(prompt, device=torch.device(self._device_1))
                pe, pm = pe.to(self._device_0, torch.bfloat16), pm.to(self._device_0)
                npe = npm = None
                if guidance_scale > 0 and negative_prompt:
                    npe, npm = pipe.encode_prompt(negative_prompt, device=torch.device(self._device_1))
                    npe, npm = npe.to(self._device_0, torch.bfloat16), npm.to(self._device_0)
                self._lat_sink = out_dir / f"{time.strftime('%H%M%S')}_{current_seed}_lat.pt"
                self._lat_meta = dict(seed=current_seed, width=width, height=height,
                                      prompt=prompt, negative_prompt=negative_prompt or "",
                                      num_steps=num_steps, guidance_scale=guidance_scale,
                                      model=self._model_filename)
                result = pipe(
                    prompt=None, prompt_embeds=pe, prompt_embeds_mask=pm,
                    negative_prompt_embeds=npe, negative_prompt_embeds_mask=npm,
                    width=width, height=height, num_inference_steps=num_steps,
                    guidance_scale=guidance_scale, generator=gen, output_type="pil")
            t1.record(); torch.cuda.synchronize()
            elapsed = t0.elapsed_time(t1) / 1000.0

            for gi in range(torch.cuda.device_count()):
                info(f"GPU{gi}: {torch.cuda.memory_allocated(gi)/1024**3:.1f}/"
                     f"{torch.cuda.get_device_properties(gi).total_memory/1024**3:.1f} GB "
                     f"(peak: {torch.cuda.max_memory_allocated(gi)/1024**3:.1f})")

            output_path = saver.save_image(
                image=result.images[0], prompt=prompt, negative_prompt=negative_prompt or "",
                model_name=model_name, num_steps=num_steps, guidance_scale=guidance_scale,
                seed=current_seed, width=width, height=height,
                sampler_name="euler (flow-match)", is_sdxl=False)
            generated.append(str(output_path))
            success(f"{elapsed:.1f}s -> {output_path}")

        print("[w8a8]", w8a8_report(pipe.transformer))
        return generated

    def ensure_on_gpu(self):
        if self._pipe is None:
            self._pipe = self._build_pipeline()
            self._parked = False
        elif self._parked:
            restore_devices(self._pipe.transformer)
            self._pipe.vae.to(self._device_1)
            self._parked = False
            info("Transformer+VAE: RAM -> GPU")
        return self._pipe

    def park_to_ram(self):
        if self._pipe is None or self._parked:
            return
        self._pipe.transformer.to("cpu")
        self._pipe.vae.to("cpu")
        self._parked = True
        torch.cuda.empty_cache()
        info("Transformer+VAE: GPU -> RAM")

    def unload(self):
        self._pipe = None
        self._loaded = False
        self._parked = False
        self._te_parked = False
        gc.collect(); torch.cuda.empty_cache()
        section("UNLOAD COMPLETE", "✅")
        info("VRAM cleared")



