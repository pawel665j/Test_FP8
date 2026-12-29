"""
🧈 KREA 2 Generator — standalone (NO FORGE), нативный diffusers Krea2.
GPU 0: Krea2Transformer2DModel (FP8 storage / BF16 compute) + Qwen-Image VAE
GPU 1: Qwen3-VL-4B text encoder (BF16)
Turbo: 8 steps, CFG 0.0, mu=1.15.  Raw/Base: 28 steps, CFG 4.5.
"""
import gc
import random
import re
import torch
from pathlib import Path

torch.set_float32_matmul_precision('high')

from colors import section, info, warning, success, error
from blackwell_optimizer import BlackwellOptimizer
from config_defaults import get_krea_w8a8, get_max_seq
from paths import MODELS_DIR, resolve_path
from cpu_workers import configure
from krea2_fp8_native import load_krea2_native, restore_devices


class KreaGenerator:
    # Компоненты (TE/VAE/tokenizer/scheduler) — из diffusers-репо Krea2.
    # Трансформер — из локального single-file.
    def __init__(self, app_config):
        self.app_config = app_config
        self.cfg = app_config.raw_config
        self._max_seq = get_max_seq(self.cfg, "krea2")
        self._pipe = None
        self._loaded = False
        self._parked = False
        self._device_0 = "cuda:0"
        self._device_1 = "cuda:1"
        self._gpu_totals = (
            [(i, torch.cuda.get_device_properties(i).total_memory / 1024**3)
             for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available() else []
        )
        self._blackwell = None

        self._models_dir = resolve_path(self.cfg.get("model", {}).get("models_dir") or MODELS_DIR)
        configure(self.cfg.get("performance", {}), str(self._models_dir))
        self._model_filename = self.cfg.get("model", {}).get("model_filename", "krea2_turbo_fp8_scaled.safetensors")
        self.model_path = self._models_dir / self._model_filename

        # Определяем variant: config → metadata → default
        from model_variant import infer_variant, is_distilled_flag, resolve_repo

        components_dir = resolve_path(self.cfg.get("model", {}).get("components_dir") or MODELS_DIR)
        v, src = infer_variant("krea2", self.model_path, self.cfg)
        if v == "turbo":
            self._is_turbo = True
        else:
            flag = is_distilled_flag(self.model_path)
            if flag is not None:
                self._is_turbo, src = flag, "metadata"
            else:
                self._is_turbo, src = True, "default(turbo)"
        info(f"is_distilled={self._is_turbo} (источник: {src})")
        self._repo, _local = resolve_repo("krea2", self._is_turbo, self._models_dir, components_dir)
        if _local is not None:
            info(f"is_distilled={self._is_turbo} (источник: локальная папка {self._repo})")
        else:
            info(f"is_distilled={self._is_turbo} (источник: HF-кэш {self._repo})")

    def _init_blackwell(self, gpu_id: int):
        self._blackwell = BlackwellOptimizer(f"cuda:{gpu_id}")
        self._blackwell.initialize()
        self._blackwell.optimize_vram_for_16gb()
        info(f"Blackwell: {'YES' if self._blackwell.is_blackwell else 'NO'} | "
             f"FP8: {'YES' if self._blackwell.fp8_supported else 'NO'}")

    def _report_vram(self):
        for i, total in self._gpu_totals:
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
        w8a8_enabled = get_krea_w8a8(self.cfg)
        if not w8a8_enabled:
            warning("W8A8 отключён в конфиге (model.w8a8=false) — plain-путь медленный на 16 ГБ")
        transformer, rep = load_krea2_native(
            self.model_path, k_cfg, dev0=self._device_0, dev1=self._device_1,
            w8a8=w8a8_enabled,
            blocks_on_gpu1=int(mc.get("blocks_on_gpu1", 0)))
        success(f"Transformer: {rep['storage_gib']} GiB fp8 | W8A8={rep['w8a8']} | "
                f"reshape={rep['reshaped']} | bit-exact={rep['bitexact']}")

        # --- GPU 1: Qwen-Image VAE (декод латентов) ---
        info("Loading Qwen-Image VAE on GPU 1...")
        vae = AutoencoderKLQwenImage.from_pretrained(
            self._repo, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True)
        vae = vae.to(self._device_1)
        vae.enable_slicing(); vae.enable_tiling()
        # decode: зовём на GPU1, результат обратно на GPU0
        _dec = vae.decode
        def _decode(z, *a, **kw):
            out = _dec(z.to(self._device_1), *a, **kw)
            if hasattr(out, "sample"): out.sample = out.sample.to(self._device_0)
            return out
        vae.decode = _decode
        success("VAE on GPU 1")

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

    def generate(self, prompt, negative_prompt="", width=1024, height=1024, num_steps=8,
                 guidance_scale=0.0, num_images=1, seed=None, model_name="KREA2", **kwargs):
        section("KREA 2 GENERATION", "🔥")
        info(f"Prompt: {prompt[:80]}...")
        info(f"Params: {width}x{height} | Steps: {num_steps} | CFG: {guidance_scale} | Images: {num_images}")
        pipe = self.ensure_on_gpu()
        try:
            n_tok = len(pipe.tokenizer(prompt)["input_ids"])
            info(f"TE: {n_tok} токенов, лимит {self._max_seq}")
            if n_tok + 32 > self._max_seq:
                warning("промпт длиннее лимита — хвост будет ОБРЕЗАН")
        except Exception:
            pass

        from saves import ImageSaver, GenerationMetadata
        out_dir = Path(self.app_config.get_output_dir()); out_dir.mkdir(parents=True, exist_ok=True)
        saver = ImageSaver(output_dir=out_dir, fmt=self.app_config.get_output_format(),
                           quality=self.app_config.get_output_quality())
        generated = []

        auto_view = self.cfg.get("output", {}).get("auto_view", True)
        viewer_notify = None
        if auto_view:
            import importlib.util
            if importlib.util.find_spec("image_viewer") is not None:
                try:
                    from image_viewer import notify as viewer_notify
                except Exception as e:
                    warning(f"viewer: {e}")
            else:
                warning("image_viewer не найден — auto_view отключён")
        spool_dir = str(out_dir.parent / "_viewer")

        from krea2_fp8_native import w8a8_report
        w8a8_initial = w8a8_report(pipe.transformer)
        print("[w8a8] load:", w8a8_initial)

        with torch.inference_mode():
            pe, pm = pipe.encode_prompt(prompt, device=torch.device(self._device_1),
                                        max_sequence_length=self._max_seq)
            pe, pm = pe.to(self._device_0), pm.to(self._device_0)
            npe = npm = None
            if guidance_scale > 0 and negative_prompt:      # Krea2: CFG при >0
                npe, npm = pipe.encode_prompt(negative_prompt, device=torch.device(self._device_1),
                                              max_sequence_length=self._max_seq)
                npe, npm = npe.to(self._device_0), npm.to(self._device_0)

        for i in range(num_images):
            current_seed = seed + i if seed is not None else random.SystemRandom().randint(10**15, 10**16 - 1)
            section(f"IMAGE {i+1}/{num_images}", "🖼️")
            info(f"Seed: {current_seed} | {width}x{height} | Steps: {num_steps}")

            t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            with torch.inference_mode():
                gen = torch.Generator(device=self._device_0).manual_seed(current_seed)
                result = pipe(
                    prompt=None, prompt_embeds=pe, prompt_embeds_mask=pm,
                    negative_prompt_embeds=npe, negative_prompt_embeds_mask=npm,
                    width=width, height=height, num_inference_steps=num_steps,
                    guidance_scale=guidance_scale, generator=gen, output_type="pil")
            t1.record(); torch.cuda.synchronize()
            elapsed = t0.elapsed_time(t1) / 1000.0              # знак исправлен

            if i == 0:
                w8a8_after = w8a8_report(self._pipe.transformer)
                if w8a8_after != w8a8_initial:
                    print("[w8a8] first frame:", w8a8_after)

            for gi, total in self._gpu_totals:
                info(f"GPU{gi}: {torch.cuda.memory_allocated(gi)/1024**3:.1f}/"
                     f"{total:.1f} GB "
                     f"(peak: {torch.cuda.max_memory_allocated(gi)/1024**3:.1f})")

            image = result.images[0]
            meta = GenerationMetadata(
                prompt=prompt, negative_prompt=negative_prompt or "",
                model_name=model_name, num_steps=num_steps,
                guidance_scale=guidance_scale, seed=current_seed, width=width,
                height=height, sampler_name="euler (flow-match)",
            )
            output_path = saver.save_image(image, meta)
            generated.append(str(output_path))
            success(f"{elapsed:.1f}s -> {output_path}")

            if auto_view and viewer_notify is not None:
                try:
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
                        "spool": spool_dir,
                    })
                except Exception as e:
                    warning(f"viewer: {e}")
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
        gc.collect(); torch.cuda.empty_cache()
        section("UNLOAD COMPLETE", "✅")
        info("VRAM cleared")



