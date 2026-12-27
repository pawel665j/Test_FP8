"""
FLUX 2 Generator — standalone (NO FORGE), multicore patch.
GPU 0: Transformer (FP8 storage / BF16 compute) + VAE
GPU 1: Qwen3-8B Text Encoder (NF4) + кэш эмбеддингов
CPU  : пул PNG-сжатия (8 потоков), скан моделей (16 потоков)
"""
import gc
import random
import inspect
import time
import torch
from pathlib import Path

torch.set_float32_matmul_precision('high')

from colors import section, info, warning, success, error
from blackwell_optimizer import BlackwellOptimizer
from convert_fp8_checkpoint import convert_checkpoint
from fp8_cast_fixer import fix_fp8_normalization
from cpu_workers import get_save_pool, configure


class Flux2Generator:
    def __init__(self, app_config):
        self.app_config = app_config
        self.cfg = app_config.raw_config
        self._pipe = None
        self._loaded = False
        self._device_0 = "cuda:0"
        self._device_1 = "cuda:1"
        self._blackwell = None
        self._embed_cache = {}          # prompt -> (embeds, aux), tensors на cuda:0
        self._accepts_embeds = None     # поддерживает ли pipe(prompt_embeds=...)
        self._lat_sink = None           # куда писать латенты перед декодом
        self._lat_meta = {}
        self.last_seeds = []

        self._models_dir = Path(self.cfg.get("model", {}).get("models_dir", "S:/test/models/checkpoints"))
        self._model_filename = self.cfg.get("model", {}).get("model_filename", "flux-2-klein-base-9b-fp8.safetensors")
        self.model_path = self._models_dir / self._model_filename
        v = self.cfg.get("model", {}).get("variant", "")
        if v in ("base", "distilled"):
            self._is_base = v == "base"
            info(f"variant={v} (источник: config)")
        else:
            self._is_base = "base" in self._model_filename.lower()
            warning("variant нет в конфиге — legacy по имени. Запиши model.variant.")
        _name = "FLUX.2-klein-base-9B" if self._is_base else "FLUX.2-klein-9B"
        self._repo = f"black-forest-labs/{_name}"          # запасной вариант
        for _cand in (self._models_dir.parent / _name,     # S:\test\models\FLUX.2-...
                      self._models_dir / _name):
            if (_cand / "model_index.json").exists() or (_cand / "transformer" / "config.json").exists():
                self._repo = str(_cand)                    # ← локальная папка, приоритет
                break

        configure(self.cfg.get("performance", {}), str(self._models_dir))

    def _init_blackwell(self, gpu_id: int):
        self._blackwell = BlackwellOptimizer(f"cuda:{gpu_id}")
        self._blackwell.initialize()
        self._blackwell.optimize_vram_for_16gb()
        info(f"Blackwell: {'YES' if self._blackwell.is_blackwell else 'NO'}")
        info(f"FP8: {'YES' if self._blackwell.fp8_supported else 'NO'}")
        info(f"BF16: {'YES' if self._blackwell.bf16_supported else 'NO'}")

    def _report_vram(self):
        for i in range(torch.cuda.device_count()):
            total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            info(f"GPU{i}: {allocated:.1f}/{total:.1f} GB allocated, {reserved:.1f} GB reserved")

    def _get_embeds(self, pipe, prompt):
        """TE на GPU1 гоняется ОДИН раз на промпт. Дальше — кэш (живёт между запусками)."""
        hit = self._embed_cache.get(prompt)
        if hit is not None:
            return hit
        with torch.inference_mode():
            emb, aux = pipe.encode_prompt(prompt=prompt, device=torch.device(self._device_0))
        emb = emb.to(self._device_0, torch.bfloat16)   # aux не трогаем — там ids
        if len(self._embed_cache) >= 16:
            self._embed_cache.clear()
        self._embed_cache[prompt] = (emb, aux)
        return emb, aux

    def _build_pipeline(self):
        """Load FLUX.2 Klein pipeline with 2x GPU placement."""
        if self._loaded:
            return self._pipe
        gc.collect()
        torch.cuda.empty_cache()
        section("VRAM CLEANUP", "🧹")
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
            raise FileNotFoundError(f"FLUX 2 Klein model not found: {self.model_path}")
        model_size = self.model_path.stat().st_size / 1024**3
        section("MODEL LOADING", "📦")
        info(f"Model: {self._model_filename} ({model_size:.1f} GB FP8)")

        try:
            from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel, AutoencoderKLFlux2
            from diffusers.utils import logging as dlogging
            from transformers import BitsAndBytesConfig, Qwen3ForCausalLM
            dlogging.set_verbosity_error()
            REPO = self._repo

            info("Loading transformer config from HF repo...")
            try:
                config = Flux2Transformer2DModel.load_config(REPO, subfolder="transformer", local_files_only=True)
            except Exception:
                _fb = self._models_dir.parent / "FLUX.2-klein-9B"
                REPO = str(_fb) if _fb.is_dir() else "black-forest-labs/FLUX.2-klein-9B"
                warning(f"{self._repo} не подошёл → фолбэк на {REPO}")
                config = Flux2Transformer2DModel.load_config(
                    REPO, subfolder="transformer", local_files_only=True,
                )

            # meta + assign=True — ноль RAM, ноль файлов на диск
            t0 = time.perf_counter()
            sd = convert_checkpoint(str(self.model_path))
            info(f"Remap FP8→diffusers: {len(sd)} тензоров за {time.perf_counter()-t0:.1f}s")

            with torch.device("meta"):                      # создание модели = 0 RAM
                transformer = Flux2Transformer2DModel.from_config(config)
            transformer.load_state_dict(sd, strict=True, assign=True)
            del sd
            leftover  = [n for n, p in transformer.named_parameters() if p.device.type == "meta"]
            leftover += [n for n, b in transformer.named_buffers()    if b.device.type == "meta"]
            if leftover:
                raise RuntimeError(f"не покрыто чекпойнтом: {leftover[:8]}")

            transformer.enable_layerwise_casting(
                storage_dtype=torch.float8_e4m3fn,
                compute_dtype=torch.bfloat16,
                skip_modules_pattern=("pos_embed", "norm", "modulation", "time_guidance_embed",
                                      "x_embedder", "context_embedder", "proj_out"),
            )
            # Страховка dtype: norm-веса fp32 → bf16 (иначе RuntimeError в matmul)
            fixed = fix_fp8_normalization(transformer, torch.bfloat16, verbose=False)
            if fixed:
                info(f"fp8_fixer: {fixed} norm-весов fp32→bf16")
            transformer = transformer.to(self._device_0)
            success("Transformer loaded on GPU 0 (FP8 storage / BF16 compute)")

            vae = AutoencoderKLFlux2.from_pretrained(REPO, subfolder="vae",
                                                     torch_dtype=torch.bfloat16, local_files_only=True)
            vae = vae.to(self._device_1)          # GPU1: после NF4-TE свободно ~10 ГБ
            vae.enable_slicing()
            if hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
            _orig_decode = vae.decode
            vae.decode = lambda z, *a, **kw: self._decode_safe(vae, _orig_decode, z, *a, **kw)
            success(f"VAE on {self._device_1} (декод вне GPU0)")

            text_encoder = Qwen3ForCausalLM.from_pretrained(
                REPO, subfolder="text_encoder",
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                ),
                device_map={"": 1}, local_files_only=True, low_cpu_mem_usage=True,
            )
            success("Text encoder loaded on GPU 1 (NF4 ~5-6 GB)")

            self._pipe = Flux2KleinPipeline.from_pretrained(
                REPO, transformer=transformer, text_encoder=text_encoder,
                vae=vae, local_files_only=True,
            )
            self._pipe.register_to_config(is_distilled=not self._is_base)
            from diffusers import FlowMatchEulerDiscreteScheduler
            self._pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
                self._pipe.scheduler.config, use_dynamic_shifting=True, use_karras_sigmas=False
            )

            class Flux2KleinPipeline2GPU(Flux2KleinPipeline):
                @property
                def _execution_device(self):
                    return torch.device("cuda:0")
            self._pipe.__class__ = Flux2KleinPipeline2GPU

            self._loaded = True
            success("FLUX 2 Klein ready! GPU0=Transformer+VAE, GPU1=TE(NF4)+embed-cache")
            self._report_vram()
            return self._pipe
        except Exception as e:
            error(f"Failed to load FLUX 2 Klein: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _decode_safe(self, vae, orig, z, *a, **kw):
        """GPU1 → GPU0 → CPU. Латенты в RAM, на диск — только при провале."""
        from torch.nn.attention import sdpa_kernel, SDPBackend
        keep = z.detach().to("cpu")     # живёт до конца декода
        backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                    SDPBackend.MATH, SDPBackend.CUDNN_ATTENTION]
        last = None
        for dev in (self._device_1, self._device_0, "cpu"):
            try:
                if str(vae.device) != dev:
                    vae.to(dev)
                if dev == "cpu":
                    warning("декод на CPU — медленно, но картинка будет")
                with sdpa_kernel(backends):
                    out = orig(z.to(dev), *a, **kw)
                if isinstance(out, tuple):
                    return (out[0].to(self._device_0),) + out[1:]
                out.sample = out.sample.to(self._device_0)
                return out
            except Exception as e:
                if "out of memory" not in str(e).lower():
                    raise
                last = e
                warning(f"декод на {dev}: OOM → следующий")
                torch.cuda.empty_cache()
        if self._lat_sink is not None:
            try:
                torch.save({"latents": keep, **self._lat_meta}, self._lat_sink)
                warning(f"декод провален; латенты сохранены: {self._lat_sink}")
            except Exception as e:
                warning(f"латенты не сохранены: {e}")
            self._lat_sink = None
        raise RuntimeError("декод не удался ни на одном устройстве") from last

    def generate(self, prompt, negative_prompt="", width=832, height=1216, num_steps=20,
                 guidance_scale=3.5, num_images=1, seed=None, model_name="FLUX2", **kwargs):
        section("FLUX 2 KLEIN GENERATION", "⚡")
        info(f"Prompt: {prompt[:80]}...")
        info(f"Params: {width}x{height} | Steps: {num_steps} | CFG: {guidance_scale} | Images: {num_images}")
        pipe = self.ensure_on_gpu()

        from saves import ImageSaver
        out_dir = Path(self.app_config.get_output_dir())
        out_dir.mkdir(parents=True, exist_ok=True)
        saver = ImageSaver(output_dir=out_dir, fmt=self.app_config.get_output_format(),
                           quality=self.app_config.get_output_quality())

        perf = self.cfg.get("performance", {})
        batch = max(1, int(perf.get("batch_size", 1)))       # 2 = попробуй, если VRAM влезет
        use_cache = bool(perf.get("embed_cache", True))      # False если что-то пойдёт не так

        if self._accepts_embeds is None:
            self._accepts_embeds = "prompt_embeds" in inspect.signature(pipe.__call__).parameters
        use_embeds = use_cache and self._accepts_embeds

        # GPU1 кодирует ОДИН раз, GPU0 потом не ждёт TE на каждой картинке/повторе
        neg_embeds = None
        if negative_prompt and guidance_scale > 1 and self._is_base:
            neg_embeds = self._get_embeds(pipe, negative_prompt)[0]
        pos_embeds = self._get_embeds(pipe, prompt)[0] if use_embeds else None

        save_jobs = []
        self.last_seeds = []
        i = 0
        while i < num_images:
            n = min(batch, num_images - i)
            seeds = [(seed + i + j) if seed is not None
                     else random.SystemRandom().randint(10**15, 10**16 - 1) for j in range(n)]
            section(f"IMAGE {i+1}-{i+n}/{num_images}", "🖼️")
            info(f"Seeds: {seeds} | batch={n}")
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                with torch.inference_mode():
                    self.last_seeds.extend(seeds)
                    self._lat_sink = out_dir / f"{time.strftime('%H%M%S')}_{seeds[0]}_lat.pt"
                    self._lat_meta = dict(seeds=seeds, width=width, height=height, prompt=prompt,
                                          negative_prompt=negative_prompt or "", num_steps=num_steps,
                                          guidance_scale=guidance_scale, model=self._model_filename,
                                          sampler="FlowMatchEulerDiscrete")
                    gens = [torch.Generator(device=self._device_0).manual_seed(s) for s in seeds]
                    call = dict(width=width, height=height, num_inference_steps=num_steps,
                                guidance_scale=guidance_scale, generator=gens,
                                num_images_per_prompt=n, output_type="pil",
                                negative_prompt_embeds=neg_embeds)
                    if use_embeds:
                        call["prompt"] = None
                        call["prompt_embeds"] = pos_embeds
                    else:
                        call["prompt"] = prompt
                    result = pipe(**call)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if isinstance(e, RuntimeError) and "out of memory" not in str(e).lower():
                    raise
                if n > 1:
                    warning(f"OOM на batch={n} → откат на batch=1, повторяю")
                    batch = 1
                    torch.cuda.empty_cache()
                    continue
                raise
            end.record()
            torch.cuda.synchronize()
            elapsed = start.elapsed_time(end) / 1000.0   # правильный порядок!

            for gi in range(torch.cuda.device_count()):
                alloc = torch.cuda.memory_allocated(gi) / 1024**3
                peak = torch.cuda.max_memory_allocated(gi) / 1024**3
                total = torch.cuda.get_device_properties(gi).total_memory / 1024**3
                info(f"GPU{gi}: {alloc:.1f}/{total:.1f} GB (peak: {peak:.1f})")

            # PNG-сжатие уезжает на CPU-пул → GPU0 сразу считает следующую
            for img, s in zip(result.images, seeds):
                fut = get_save_pool().submit(
                    saver.save_image, image=img, prompt=prompt,
                    negative_prompt=negative_prompt or "", model_name=model_name,
                    num_steps=num_steps, guidance_scale=guidance_scale, seed=s,
                    width=width, height=height,
                    sampler_name="FlowMatchEulerDiscrete", is_sdxl=False,
                )
                save_jobs.append((fut, s))
            success(f"{elapsed:.1f}s ({n} шт) → PNG на CPU-пуле")
            i += n
            # НИКАКОГО empty_cache() между кадрами — аллокатор держит память горячей

        generated = []
        for fut, s in save_jobs:
            path = fut.result()
            generated.append(str(path))
            success(f"saved seed={s} -> {path}")
        return generated

    def _load_pipeline(self):  # backward compatibility
        return self.ensure_on_gpu()

    def ensure_on_gpu(self):
        if self._pipe is None:
            self._pipe = self._build_pipeline()
            self._loaded = True
        return self._pipe

    def unload(self):
        self._embed_cache.clear()   # там GPU-тензоры, чистим ДО gc
        self._pipe = None
        self._loaded = False
        self._accepts_embeds = None
        gc.collect()
        torch.cuda.empty_cache()
        section("UNLOAD COMPLETE", "✅")
