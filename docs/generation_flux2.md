# Нитка 2: Генерация FLUX 2

## Схематично

```
main_menu.py::run_model_single()  (main_menu.py:395)
  │
  ├─ scan_models_for_menu() → фильтр по model_type == "flux2"
  ├─ select_item() → выбор модели
  ├─ probe_one() → pre-flight verdict (model_test.py)
  ├─ configs_for_model() → выбор конфига
  ├─ load_config() → правка model_dir/model_filename/variant → запись конфига
  ├─ AppConfig(config_path)
  ├─ repo_for(detector_type, variant_name)
  ├─ resolve() → params + source (session > config > preset)
  ├─ model_cache.get(Flux2Generator, app_config, model_path, repo)
  │
  └─ Flux2Generator.generate(**params)
      │
      ├─ ensure_on_gpu() → _build_pipeline()  (flux2_generator.py:92)
      │   ├─ _init_blackwell(0)
      │   ├─ load_config REPO / transformer
      │   ├─ FP8 native путь (Blackwell): flux2_fp8_native.load_transformer_fp8()
      │   │   ├─ convert_checkpoint_native()   — remap без декванта, 0 байт на диск
      │   │   ├─ Flux2Transformer2DModel.from_config() на meta
      │   │   └─ quant_loader.inject() → FP8Linear / plain BF16
      │   ├─ fallback (нет FP8): convert_checkpoint() → meta → load_state_dict(assign=True)
      │   │   → enable_layerwise_casting(fp8 storage / bf16 compute) → fix_fp8_normalization()
      │   ├─ AutoencoderKLFlux2 → GPU 1, decode через _decode_safe() (GPU1 → GPU0 → CPU)
      │   ├─ Qwen3ForCausalLM (NF4) → GPU 1
      │   ├─ Flux2KleinPipeline.from_pretrained()
      │   ├─ register_to_config(is_distilled=not _is_base)
      │   ├─ scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
      │   └─ подмена класса на Flux2KleinPipeline2GPU (_execution_device = cuda:0)
      │
      ├─ _get_embeds() → encode_prompt на GPU0, ключ (prompt, _max_seq), кэш ≤16
      │
      └─ цикл генерации
          ├─ batch = performance.batch_size (по умолчанию 1)
          ├─ seeds: seed+i+j или random 10^15..10^16-1
          ├─ pipe(**call) → PIL images (при OOM на batch>1 → откат на batch=1)
          ├─ GPU-статистика VRAM
          ├─ get_save_pool().submit(saver.save_image, ...) → CPU-пул
          └─ return generated_paths
```

---

## 1. Вход: `main_menu.py::run_model_single()`

**Путь:** `main_menu.py:395`

Для FLUX 2 вызывается как `run_model_single("FLUX 2", "flux2", Flux2Generator, 20, 3.5)`.

1. `scan_models_for_menu(str(SESSION_MODEL_DIR))` → список `(path, model_type, entry)`, отбираются `model_type == "flux2"`.
2. `select_item()` → выбранный файл модели.
3. `probe_one(model_path)` — pre-flight отчёт (архитектура, квантизация, VRAM, repo check).
4. `configs_for_model(model_path, "flux2")` — сначала конфиги с совпадающим `model.model_filename`, иначе все с `model_type == "flux2"`; исключаются `_presets` и converted-имена.
5. Если конфигов нет — создаётся шаблон `make_config()` с вариантом, пресетными `width/height/num_steps/guidance_scale` и `output_dir = "S:/test/output"`.
6. `load_config(config_path)`; в конфиг подставляются `model.models_dir = model_path.parent`, `model.model_filename = model_path.name`, `model_type = "flux2"`, `variant = resolve_variant(...)`; конфиг перезаписывается.
7. `AppConfig(config_path)`; `repo = repo_for("flux2", variant_name)`; `resolve("flux2", model_path.name, cfg_gen, session, explicit=variant_name)` → `params, src` (приоритет session > config > preset).
8. `model_cache.get(Flux2Generator, app_config, model_path, repo)`.
9. Цикл: `gen.generate(**params, model_name="FLUX 2")` → `session_store.save(model_path.name, params)`. После генерации: Enter — повтор, `e` — параметры, `r` — размер, `k` — закрепить seed, `w` — записать params в конфиг, `0` — выход.

---

## 2. Инициализация: `Flux2Generator.__init__()`

**Путь:** `flux2_generator.py:24`

```python
def __init__(self, app_config):
    self.app_config = app_config
    self.cfg = app_config.raw_config
    self._pipe = None
    self._loaded = False
    self._device_0 = "cuda:0"
    self._device_1 = "cuda:1"
    self._blackwell = None
    self._embed_cache = {}          # (prompt, max_seq) -> (embeds, aux)
    self._accepts_embeds = None
    self._lat_sink = None           # путь для *_lat.pt при полном провале декода
    self._lat_meta = {}
    self.last_seeds = []

    self._models_dir = Path(self.cfg.get("model", {}).get("models_dir", "S:/test/models/checkpoints"))
    self._model_filename = self.cfg.get("model", {}).get("model_filename", "flux-2-klein-base-9b-fp8.safetensors")
    self.model_path = self._models_dir / self._model_filename

    v = self.cfg.get("model", {}).get("variant", "")
    if v in ("base", "distilled"):
        self._is_base = v == "base"
    else:
        self._is_base = "base" in self._model_filename.lower()   # legacy fallback по имени

    _name = "FLUX.2-klein-base-9B" if self._is_base else "FLUX.2-klein-9B"
    self._repo = f"black-forest-labs/{_name}"
    for _cand in (self._models_dir.parent / _name, self._models_dir / _name):
        if (_cand / "model_index.json").exists() or (_cand / "transformer" / "config.json").exists():
            self._repo = str(_cand)     # локальная папка приоритетнее HF
            break

    self._max_seq = int(self.cfg.get("generation", {}).get("max_sequence_length", 2048))
    configure(self.cfg.get("performance", {}), str(self._models_dir))
```

**Передаёт дальше:** `self.model_path`, `self._repo`, `self._is_base`, `self._max_seq` → `_build_pipeline()` / `_get_embeds()`.

---

## 3. Сборка пайплайна: `Flux2Generator._build_pipeline()`

**Путь:** `flux2_generator.py:92`

```python
def _build_pipeline(self):
    if self._loaded:
        return self._pipe
    gc.collect(); torch.cuda.empty_cache()
    self._init_blackwell(0)                # BlackwellOptimizer(cuda:0).initialize() + optimize_vram_for_16gb()
    # проверка существования model_path

    from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel, AutoencoderKLFlux2
    from transformers import BitsAndBytesConfig, Qwen3ForCausalLM

    # 1. Конфиг трансформера: локальный репо / HF; при ошибке — фолбэк на FLUX.2-klein-9B
    config = Flux2Transformer2DModel.load_config(REPO, subfolder="transformer", local_files_only=True)

    # 2. Трансформер: FP8 native (Blackwell) ИЛИ layerwise fallback
    if self._blackwell.fp8_supported:
        from flux2_fp8_native import load_transformer_fp8
        transformer = load_transformer_fp8(config, self.model_path, self._device_0)
    else:
        sd = convert_checkpoint(str(self.model_path))
        with torch.device("meta"):
            transformer = Flux2Transformer2DModel.from_config(config)
        transformer.load_state_dict(sd, strict=True, assign=True)
        del sd; gc.collect()
        transformer.enable_layerwise_casting(
            storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16,
            skip_modules_pattern=("pos_embed", "norm", "modulation", "time_guidance_embed",
                                  "x_embedder", "context_embedder", "proj_out"))
        fix_fp8_normalization(transformer, torch.bfloat16, verbose=False)
        transformer = transformer.to(self._device_0)

    # 3. VAE → GPU 1, декод обёрнут в _decode_safe
    vae = AutoencoderKLFlux2.from_pretrained(REPO, subfolder="vae",
                                             torch_dtype=torch.bfloat16, local_files_only=True)
    vae = vae.to(self._device_1)
    vae.enable_slicing()
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    vae.decode = lambda z, *a, **kw: self._decode_safe(vae, _orig_decode, z, *a, **kw)

    # 4. TE → GPU 1 (NF4)
    text_encoder = Qwen3ForCausalLM.from_pretrained(
        REPO, subfolder="text_encoder",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
        device_map={"": 1}, local_files_only=True, low_cpu_mem_usage=True)

    # 5. Пайплайн
    self._pipe = Flux2KleinPipeline.from_pretrained(
        REPO, transformer=transformer, text_encoder=text_encoder, vae=vae,
        local_files_only=True)
    self._pipe.register_to_config(is_distilled=not self._is_base)
    from diffusers import FlowMatchEulerDiscreteScheduler
    self._pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
        self._pipe.scheduler.config, use_dynamic_shifting=True, use_karras_sigmas=False)

    # 6. 2-GPU routing: главное устройство — cuda:0
    class Flux2KleinPipeline2GPU(Flux2KleinPipeline):
        @property
        def _execution_device(self):
            return torch.device("cuda:0")
    self._pipe.__class__ = Flux2KleinPipeline2GPU

    self._loaded = True
    return self._pipe
```

### FP8 native путь (Blackwell)

**Путь:** `flux2_fp8_native.py::load_transformer_fp8()`, `convert_fp8_checkpoint.py::convert_checkpoint_native()`, `quant_loader.py::inject()`

1. `convert_checkpoint_native(fp8_path)` читает single-file `.safetensors` через `safe_open` и делает remap Comfy/BFL-ключей в diffusers-имена без декванта:
   - `double_blocks.*` → `transformer_blocks.*`, `single_blocks.*` → `single_transformer_blocks.*`; qkv режется на q/k/v прямо в FP8;
   - `_GLOBAL` — соответствие глобальных ключей (`img_in` → `x_embedder`, `txt_in` → `context_embedder`, `time_in` → `time_guidance_embed`, модуляции, `final_layer` и т.д.);
   - для FP8-Linear (кроме skip-модулей `norm`, `modulation`, `time_guidance_embed`, `x_embedder`, `context_embedder`, `proj_out`, `pos_embed`) вес остаётся FP8, рядом кладётся родной `*.weight_scale`;
   - skip-модули и веса без scale деквантируются в BF16 (`_to_bf16`).
2. `Flux2Transformer2DModel.from_config(config)` создаётся на `meta`.
3. `quant_loader.inject(model, sd, device, native_fp4=False, compute_dtype=torch.bfloat16)`:
   - `split_recipes()` делит state_dict на `quant` (FP8/U8 + scale), `plain`, `meta` (`.comfy_quant`);
   - для каждого `nn.Linear` из `quant` вызывается `quant_runtime.build_linear()` → `FP8Linear(weight, scale, bias, granularity="tensor")` (FP8 веса + динамическая квантизация активаций, `torch._scaled_mm`);
   - `plain` грузится через `load_state_dict(strict=False, assign=True)`; FP32 → BF16;
   - если остались параметры/буферы на `meta` — `RuntimeError`.
4. `load_transformer_fp8()` проверяет `leftover`/`unexpected` и вызывает `model.to(device)`.

### Fallback при отсутствии FP8

Используется `convert_fp8_checkpoint.convert_checkpoint()`: потоковый remap Comfy/BFL → diffusers с деквантом FP8 → BF16 в оперативной памяти (на диск ничего не пишется), затем `enable_layerwise_casting(storage=fp8, compute=bf16)` и `fix_fp8_normalization()`.

### `_decode_safe()` — декод латентов

**Путь:** `flux2_generator.py:201`

```python
def _decode_safe(self, vae, orig, z, *a, **kw):
    keep = z.detach().to("cpu")            # латенты живут в RAM до конца декода
    backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH, SDPBackend.CUDNN_ATTENTION]
    for dev in (self._device_1, self._device_0, "cpu"):
        try:
            if str(vae.device) != dev:
                vae.to(dev)
            with sdpa_kernel(backends):
                out = orig(z.to(dev), *a, **kw)
            # результат возвращается на cuda:0
        except Exception as e:
            if "out of memory" not in str(e).lower():
                raise
            torch.cuda.empty_cache()        # OOM → пробуем следующее устройство
            continue
    # все устройства упали: если задан _lat_sink — сохранить латенты в .pt
    raise RuntimeError("декод не удался ни на одном устройстве")
```

- Порядок попыток: GPU 1 → GPU 0 → CPU (на CPU — предупреждение «медленно, но картинка будет»).
- При успехе `out.sample` (или первый элемент tuple) переносится на `cuda:0`.

### GPU-раскладка

| Компонент | GPU | Примечание |
|-----------|-----|-----------|
| `Flux2Transformer2DModel` | 0 | FP8 native (`torch._scaled_mm`) или layerwise FP8 storage/BF16 compute |
| `AutoencoderKLFlux2` (VAE, BF16) | 1 | декод через `_decode_safe`: GPU 1 → GPU 0 → CPU |
| `Qwen3ForCausalLM` (TE, NF4) | 1 | `device_map={"": 1}` |
| Кэш эмбеддингов | 0 | тензоры на `cuda:0` |

> VAE и TE вынесены на GPU 1 для экономии VRAM GPU 0 под трансформер: на одной карте с VAE память не умещалась (OOM). Декод VAE при нехватке памяти откатывается с GPU 1 на GPU 0, затем на CPU (`_decode_safe`).

---

## 4. Кэш эмбеддингов: `Flux2Generator._get_embeds()`

**Путь:** `flux2_generator.py:74`

```python
def _get_embeds(self, pipe, prompt):
    key = (prompt, self._max_seq)
    hit = self._embed_cache.get(key)
    if hit is not None:
        return hit

    n_tok = len(pipe.tokenizer(prompt)["input_ids"])
    info(f"TE: {n_tok} токенов, лимит {self._max_seq}")
    if n_tok + 32 > self._max_seq:
        warning("промпт длиннее лимита — хвост будет ОБРЕЗАН")

    with torch.inference_mode():
        emb, aux = pipe.encode_prompt(
            prompt=prompt, device=torch.device(self._device_0),
            max_sequence_length=self._max_seq)
    emb = emb.to(self._device_0, torch.bfloat16)

    if len(self._embed_cache) >= 16:
        self._embed_cache.clear()
    self._embed_cache[key] = (emb, aux)
    return emb, aux
```

- Ключ кэша — `(prompt, max_sequence_length)`, чтобы смена лимита не отдавала старые эмбеддинги.
- `max_sequence_length` берётся из `generation.max_sequence_length`, по умолчанию **2048**.
- При превышении лимита печатается предупреждение об обрезке промпта.
- Размер кэша — 16 записей, затем полная очистка.
- `aux` (ids/маска) не кастуется в bf16.

---

## 5. Генерация: `Flux2Generator.generate()`

**Путь:** `flux2_generator.py:235`

```python
def generate(self, prompt, negative_prompt="", width=832, height=1216, num_steps=20,
             guidance_scale=3.5, num_images=1, seed=None, model_name="FLUX2", **kwargs):
    pipe = self.ensure_on_gpu()
    saver = ImageSaver(output_dir=..., fmt=app_config.get_output_format(),
                       quality=app_config.get_output_quality())

    perf = self.cfg.get("performance", {})
    batch = max(1, int(perf.get("batch_size", 1)))
    use_cache = bool(perf.get("embed_cache", True))

    # поддерживает ли pipe(prompt_embeds=...)
    if self._accepts_embeds is None:
        self._accepts_embeds = "prompt_embeds" in inspect.signature(pipe.__call__).parameters
    use_embeds = use_cache and self._accepts_embeds

    # негативные эмбеддинги — только base, CFG > 1, непустой negative_prompt
    neg_embeds = None
    if negative_prompt and guidance_scale > 1 and self._is_base:
        neg_embeds = self._get_embeds(pipe, negative_prompt)[0]
    pos_embeds = self._get_embeds(pipe, prompt)[0] if use_embeds else None

    while i < num_images:
        n = min(batch, num_images - i)
        seeds = [(seed + i + j) if seed is not None
                 else random.SystemRandom().randint(10**15, 10**16 - 1) for j in range(n)]

        # путь для аварийного сохранения латентов *_lat.pt и метаданные к нему
        self._lat_sink = out_dir / f"{time.strftime('%H%M%S')}_{seeds[0]}_lat.pt"
        self._lat_meta = dict(seeds=seeds, width=width, height=height, prompt=prompt,
                              negative_prompt=negative_prompt or "", num_steps=num_steps,
                              guidance_scale=guidance_scale, model=self._model_filename,
                              sampler="FlowMatchEulerDiscrete")

        with torch.inference_mode():
            gens = [torch.Generator(device="cuda:0").manual_seed(s) for s in seeds]
            call = dict(width=width, height=height, num_inference_steps=num_steps,
                        guidance_scale=guidance_scale, generator=gens,
                        num_images_per_prompt=n, output_type="pil",
                        negative_prompt_embeds=neg_embeds)
            if use_embeds:
                call["prompt"] = None
                call["prompt_embeds"] = pos_embeds
            else:
                call["prompt"] = prompt
            result = pipe(**call)          # OOM на batch>1 → batch=1 и повтор

        # тайминг событиями CUDA, вывод VRAM по GPU
        # отправка сохранения на CPU-пул (не блокирует GPU)
        for img, s in zip(result.images, seeds):
            get_save_pool().submit(saver.save_image, image=img, prompt=prompt, ...)
        i += n
        # empty_cache() между кадрами НЕ вызывается
```

- `seeds`: при заданном `seed` — последовательные `seed+i+j`; иначе случайные 16-значные; итог сохраняется в `self.last_seeds` (используется меню для `k — закрепить seed`).
- `num_steps`, `width`, `height`, `guidance_scale` приходят из `resolve()` (session > config > preset).
- Настройка `performance.batch_size` > 1 пробует батч; при `torch.cuda.OutOfMemoryError` (или `RuntimeError` с "out of memory") откатывается на `batch = 1` и повторяет итерацию.
- Сохранение кадров асинхронное — через `cpu_workers.get_save_pool().submit(...)`.
- В конце — ожидание futures и возврат списка путей.

---

## 6. Сохранение: `saves.py::ImageSaver.save_image()`

**Путь:** `saves.py:60`

- **Имя файла:** `%d%m%y_%H%M` (например `291226_1425.png`), без seed; при совпадении имён `_unique_path()` добавляет `_1`, `_2`, … (существующие файлы не перезаписываются).
- **Расширение:** PNG / JPEG / WEBP по `output.format` (AppConfig по умолчанию `JPEG`, если секция не задаёт иное).
- **Метаданные:**
  - PNG — текстовый чанк `parameters` (A1111/Forge-совместимо): промпт, `Negative prompt:`, `Steps: ..., Sampler: ..., Schedule: flow-match (dynamic shift), CFG scale: ..., Seed: ..., Size: ..., Model: ...`;
  - JPEG/WEBP — EXIF `UserComment` через `piexif` (кириллица в unicode); если `piexif` не установлен, для JPEG пишется COM-комментарий `comment=`, для WEBP — только качество;
  - JPEG сохраняется с `quality=min(quality, 100)`, `optimize=True`; WEBP — `quality`, `method=6`.
- **Превью:** после сохранения вызывается `preview.Previewer.show(output_path)` (в `ui_simple.py` Tk-превью отключено через `saves._PREVIEW.enabled = False`).

---

## Ключевые точки

| # | Модуль | Функция | Что делает |
|---|--------|---------|-----------|
| 1 | `main_menu.py` | `run_model_single()` (строка 395) | Выбор модели/конфига, правка конфига, резолв params, кэш-генератор |
| 2 | `flux2_generator.py` | `Flux2Generator.__init__()` (24) | Путь модели, variant, repo (локальная папка / HF), `_max_seq` |
| 3 | `flux2_generator.py` | `_build_pipeline()` (92) | Загрузка: Transformer GPU0, VAE+TE GPU1, scheduler, 2-GPU routing |
| 4 | `flux2_fp8_native.py` | `load_transformer_fp8()` | FP8 native путь через `convert_checkpoint_native` + `quant_loader.inject` |
| 5 | `quant_loader.py` | `inject()` | Замена `nn.Linear` на `FP8Linear`, загрузка plain-весов на meta-модель |
| 6 | `fp8_runtime.py` | `FP8Linear` | scaled FP8 forward (`torch._scaled_mm`) с fallback |
| 7 | `flux2_generator.py` | `_decode_safe()` (201) | Декод VAE: GPU1 → GPU0 → CPU, аварийное сохранение латентов |
| 8 | `flux2_generator.py` | `_get_embeds()` (74) | Кэш эмбеддингов (prompt, max_seq), лимит 16 записей |
| 9 | `flux2_generator.py` | `generate()` (235) | Цикл генерации, батчинг, OOM-fallback, отложенное сохранение |
| 10 | `saves.py` | `ImageSaver.save_image()` (60) | PNG/JPEG/WEBP с metadata, уникальные имена |
| 11 | `model_cache.py` | `get()` | Process-level кэш генератора |
| 12 | `session_store.py` | `save()` | Сохранение параметров сессии в `.session_params.json` |

---

## Импортная цепочка

```
flux2_generator.py
  ├─ from colors import section, info, warning, success, error
  ├─ from blackwell_optimizer import BlackwellOptimizer
  ├─ from convert_fp8_checkpoint import convert_checkpoint
  ├─ from fp8_cast_fixer import fix_fp8_normalization
  ├─ from cpu_workers import get_save_pool, configure
  ├─ from flux2_fp8_native import load_transformer_fp8     (локально в _build_pipeline)
  ├─ from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel, AutoencoderKLFlux2
  ├─ from transformers import Qwen3ForCausalLM, BitsAndBytesConfig
  ├─ from torch.nn.attention import sdpa_kernel, SDPBackend
  ├─ from saves import ImageSaver                          (локально в generate)
  └─ from cpu_workers import get_save_pool
```

---

## Зависимости

| Модуль | Зачем | Кто вызывает |
|--------|-------|-------------|
| `blackwell_optimizer.py` | Проверка FP8/BF16, очистка VRAM | `_init_blackwell(0)` |
| `flux2_fp8_native.py` | FP8 native загрузка трансформера (Blackwell) | `_build_pipeline()` |
| `convert_fp8_checkpoint.py` | FP8 → diffusers remap; нативный и деквант-варианты | `flux2_fp8_native.py`, fallback |
| `quant_loader.py` / `quant_runtime.py` / `fp8_runtime.py` | FP8Linear, inject | `flux2_fp8_native.py` |
| `fp8_cast_fixer.py` | fp32 norm → bf16 (fallback-путь) | `_build_pipeline()` |
| `cpu_workers.py` | CPU-пул для PNG-сжатия | `configure()`, `get_save_pool()` |
| `model_cache.py` | Кэш генератора между запусками | `main_menu.py::run_model_single()` |
| `session_store.py` | Сохранение параметров сессии | `main_menu.py::run_model_single()` |
| `saves.py` | ImageSaver — сохранение с metadata | `generate()` |
| `app_config.py` | Конфигурация (output_dir, format, quality) | `__init__`, `generate()` |

---

## Точки разветвления

### 1. Base vs Distilled
```python
if self._is_base:
    # негативные эмбеддинги и CFG > 1 имеют смысл
else:
    # distilled: CFG=1.0, негатив игнорируется (neg_embeds = None)
```

### 2. Blackwell FP8 vs fallback
```python
if self._blackwell.fp8_supported:
    transformer = load_transformer_fp8(config, self.model_path, "cuda:0")
else:
    # convert_checkpoint + load_state_dict(assign=True) + enable_layerwise_casting + fix_fp8_normalization
```

### 3. Embed cache hit/miss
```python
key = (prompt, self._max_seq)
hit = self._embed_cache.get(key)
if hit is not None:
    return hit
# кодируем и сохраняем в кэш; при len >= 16 — clear()
```

### 4. Batch OOM fallback
```python
except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
    if isinstance(e, RuntimeError) and "out of memory" not in str(e).lower():
        raise
    if n > 1:
        batch = 1
        torch.cuda.empty_cache()
        continue
    raise
```

### 5. Embeds vs prompt
```python
if use_embeds:
    call["prompt"] = None
    call["prompt_embeds"] = pos_embeds
else:
    call["prompt"] = prompt
```

### 6. Декод VAE
GPU1 → GPU0 → CPU; при полном провале латенты сохраняются в `out_dir/<HHMMSS>_<seed>_lat.pt` (если `_lat_sink` задан), после чего поднимается `RuntimeError`.

---

## Цикл жизни генератора

```
main_menu.py::run_model_single()
  │
  ├─ model_cache.get(Flux2Generator, ...)
  │   ├─ Если в кэше → ensure_on_gpu() → вернуть существующий
  │   └─ Если нет → evict_all() → создать новый → ensure_on_gpu() → сохранить в кэш
  │
  └─ gen.generate(**params)
      │
      ├─ ensure_on_gpu()
      │   ├─ Если _pipe is None → _build_pipeline()
      │   └─ Если уже загружен → вернуть self._pipe
      │
      └─ Цикл генерации (num_images)
          └─ return generated_paths
```

**Кэш живёт** между вызовами `generate()`, пока не вызван `clear_model_cache()` / `evict_all()`. Модель не грузится заново.
