# Нитка 2: Генерация FLUX 2

## Схематично

```
main_menu.py
  │
  ├─ run_model_single("FLUX 2", "flux2", Flux2Generator, 20, 3.5)
  │   │
  │   ├─ probe_one() → pre-flight verdict (model_test.py)
  │   ├─ resolve() → params + source (session > config > preset)
  │   ├─ model_cache.get(Flux2Generator, app_config, model_path, repo)
  │   │
  │   └─ Flux2Generator.generate(**params)
  │       │
  │       ├─ ensure_on_gpu() → _build_pipeline()
  │       │   ├─ _init_blackwell(0) → BlackwellOptimizer
  │       │   ├─ convert_checkpoint(fp8) → bf16_v2.safetensors
  │       │   ├─ Flux2Transformer2DModel.from_config(REPO) + load_state_dict(assign=True)
  │       │   ├─ enable_layerwise_casting(fp8→bf16)
  │       │   ├─ fix_fp8_normalization(transformer, bf16)
  │       │   ├─ AutoencoderKLFlux2.from_pretrained → GPU 0
  │       │   ├─ Qwen3ForCausalLM.from_pretrained(nf4) → GPU 1
  │       │   └─ Flux2KleinPipeline.from_pretrained → GPU 0
  │       │
  │       ├─ _get_embeds(pipe, prompt) → encode_prompt на GPU0 → кэш
  │       │
  │       └─ цикл генерации
  │           ├─ batch (по perf.batch_size)
  │           ├─ pipe(**call) → PIL images
  │           └─ get_save_pool().submit(saver.save_image) → CPU-пул
  │
  └─ session_store.save(model_path.name, params)
```

---

## 1. Вход: `main_menu.py::run_model_single()`

**Путь:** `main_menu.py:296`

```python
def run_model_single(model_type, detector_type, generator_class, default_steps, default_cfg):
    # 1. Выбор модели из scan_models_for_menu()
    models = scan_models_for_menu(str(SESSION_MODEL_DIR))
    filtered = [(p, mt, e) for p, mt, e in models if mt == detector_type]
    m_idx = select_item(filtered, f"Выберите {model_type} модель")
    model_path, _, _ = filtered[m_idx]

    # 2. Pre-flight verdict
    probe_one(model_path)

    # 3. Выбор конфига
    configs = configs_for_model(model_path, detector_type)
    config_path = ...  # выбор пользователем

    # 4. Резолв параметров: session > config > preset
    params, src = resolve(detector_type, model_path.name, cfg_gen, session, explicit=variant_name)

    # 5. Получение генератора из кэша
    gen = model_cache.get(generator_class, app_config, model_path, repo)

    # 6. Генерация
    gen.generate(**params, model_name=model_type)

    # 7. Сохранение сессии
    session_store.save(model_path.name, params)
```

**Входные данные:**
- `model_type` = `"FLUX 2"` (для отображения)
- `detector_type` = `"flux2"` (для model_detector)
- `generator_class` = `Flux2Generator`
- `default_steps` = `20`
- `default_cfg` = `3.5`

---

## 2. Инициализация: `Flux2Generator.__init__()`

**Путь:** `flux2_generator.py:32`

```python
def __init__(self, app_config):
    self.app_config = app_config
    self.cfg = app_config.raw_config
    self._pipe = None
    self._loaded = False
    self._device_0 = "cuda:0"
    self._device_1 = "cuda:1"
    self._blackwell = None
    self._embed_cache = {}          # prompt → (embeds, aux)
    self._accepts_embeds = None

    # Резолв пути модели
    self._models_dir = Path(self.cfg["model"]["models_dir"])
    self._model_filename = self.cfg["model"]["model_filename"]
    self.model_path = self._models_dir / self._model_filename

    # Определение base/distilled
    v = self.cfg["model"].get("variant", "")
    self._is_base = v == "base" if v in ("base", "distilled") else "base" in self._model_filename

    # Резолв репо: локальная папка > HF
    _name = "FLUX.2-klein-base-9B" if self._is_base else "FLUX.2-klein-9B"
    self._repo = "black-forest-labs/" + _name
    for _cand in (self._models_dir.parent / _name, self._models_dir / _name):
        if (_cand / "model_index.json").exists():
            self._repo = str(_cand)
            break

    configure(self.cfg.get("performance", {}), str(self._models_dir))
```

**Передаёт дальше:** `self.model_path`, `self._repo`, `self._is_base` → `_build_pipeline()`

---

## 3. Сборка пайплайна: `Flux2Generator._build_pipeline()`

**Путь:** `flux2_generator.py:96`

```python
def _build_pipeline(self):
    if self._loaded:
        return self._pipe

    # 1. Blackwell-оптимизация
    self._init_blackwell(0)

    # 2. Конвертация FP8 → BF16 (один раз)
    bf16_path = self.model_path.parent / (self._model_filename.replace('.safetensors', '_bf16_v2.safetensors'))
    if not bf16_path.exists():
        bf16_sd = convert_checkpoint(str(self.model_path))
        save_file(bf16_sd, str(bf16_path))
    self._bf16_path = bf16_path

    # 3. Загрузка трансформера
    config = Flux2Transformer2DModel.load_config(REPO, subfolder="transformer")
    transformer = Flux2Transformer2DModel.from_config(config)
    transformer.load_state_dict(bf16_sd, strict=True, assign=True)

    # 4. FP8 layerwise casting (хранение FP8, вычисления BF16)
    transformer.enable_layerwise_casting(
        storage_dtype=torch.float8_e4m3fn,
        compute_dtype=torch.bfloat16,
        skip_modules_pattern=("pos_embed", "norm", "modulation", ...),
    )

    # 5. Страховка: fp32 norm → bf16
    fix_fp8_normalization(transformer, torch.bfloat16)

    # 6. GPU 0: Transformer + VAE
    transformer = transformer.to(self._device_0)
    vae = AutoencoderKLFlux2.from_pretrained(REPO, subfolder="vae", torch_dtype=torch.bfloat16)
    vae = vae.to(self._device_0)
    vae.enable_slicing()

    # 7. GPU 1: Qwen3-8B TE (NF4)
    text_encoder = Qwen3ForCausalLM.from_pretrained(
        REPO, subfolder="text_encoder",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", ...),
        device_map={"": 1},
    )

    # 8. Сборка пайплайна
    self._pipe = Flux2KleinPipeline.from_pretrained(
        REPO, transformer=transformer, text_encoder=text_encoder, vae=vae,
    )

    # 9. 2-GPU routing
    class Flux2KleinPipeline2GPU(Flux2KleinPipeline):
        @property
        def _execution_device(self):
            return torch.device("cuda:0")
    self._pipe.__class__ = Flux2KleinPipeline2GPU

    self._loaded = True
    return self._pipe
```

**GPU раскладка:**
| Компонент | GPU | Память |
|-----------|-----|--------|
| Transformer (FP8 storage) | 0 | ~12 GB |
| VAE (BF16) | 0 | ~2 GB |
| Qwen3-8B TE (NF4) | 1 | ~5-6 GB |
| **Итого** | | **~19 GB** |

---

## 4. Кэш эмбеддингов: `Flux2Generator._get_embeds()`

**Путь:** `flux2_generator.py:62`

```python
def _get_embeds(self, pipe, prompt):
    hit = self._embed_cache.get(prompt)
    if hit is not None:
        return hit  # кэш-хит

    with torch.inference_mode():
        emb, aux = pipe.encode_prompt(prompt=prompt, device=torch.device(self._device_0))

    # LRU: максимум 16 записей
    if len(self._embed_cache) >= 16:
        self._embed_cache.clear()
    self._embed_cache[prompt] = (emb, aux)
    return emb, aux
```

**Зачем:** TE кодирует промпт ОДИН раз. Кэш живёт между запусками генерации (внутри кэша `model_cache`).

**Передаёт дальше:** `(prompt_embeds, aux)` → `generate()`

---

## 5. Генерация: `Flux2Generator.generate()`

**Путь:** `flux2_generator.py:188`

```python
def generate(self, prompt, negative_prompt="", width=832, height=1216, num_steps=20,
             guidance_scale=3.5, num_images=1, seed=None, model_name="FLUX2", **kwargs):
    pipe = self.ensure_on_gpu()

    # 1. Инициализация ImageSaver
    saver = ImageSaver(
        output_dir=Path(self.app_config.get_output_dir()),
        fmt=self.app_config.get_output_format(),
        quality=self.app_config.get_output_quality(),
    )

    # 2. Конфигурация батча
    batch = max(1, int(self.cfg["performance"].get("batch_size", 1)))
    use_cache = bool(self.cfg["performance"].get("embed_cache", True))

    # 3. Пред-кодирование (GPU1 → GPU0)
    neg_embeds = None
    if negative_prompt and guidance_scale > 1 and self._is_base:
        neg_embeds = self._get_embeds(pipe, negative_prompt)[0]
    pos_embeds = self._get_embeds(pipe, prompt)[0] if use_embeds else None

    # 4. Цикл генерации
    save_jobs = []
    i = 0
    while i < num_images:
        n = min(batch, num_images - i)
        seeds = [...]  # batch of seeds

        # 5. Запуск пайплайна
        with torch.inference_mode():
            gens = [torch.Generator(device=self._device_0).manual_seed(s) for s in seeds]
            call = dict(
                width=width, height=height,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                generator=gens,
                num_images_per_prompt=n,
                output_type="pil",
                negative_prompt_embeds=neg_embeds,
            )
            if use_embeds:
                call["prompt"] = None
                call["prompt_embeds"] = pos_embeds
            else:
                call["prompt"] = prompt

            result = pipe(**call)

        # 6. Отложенное сохранение на CPU-пул
        for img, s in zip(result.images, seeds):
            fut = get_save_pool().submit(
                saver.save_image, image=img, prompt=prompt,
                negative_prompt=negative_prompt, model_name=model_name,
                num_steps=num_steps, guidance_scale=guidance_scale, seed=s,
                width=width, height=height,
                sampler_name="FlowMatchEulerDiscrete", is_sdxl=False,
            )
            save_jobs.append((fut, s))

        i += n
        # НИКАКОГО empty_cache() между кадрами

    # 7. Сбор результатов
    generated = []
    for fut, s in save_jobs:
        path = fut.result()
        generated.append(str(path))
    return generated
```

**Точки разветвления:**
- `if negative_prompt and guidance_scale > 1 and self._is_base` → негативный промпт только для base
- `if use_embeds` → prompt_embeds или prompt
- `try: pipe(**call) except OOM` → откат на batch=1

---

## 6. Сохранение: `saves.py::ImageSaver.save_image()`

**Путь:** `saves.py:25`

```python
def save_image(self, image, prompt, negative_prompt, model_name, num_steps,
               guidance_scale, seed, width, height, sampler_name, is_sdxl=False):
    timestamp = datetime.now().strftime("%H%M%S")
    seed_short = str(seed)[:6]
    filename = f"{timestamp}_{seed_short}.png"
    output_path = self.output_dir / filename

    sd_metadata = (
        f"{prompt}\n"
        f"Negative prompt: {negative_prompt}\n"
        f"Steps: {num_steps}, Sampler: {sampler_name}, "
        f"Schedule: flow-match (dynamic shift), "
        f"CFG scale: {guidance_scale}, Seed: {seed}, Size: {width}x{height}, "
        f"Model: {model_name}"
    )

    if self.fmt == "PNG":
        pnginfo = PngInfo()
        pnginfo.add_text("Comment", sd_metadata)
        image.save(output_path, "PNG", pnginfo=pnginfo)
    elif self.fmt == "WEBP":
        image.save(output_path, "WEBP", quality=self.quality, method=6)
    else:  # JPEG
        image.save(output_path, "JPEG", quality=min(self.quality, 100),
                   comment=sd_metadata.encode('utf-8'), optimize=True)
    return output_path
```

**Вызов:** через `get_save_pool().submit()` → CPU-пул, не блокирует GPU0.

---

## Ключевые точки

| # | Модуль | Функция | Что делает |
|---|--------|---------|-----------|
| 1 | `main_menu.py` | `run_model_single()` | Точка входа: выбор модели, конфига, кэш-генератор |
| 2 | `flux2_generator.py` | `Flux2Generator.__init__()` | Резолв пути, variant (base/distilled), репо |
| 3 | `flux2_generator.py` | `Flux2Generator._build_pipeline()` | Загрузка 2x GPU: Transformer+VAE на GPU0, TE на GPU1 |
| 4 | `flux2_generator.py` | `Flux2Generator._get_embeds()` | Кэш эмбеддингов (LRU, 16 записей) |
| 5 | `flux2_generator.py` | `Flux2Generator.generate()` | Цикл генерации, батчинг, отложенное сохранение |
| 6 | `saves.py` | `ImageSaver.save_image()` | Сохранение PNG/JPEG/WEBP с metadata |
| 7 | `model_cache.py` | `model_cache.get()` | Кэш генератора (живёт между запусками) |
| 8 | `session_store.py` | `session_store.save()` | Сохранение параметров сессии |

---

## Импортная цепочка

```
flux2_generator.py
  ├─ from colors import section, info, warning, success, error
  ├─ from blackwell_optimizer import BlackwellOptimizer
  ├─ from convert_fp8_checkpoint import convert_checkpoint
  ├─ from safetensors.torch import load_file, save_file
  ├─ from fp8_cast_fixer import fix_fp8_normalization
  ├─ from cpu_workers import get_save_pool, configure
  │
  ├─ from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel, AutoencoderKLFlux2
  ├─ from transformers import Qwen3ForCausalLM, BitsAndBytesConfig
  ├─ from torch.nn.attention import sdpa_kernel, SDPBackend
  │
  ├─ from saves import ImageSaver (локально в generate())
  └─ from cpu_workers import get_save_pool
```

---

## Передача данных

| Шаг | Откуда | Куда | Что передаётся | Тип |
|-----|--------|------|---------------|-----|
| 1 | main_menu | Flux2Generator | app_config | AppConfig |
| 2 | Flux2Generator.__init__ | _build_pipeline | model_path, _repo, _is_base | Path, str, bool |
| 3 | _build_pipeline | _pipe | Flux2KleinPipeline | Pipeline |
| 4 | generate | _get_embeds | pipe, prompt | Pipeline, str |
| 5 | _get_embeds | generate | (prompt_embeds, aux) | Tensor, Tensor |
| 6 | generate | pipe | **call (kwargs)** | dict |
| 7 | generate | saver.save_image | image, metadata | PIL.Image, str, int, ... |
| 8 | generate | session_store.save | model_path, params | str, dict |

---

## Зависимости

| Модуль | Зачем | Кто вызывает |
|--------|-------|-------------|
| `blackwell_optimizer.py` | Оптимизация VRAM для 16GB Blackwell | `_init_blackwell(0)` |
| `convert_fp8_checkpoint.py` | FP8 → BF16 конвертация (один раз) | `_build_pipeline()` |
| `fp8_cast_fixer.py` | fp32 norm → bf16 страховка | `_build_pipeline()` |
| `cpu_workers.py` | CPU-пул для PNG-сжатия | `get_save_pool()` |
| `model_cache.py` | Кэш генератора между запусками | `main_menu.py::run_model_single()` |
| `session_store.py` | Сохранение параметров сессии | `main_menu.py::run_model_single()` |
| `saves.py` | ImageSaver — сохранение с metadata | `generate()` |
| `app_config.py` | Конфигурация (output_dir, format, quality) | `__init__`, `generate()` |

---

## Точки разветвления

### 1. Base vs Distilled
```python
if self._is_base:
    # негативный промпт, CFG > 1
    neg_embeds = self._get_embeds(pipe, negative_prompt)[0]
else:
    # distilled: CFG=1.0, негатив игнорируется
```

### 2. Embed cache hit/miss
```python
hit = self._embed_cache.get(prompt)
if hit is not None:
    return hit  # кэш-хит, не кодируем
# ... кодируем и сохраняем в кэш
```

### 3. Batch OOM fallback
```python
try:
    result = pipe(**call)
except torch.cuda.OutOfMemoryError:
    if n > 1:
        batch = 1  # откат на одиночную генерацию
        continue
    raise
```

### 4. Embeds vs prompt
```python
if use_embeds:
    call["prompt"] = None
    call["prompt_embeds"] = pos_embeds
else:
    call["prompt"] = prompt  # кодируем на каждой итерации
```

---

## Цикл жизни генератора

```
main_menu.py::run_model_single()
  │
  ├─ model_cache.get(Flux2Generator, ...)
  │   ├─ Если в кэше → вернуть существующий
  │   └─ Если нет → создать новый → сохранить в кэш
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

**Кэш живёт** между вызовами `generate()` (пока не `clear_model_cache()`). Модель не грузится заново.
