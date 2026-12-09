# Нитка 3: Генерация Krea2 Turbo

## Схематично

```
main_menu.py
  │
  ├─ run_model_single("KREA2 TURBO", "krea2", KreaGenerator, 8, 0.0)
  │   │
  │   ├─ probe_one() → pre-flight verdict (model_test.py)
  │   ├─ resolve() → params + source (session > config > preset)
  │   ├─ model_cache.get(KreaGenerator, app_config, model_path, repo)
  │   │
  │   └─ KreaGenerator.generate(**params)
  │       │
  │       ├─ ensure_on_gpu() → _build_pipeline()
  │       │   ├─ _init_blackwell(0) → BlackwellOptimizer
  │       │   ├─ load_krea2_native() → W8A8 transformer (GPU 0/1 split)
  │       │   │   ├─ rename_krea2_raw_to_diffusers() → key mapping
  │       │   │   ├─ safe_open() → read safetensors header
  │       │   │   ├─ _install() → W8A8 custom forward
  │       │   │   └─ bit-exact verification
  │       │   ├─ AutoencoderKLQwenImage.from_pretrained → GPU 1
  │       │   ├─ Qwen3VLModel.from_pretrained → GPU 1
  │       │   └─ Krea2Pipeline.from_config → GPU 0
  │       │
  │       ├─ encode_prompt на GPU1 → перенос на GPU0
  │       │
  │       └─ цикл генерации (по 1 изображению)
  │           ├─ pipe(**call) → PIL image
  │           ├─ w8a8_report() → статистика W8A8
  │           └─ saver.save_image() → синхронно (не CPU-пул)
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
- `model_type` = `"KREA2 TURBO"` (для отображения)
- `detector_type` = `"krea2"` (для model_detector)
- `generator_class` = `KreaGenerator`
- `default_steps` = `8`
- `default_cfg` = `0.0`

---

## 2. Инициализация: `KreaGenerator.__init__()`

**Путь:** `krea_generator.py:30`

```python
def __init__(self, app_config):
    self.app_config = app_config
    self.cfg = app_config.raw_config
    self._pipe = None
    self._loaded = False
    self._parked = False              # ← отличия от FLUX 2: park/restore
    self._device_0 = "cuda:0"
    self._device_1 = "cuda:1"
    self._blackwell = None

    self._models_dir = Path(self.cfg["model"]["models_dir"])
    self._model_filename = self.cfg["model"]["model_filename"]
    self.model_path = self._models_dir / self._model_filename

    # Определение turbo/raw по metadata чекпойнта
    flag = None
    try:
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

    # Резолв репо: локальная папка > HF
    _name = "Krea-2-Turbo-Diffusers" if self._is_turbo else "Krea-2-Base-Diffusers"
    self._repo = f"CalamitousFelicitousness/{_name}"
    for _cand in (components_dir.parent / _name, components_dir / _name, ...):
        if (_cand / "model_index.json").exists():
            self._repo = str(_cand)
            break

    configure(self.cfg.get("performance", {}), str(self._models_dir))
```

**Передаёт дальше:** `self.model_path`, `self._repo`, `self._is_turbo` → `_build_pipeline()`

---

## 3. Сборка пайплайна: `KreaGenerator._build_pipeline()`

**Путь:** `krea_generator.py:88`

```python
def _build_pipeline(self):
    if self._loaded:
        return self._pipe

    gc.collect(); torch.cuda.empty_cache()
    self._init_blackwell(0)

    # --- GPU 0/1: transformer (нативный FP8 W8A8) ---
    k_cfg = Krea2Transformer2DModel.load_config(
        self._repo, subfolder="transformer")
    mc = self.cfg.get("model", {})
    transformer, rep = load_krea2_native(
        self.model_path, k_cfg, dev0=self._device_0, dev1=self._device_1,
        w8a8=bool(mc.get("w8a8", True)),
        blocks_on_gpu1=int(mc.get("blocks_on_gpu1", 0)))
    success(f"Transformer: {rep['storage_gib']} GiB fp8 | W8A8={rep['w8a8']}")

    # --- GPU 1: Qwen-Image VAE (декод латентов) ---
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

    # --- GPU 1: Qwen3-VL-4B (BF16 ~8 ГБ влезает) ---
    text_encoder = Qwen3VLModel.from_pretrained(
        self._repo, subfolder="text_encoder", torch_dtype=torch.bfloat16,
        local_files_only=True).to(self._device_1)
    tokenizer = AutoTokenizer.from_pretrained(
        self._repo, subfolder="tokenizer", local_files_only=True,
        fix_mistral_regex=True)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        self._repo, subfolder="scheduler", local_files_only=True)

    # --- Сборка пайплайна ---
    pipe = Krea2Pipeline(
        scheduler=scheduler, vae=vae, text_encoder=text_encoder,
        tokenizer=tokenizer, transformer=transformer, is_distilled=self._is_turbo)

    # 2-GPU routing: TE на GPU1, результат на GPU0
    class _K2_2GPU(Krea2Pipeline):
        @property
        def _execution_device(self):
            return torch.device("cuda:0")

        def get_text_hidden_states(self, prompt, max_sequence_length, device):
            pe, pm = super().get_text_hidden_states(
                prompt, max_sequence_length, torch.device("cuda:1"))
            return pe.to("cuda:0"), pm.to("cuda:0")
    pipe.__class__ = _K2_2GPU

    self._loaded = True
    return pipe
```

**GPU раскладка:**
| Компонент | GPU | Память |
|-----------|-----|--------|
| Transformer (FP8 W8A8) | 0/1 split | ~10 GB |
| VAE (Qwen-Image, BF16) | 1 | ~2 GB |
| Qwen3-VL-4B TE (BF16) | 1 | ~8 GB |
| **Итого** | | **~20 GB** |

---

## 4. W8A8 загрузка: `krea2_fp8_native.py::load_krea2_native()`

**Путь:** `krea2_fp8_native.py:110`

```python
def load_krea2_native(model_path, cfg, dev0="cuda:0", dev1="cuda:1",
                      w8a8=True, blocks_on_gpu1=0, verify=12):
    # 1. Проверка VRAM
    need = sum(math.prod(v["shape"]) * BYTES[v["dtype"]] for k, v in hdr.items())
    free, _ = torch.cuda.mem_get_info(dev0)
    assert need + 0.3*1024**3 < free

    # 2. Прогрев FP8-кернелов
    a = torch.zeros(64, 64, device=dev0, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    torch._scaled_mm(a, a.t(), scale_a=s, scale_b=s, out_dtype=torch.bfloat16)
    del a; torch.cuda.empty_cache()

    # 3. Создание модели на meta
    with torch.device("meta"):
        net = Krea2Transformer2DModel.from_config(cfg)

    # 4. Разметка GPU 0/1
    cut = len(net.transformer_blocks) - max(0, int(blocks_on_gpu1))
    def dev_of(k):
        m = re.match(r"transformer_blocks\.(\d+)\.", k)
        return dev1 if (m and int(m.group(1)) >= cut) else dev0

    # 5. Загрузка весов из safetensors
    with safe_open(str(model_path), framework="pt") as f:
        raw = list(f.keys())
        km = rename_krea2_raw_to_diffusers({k: k for k in raw})
        for key in exp:
            t = f.get_tensor(km[key])
            # ... reshape, scale, assign ...
            if is_low and type(parent) is torch.nn.Linear:
                _assign(net, key, t.to(d))
                _install(parent, scale.to(d), w8a8)  # ← W8A8 custom forward

    # 6. Bit-exact verification
    for key in lowk[::max(1, len(lowk) // verify)][:verify]:
        disk = f.get_tensor(km[key])
        live = net.state_dict()[key].detach().cpu()
        assert torch.equal(live.view(torch.uint8), disk.view(torch.uint8))

    # 7. F32/F16 → BF16 приводка
    for m in net.modules():
        for nm, p in list(m.named_parameters(recurse=False)):
            if p.dtype in (torch.float32, torch.float16, torch.float64):
                p.data = p.data.to(torch.bfloat16)

    net.eval().requires_grad_(False)
    return net, rep
```

**`_install()` — W8A8 custom forward:**

```python
def _install(m, scale, w8a8):
    m.register_buffer("_k2_scale", scale)
    m._k2_w8a8 = bool(w8a8) and scale is not None and scale.numel() == 1

    def fwd(x):
        w, sc = m.weight, m._k2_scale
        dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

        if m._k2_w8a8 and w.dtype == torch.float8_e4m3fn and x.is_cuda:
            try:
                x2 = x.reshape(-1, w.shape[1])
                sa = (x2.abs().amax().float() / MAX8).clamp_min(1e-12).reshape(1)
                x8 = (x2 * (1.0 / sa).to(x2.dtype)).clamp(-MAX8, MAX8).to(torch.float8_e4m3fn)
                y = torch._scaled_mm(x8, w.t(), scale_a=sa, scale_b=sc.reshape(1),
                                     out_dtype=dt).reshape(*x.shape[:-1], w.shape[0])
                return y if m.bias is None else y + m.bias.to(dt)
            except Exception as e:
                m._k2_w8a8 = False
                if not getattr(m, "_k2_err_logged", False):
                    m._k2_err_logged = True
                    print(f"[w8a8 FAIL] {type(e).__name__}: {e}")

        # Fallback: честный путь
        wq = w.to(dt)
        if sc is not None: wq = wq * sc.to(dt)
        b = m.bias
        return F.linear(x, wq, b.to(dt) if b is not None else None)

    m.forward = fwd
```

---

## 5. Генерация: `KreaGenerator.generate()`

**Путь:** `krea_generator.py:156`

```python
def generate(self, prompt, negative_prompt="", width=1024, height=1024, num_steps=8,
             guidance_scale=0.0, num_images=1, seed=None, model_name="KREA2", **kwargs):
    pipe = self.ensure_on_gpu()

    saver = ImageSaver(
        output_dir=Path(self.app_config.get_output_dir()),
        fmt=self.app_config.get_output_format(),
        quality=self.app_config.get_output_quality(),
    )
    generated = []

    for i in range(num_images):  # ← по 1 изображению (нет батча)
        current_seed = seed + i if seed is not None else random.SystemRandom().randint(...)
        section(f"IMAGE {i+1}/{num_images}", "🖼️")

        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()

        with torch.inference_mode():
            gen = torch.Generator(device=self._device_0).manual_seed(current_seed)

            # Пред-кодирование на GPU1 → перенос на GPU0
            pe, pm = pipe.encode_prompt(prompt, device=torch.device(self._device_1))
            pe, pm = pe.to(self._device_0), pm.to(self._device_0)

            npe = npm = None
            if guidance_scale > 0 and negative_prompt:
                npe, npm = pipe.encode_prompt(negative_prompt, device=torch.device(self._device_1))
                npe, npm = npe.to(self._device_0), npm.to(self._device_0)

            result = pipe(
                prompt=None, prompt_embeds=pe, prompt_embeds_mask=pm,
                negative_prompt_embeds=npe, negative_prompt_embeds_mask=npm,
                width=width, height=height, num_inference_steps=num_steps,
                guidance_scale=guidance_scale, generator=gen, output_type="pil")

        # W8A8 статистика после каждого изображения
        from krea2_fp8_native import w8a8_report
        print("[w8a8]", w8a8_report(self._pipe.transformer))

        t1.record(); torch.cuda.synchronize()
        elapsed = t0.elapsed_time(t1) / 1000.0

        # Сохранение синхронно (не CPU-пул)
        image = result.images[0]
        output_path = saver.save_image(
            image=image, prompt=prompt, negative_prompt=negative_prompt or "",
            model_name=model_name, num_steps=num_steps, guidance_scale=guidance_scale,
            seed=current_seed, width=width, height=height,
            sampler_name="euler (flow-match)", is_sdxl=False)
        generated.append(str(output_path))
        success(f"{elapsed:.1f}s -> {output_path}")

        # Auto-view (опционально)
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
                })
            except Exception as e:
                warning(f"viewer: {e}")

    return generated
```

---

## 6. Park/Restore: управление памятью

**Путь:** `krea_generator.py:210`

```python
def ensure_on_gpu(self):
    if self._pipe is None:
        self._pipe = self._build_pipeline()
        self._parked = False
    elif self._parked:
        restore_devices(self._pipe.transformer)  # ← из krea2_fp8_native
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
```

**Зачем:** Krea2 не помещается в 16GB на одном GPU. Park/restore позволяет переносить модель в RAM и обратно.

---

## 7. W8A8 отчёт: `krea2_fp8_native.py::w8a8_report()`

**Путь:** `krea2_fp8_native.py:210`

```python
def w8a8_report(net):
    mods = [(n, m) for n, m in net.named_modules() if hasattr(m, "_k2_w8a8")]
    errs = [(n, m._k2_w8a8_err) for n, m in mods if getattr(m, "_k2_w8a8_err", None)]
    return {
        "installed": len(mods),
        "alive": sum(bool(getattr(m, "_k2_w8a8", False)) for _, m in mods),
        "fallen": len(errs),
        "first_err": errs[0] if errs else None
    }
```

**Вызов:** после каждого изображения в `generate()`.

---

## Ключевые точки

| # | Модуль | Функция | Что делает |
|---|--------|---------|-----------|
| 1 | `main_menu.py` | `run_model_single()` | Точка входа: выбор модели, конфига, кэш-генератор |
| 2 | `krea_generator.py` | `KreaGenerator.__init__()` | Резолв пути, variant (turbo/raw) по metadata |
| 3 | `krea_generator.py` | `KreaGenerator._build_pipeline()` | Загрузка 2x GPU: Transformer split на GPU0/1, VAE+TE на GPU1 |
| 4 | `krea2_fp8_native.py` | `load_krea2_native()` | W8A8 загрузка из safetensors, key mapping, bit-exact verify |
| 5 | `krea2_fp8_native.py` | `_install()` | W8A8 custom forward: `torch._scaled_mm` с fallback |
| 6 | `krea_generator.py` | `KreaGenerator.generate()` | Цикл генерации (по 1), encode на GPU1→GPU0, w8a8_report |
| 7 | `krea_generator.py` | `KreaGenerator.ensure_on_gpu()` | Логика park/restore |
| 8 | `saves.py` | `ImageSaver.save_image()` | Сохранение PNG/JPEG/WEBP с metadata |

---

## Импортная цепочка

```
krea_generator.py
  ├─ from colors import section, info, warning, success, error
  ├─ from blackwell_optimizer import BlackwellOptimizer
  ├─ from cpu_workers import configure
  ├─ from krea2_fp8_native import load_krea2_native, rename_krea2_raw_to_diffusers
  │
  ├─ from diffusers import Krea2Pipeline, Krea2Transformer2DModel
  ├─ from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler
  ├─ from transformers import Qwen3VLModel, AutoTokenizer
  │
  ├─ from saves import ImageSaver (локально в generate())
  ├─ from krea2_fp8_native import w8a8_report (локально в generate())
  └─ from image_viewer import notify (опционально, локально в generate())
```

---

## Передача данных

| Шаг | Откуда | Куда | Что передаётся | Тип |
|-----|--------|------|---------------|-----|
| 1 | main_menu | KreaGenerator | app_config | AppConfig |
| 2 | KreaGenerator.__init__ | _build_pipeline | model_path, _repo, _is_turbo | Path, str, bool |
| 3 | _build_pipeline | load_krea2_native | model_path, k_cfg, dev0, dev1, w8a8 | Path, dict, str, str, bool |
| 4 | load_krea2_native | _install | scale, w8a8 | Tensor, bool |
| 5 | generate | _get_embeds | pipe, prompt | Pipeline, str |
| 6 | generate | pipe | **call (kwargs)** | dict |
| 7 | generate | w8a8_report | self._pipe.transformer | Module |
| 8 | generate | saver.save_image | image, metadata | PIL.Image, str, int, ... |

---

## Зависимости

| Модуль | Зачем | Кто вызывает |
|--------|-------|-------------|
| `krea2_fp8_native.py` | W8A8 загрузка, custom forward, report | `_build_pipeline()`, `generate()` |
| `blackwell_optimizer.py` | Оптимизация VRAM для 16GB Blackwell | `_init_blackwell(0)` |
| `cpu_workers.py` | CPU-пул для PNG-сжатия | `configure()` |
| `model_cache.py` | Кэш генератора между запусками | `main_menu.py::run_model_single()` |
| `session_store.py` | Сохранение параметров сессии | `main_menu.py::run_model_single()` |
| `saves.py` | ImageSaver — сохранение с metadata | `generate()` |
| `image_viewer.py` | Опциональное уведомление о сохранении | `generate()` (auto_view) |

---

## Отличия от FLUX 2

| Параметр | FLUX 2 | Krea2 |
|----------|--------|-------|
| **Steps** | 20 (base) / 8 (distilled) | 8 (turbo) / 28 (raw) |
| **CFG** | 3.5 (base) / 1.0 (distilled) | 0.0 (turbo) / 4.5 (raw) |
| **Resolution** | 832×1216 | 1024×1024 |
| **Transformer** | `Flux2Transformer2DModel` | `Krea2Transformer2DModel` |
| **Загрузка** | `from_config` + `load_state_dict(assign=True)` | `load_krea2_native()` (W8A8) |
| **FP8** | `enable_layerwise_casting(fp8→bf16)` | W8A8 native (`torch._scaled_mm`) |
| **VAE** | `AutoencoderKLFlux2` | `AutoencoderKLQwenImage` |
| **TE** | `Qwen3ForCausalLM` (NF4) | `Qwen3VLModel` (BF16) |
| **GPU раскладка** | GPU 0: Transformer+VAE, GPU 1: TE | GPU 0/1: Transformer split, GPU 1: VAE+TE |
| **Батч** | Да (perf.batch_size) | Нет (по 1 изображению) |
| **Save** | CPU-пул (`get_save_pool().submit`) | Синхронно |
| **Park/Restore** | Нет | Да (`park_to_ram()`) |
| **Embed cache** | Да (LRU, 16 записей) | Нет |
| **Auto-view** | Нет | Да (`image_viewer.notify`) |
| **W8A8 report** | Нет | Да (после каждого изображения) |

---

## Точки разветвления

### 1. Turbo vs Raw
```python
if self._is_turbo:
    # turbo: 8 steps, CFG=0.0, mu=1.15
    variant = "turbo"
else:
    # raw: 28 steps, CFG=4.5
    variant = "raw"
```

### 2. Negative prompt (только при CFG > 0)
```python
if guidance_scale > 0 and negative_prompt:
    npe, npm = pipe.encode_prompt(negative_prompt, device=torch.device(self._device_1))
    npe, npm = npe.to(self._device_0), npm.to(self._device_0)
```

### 3. Auto-view (опционально)
```python
if self.cfg.get("output", {}).get("auto_view", True):
    try:
        from image_viewer import notify as viewer_notify
        viewer_notify({...})
    except Exception as e:
        warning(f"viewer: {e}")
```

---

## Цикл жизни генератора

```
main_menu.py::run_model_single()
  │
  ├─ model_cache.get(KreaGenerator, ...)
  │   ├─ Если в кэше → вернуть существующий
  │   └─ Если нет → создать новый → сохранить в кэш
  │
  └─ gen.generate(**params)
      │
      ├─ ensure_on_gpu()
      │   ├─ Если _pipe is None → _build_pipeline()
      │   ├─ Если _parked → restore_devices() + GPU restore
      │   └─ Если уже загружен → вернуть self._pipe
      │
      └─ Цикл генерации (num_images)
          ├─ encode_prompt на GPU1 → GPU0
          ├─ pipe(**call)
          ├─ w8a8_report()
          └─ saver.save_image() (синхронно)
```

**Кэш живёт** между вызовами `generate()` (пока не `clear_model_cache()`). Модель не грузится заново.

**Park/Restore:** если VRAM заканчивается, `park_to_ram()` переносит Transformer+VAE в RAM. Следующий `ensure_on_gpu()` восстановит.
