# Нитка 3: Генерация Krea2 Turbo

## Схематично

```
main_menu.py::run_model_single()  (main_menu.py:395)
  │
  ├─ scan_models_for_menu() → фильтр по model_type == "krea2"
  ├─ select_item() → выбор модели
  ├─ probe_one() → pre-flight verdict (model_test.py)
  ├─ configs_for_model() → выбор конфига
  ├─ load_config() → правка model_dir/model_filename/variant → запись конфига
  ├─ AppConfig(config_path)
  ├─ repo_for(detector_type, variant_name)
  ├─ resolve() → params + source (session > config > preset)
  ├─ model_cache.get(KreaGenerator, app_config, model_path, repo)
  │
  └─ KreaGenerator.generate(**params)
      │
      ├─ ensure_on_gpu() → _build_pipeline()  (krea_generator.py:86)
      │   ├─ _init_blackwell(0)
      │   ├─ load_krea2_native() → FP8/W8A8 transformer (GPU 0; часть блоков на GPU1
      │   │   при model.blocks_on_gpu1 > 0)
      │   │   ├─ rename_krea2_raw_to_diffusers() → карта ключей
      │   │   ├─ safe_open() → чтение весов из single-file
      │   │   ├─ _install() → W8A8 custom forward (_scaled_mm) или plain-путь
      │   │   ├─ bit-exact verification (выборка весов)
      │   │   └─ _tag() → forward pre-hook возврата на исходное устройство
      │   ├─ AutoencoderKLQwenImage → GPU 1 (decode на GPU1, sample → GPU0)
      │   ├─ Qwen3VLModel + AutoTokenizer → GPU 1
      │   ├─ FlowMatchEulerDiscreteScheduler из репо
      │   └─ Krea2Pipeline(...) + подмена класса на _K2_2GPU
      │
      ├─ цикл генерации (по 1 изображению)
      │   ├─ encode_prompt на GPU1 → перенос эмбеддингов на GPU0
      │   ├─ pipe(prompt_embeds=..., ...) → PIL image
      │   ├─ w8a8_report() → статистика W8A8
      │   ├─ saver.save_image() → синхронно (не CPU-пул)
      │   └─ auto_view → image_viewer.notify() (если включено)
      │
      └─ return generated_paths
```

---

## 1. Вход: `main_menu.py::run_model_single()`

**Путь:** `main_menu.py:395`

Для Krea2 вызывается как `run_model_single("KREA2 TURBO", "krea2", KreaGenerator, 8, 0.0)`.

1. `scan_models_for_menu(str(SESSION_MODEL_DIR))` → отбор `model_type == "krea2"`.
2. `select_item()` → выбор модели.
3. `probe_one(model_path)` — pre-flight отчёт.
4. `configs_for_model(model_path, "krea2")` — связанные по `model_filename`, иначе по `model_type == "krea2"`.
5. Если конфига нет — создаётся шаблон `make_config()` (вариант, пресет, `output_dir = "S:/test/output"`).
6. `load_config(config_path)`; в конфиг подставляются `model.models_dir`, `model.model_filename`, `model_type = "krea2"`, `variant = resolve_variant(...)`; конфиг перезаписывается.
7. `AppConfig(config_path)`; `repo = repo_for("krea2", variant_name)`; `resolve("krea2", model_path.name, cfg_gen, session, explicit=variant_name)` → `params, src` (session > config > preset).
8. `model_cache.get(KreaGenerator, app_config, model_path, repo)`.
9. Цикл: `gen.generate(**params, model_name="KREA2 TURBO")` → `session_store.save(...)`; после генерации — Enter/e/r/k/w/0.

---

## 2. Инициализация: `KreaGenerator.__init__()`

**Путь:** `krea_generator.py:27`

```python
class KreaGenerator:
    REPO_TURBO = "CalamitousFelicitousness/Krea-2-Turbo-Diffusers"
    REPO_RAW   = "CalamitousFelicitousness/Krea-2-Base-Diffusers"

    def __init__(self, app_config):
        self.app_config = app_config
        self.cfg = app_config.raw_config
        self._pipe = None
        self._loaded = False
        self._parked = False              # park/restore для VRAM
        self._device_0 = "cuda:0"
        self._device_1 = "cuda:1"

        self._models_dir = Path(self.cfg.get("model", {}).get("models_dir", "S:/test/models/checkpoints"))
        configure(self.cfg.get("performance", {}), str(self._models_dir))
        self._model_filename = self.cfg.get("model", {}).get("model_filename", "krea2_turbo_fp8_scaled.safetensors")
        self.model_path = self._models_dir / self._model_filename

        # variant: config → metadata → default(turbo)
        components_dir = Path(self.cfg.get("model", {}).get("components_dir", "S:/test/models"))
        v = self.cfg.get("model", {}).get("variant", "")
        flag = metadata.get("krea2_is_distilled") or metadata.get("is_distilled")  # через safe_open
        if v == "turbo":
            self._is_turbo, src = True, "config"
        elif flag is not None:
            self._is_turbo, src = str(flag).lower() != "false", "metadata"
        else:
            self._is_turbo, src = True, "default(turbo)"

        _name = "Krea-2-Turbo-Diffusers" if self._is_turbo else "Krea-2-Base-Diffusers"
        self._repo = f"CalamitousFelicitousness/{_name}"
        for _cand in (components_dir.parent / _name,      # S:\test\models\Krea-2-...
                      components_dir / _name,
                      self._models_dir.parent / _name):
            if (_cand / "model_index.json").exists() or (_cand / "transformer" / "config.json").exists():
                self._repo = str(_cand)                    # локальная папка приоритетнее HF
                break
```

- Трансформер всегда берётся из локального single-file `.safetensors` (`self.model_path`).
- Компоненты (VAE, TE, tokenizer, scheduler) — из `self._repo` (локальная папка или HF-кэш; загрузка с `local_files_only=True`).
- `variant`: `turbo` (по умолчанию и при `variant == "turbo"` в конфиге) или base/RAW (если metadata `is_distilled=false`).

---

## 3. Сборка пайплайна: `KreaGenerator._build_pipeline()`

**Путь:** `krea_generator.py:86`

```python
def _build_pipeline(self):
    from diffusers import (Krea2Pipeline, Krea2Transformer2DModel,
                           AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler)
    from transformers import Qwen3VLModel, AutoTokenizer

    gc.collect(); torch.cuda.empty_cache()
    self._init_blackwell(0)
    # проверка существования self.model_path

    # 1. Transformer из single-file: нативный FP8 W8A8
    k_cfg = Krea2Transformer2DModel.load_config(self._repo, subfolder="transformer")
    mc = self.cfg.get("model", {})
    transformer, rep = load_krea2_native(
        self.model_path, k_cfg, dev0=self._device_0, dev1=self._device_1,
        w8a8=get_krea_w8a8(self.cfg),
        blocks_on_gpu1=int(mc.get("blocks_on_gpu1", 0)))

    # 2. Qwen-Image VAE → GPU 1, decode возвращает sample на GPU0
    vae = AutoencoderKLQwenImage.from_pretrained(
        self._repo, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True)
    vae = vae.to(self._device_1)
    vae.enable_slicing(); vae.enable_tiling()
    _dec = vae.decode
    def _decode(z, *a, **kw):
        out = _dec(z.to(self._device_1), *a, **kw)
        if hasattr(out, "sample"):
            out.sample = out.sample.to(self._device_0)
        return out
    vae.decode = _decode

    # 3. TE Qwen3-VL-4B + tokenizer + scheduler → GPU 1
    text_encoder = Qwen3VLModel.from_pretrained(
        self._repo, subfolder="text_encoder", torch_dtype=torch.bfloat16,
        local_files_only=True).to(self._device_1)
    tokenizer = AutoTokenizer.from_pretrained(
        self._repo, subfolder="tokenizer", local_files_only=True, fix_mistral_regex=True)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        self._repo, subfolder="scheduler", local_files_only=True)

    # 4. Сборка пайплайна
    pipe = Krea2Pipeline(
        scheduler=scheduler, vae=vae, text_encoder=text_encoder,
        tokenizer=tokenizer, transformer=transformer, is_distilled=self._is_turbo)

    # 5. 2-GPU routing: главное устройство cuda:0, TE на cuda:1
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

### GPU-раскладка

| Компонент | GPU | Примечание |
|-----------|-----|-----------|
| `Krea2Transformer2DModel` (FP8/W8A8) | 0 (по умолчанию все блоки) | `model.blocks_on_gpu1 = N` переносит последние N `transformer_blocks` на GPU 1 |
| `AutoencoderKLQwenImage` (VAE, BF16) | 1 | decode на GPU 1, `sample` возвращается на GPU 0 |
| `Qwen3VLModel` (TE, BF16) | 1 | `get_text_hidden_states` уходит на cuda:1, результат — на cuda:0 |
| tokenizer / scheduler | CPU | загружаются из репо |

> VAE и TE вынесены на GPU 1 для экономии VRAM GPU 0. На GPU 0 остаются только веса DiT (и активации): при VAE на GPU 0 трансформер + VAE не умещались в 16 ГБ — возникал OOM. Изображения до **3.63 Мп** помещаются впритык к 16 ГБ; Web-UI (`ui_simple.py`) блокирует генерацию свыше общего лимита `MAX_MP` (3.63 Мп, `config_defaults`, для всех моделей), консольное меню при >1.5 Мп только предупреждает о риске OOM на декоде.

### `max_sequence_length`

`KreaGenerator.__init__` читает лимит через `config_defaults.get_max_seq(cfg, "krea2")` и передаёт его в оба вызова `pipe.encode_prompt(..., max_sequence_length=self._max_seq)` — для основного и негативного промпта.

- Дефолт: `DEFAULT_MAX_SEQ_KREA2 = 512` (родной лимит `Krea2Pipeline.encode_prompt`).
- Значение `2048` в конфиге технически допустимо, но TE начинает обрабатывать 2048 токенов: на 896×1280 / 8 шагов замер дал **37.4 с** против **25.8 с** при 512.
- Поэтому в конфигах Krea2 стоит `512`; для FLUX2 остаётся `DEFAULT_MAX_SEQ_FLUX2 = 2048`.

---

## 4. W8A8 загрузка: `krea2_fp8_native.py::load_krea2_native()`

**Путь:** `krea2_fp8_native.py:129`

```python
def load_krea2_native(model_path, cfg, dev0="cuda:0", dev1="cuda:1",
                      w8a8=True, blocks_on_gpu1=0, verify=12):
    p = Path(model_path)
    hdr = _header(p)                         # заголовок safetensors из первых 8 байт + JSON

    # 1. Проверка свободной VRAM под веса (+ запас 0.3 GiB)
    need = sum(math.prod(v["shape"]) * BYTES.get(v["dtype"], 2)
               for k, v in hdr.items()
               if k != "__metadata__" and not k.endswith(W_SCALE + A_SCALE))
    free, _ = torch.cuda.mem_get_info(dev0)
    if need + 0.3 * 1024**3 > free:
        raise RuntimeError(...)

    # 2. Прогрев FP8-кернелов (scaled_mm 64x64)
    a = torch.zeros(64, 64, device=dev0, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    s = torch.ones(1, device=dev0)
    torch._scaled_mm(a, a.t(), scale_a=s, scale_b=s, out_dtype=torch.bfloat16)

    # 3. Модель на meta
    with torch.device("meta"):
        net = Krea2Transformer2DModel.from_config(cfg)
    exp = dict(net.state_dict())

    # 4. Разметка GPU 0/1: последние blocks_on_gpu1 блоков → dev1
    cut = len(net.transformer_blocks) - max(0, int(blocks_on_gpu1))
    def dev_of(k):
        m = re.match(r"transformer_blocks\.(\d+)\.", k)
        return dev1 if (m and int(m.group(1)) >= cut) else dev0

    # 5. Загрузка весов из single-file
    with safe_open(str(p), framework="pt") as f:
        raw = list(f.keys())
        km = rename_krea2_raw_to_diffusers({k: k for k in raw})
        missing = [k for k in exp if k not in km]
        if missing:
            raise RuntimeError(f"нет {len(missing)}/{len(exp)} ключей; первые: {missing[:8]}")
        for key in exp:
            old = km[key]
            t = f.get_tensor(old)
            # reshape, если форма отличается, но число элементов совпадает
            scale = ...   # поиск по old-ключу: .weight_scale / .scale_weight
            #  scale: scalar → (), по строкам → [N, 1, ...], либо по форме веса
            if t.dtype in LOW and key.endswith(".weight") and type(parent) is nn.Linear:
                _assign(net, key, t.to(dev))
                _install(parent, scale.to(dev) if scale is not None else None, w8a8)
            elif t.dtype in LOW:     # не-Linear или не-weight: деквант в BF16
                t = (t.float() * (scale if scale is not None else 1.0)).to(torch.bfloat16)
                _assign(net, key, t.to(dev))
            else:
                _assign(net, key, t.to(dev))

    # 6. Bit-exact verification: выборка до verify FP8-весов (не декванченных) сравнивается
    #    с диском побайтово (uint8): assert torch.equal(...)

    # 7. F32/F16/F64 параметры → BF16
    #    assert — нет параметров/буферов на meta
    # 8. _tag(блоки) и _tag(остальные дети) → _k2_device + forward pre-hook,
    #    возвращающий входы модуля на его устройство
    net.eval().requires_grad_(False)
    rep["storage_gib"] = ...
    return net, rep
```

- `LOW = FP8 (e4m3fn, e5m2) + int8`; веса FP8/int8 без скейла и не-Linear деквантируются в BF16 и учитываются в `rep["nonweight_fp8"]`.
- `rename_krea2_raw_to_diffusers()`: `first.` → `img_in.`, `tmlp.0./2.` → `time_embed.linear_1/2.`, `tproj.1.` → `time_mod_proj.`, `txtmlp.*` → `txt_in.*`, `last.linear.` → `final_layer.linear.`, `last.norm.` → `final_layer.norm.`, `last.modulation.lin` → `final_layer.scale_shift_table`, `txtfusion.` → `text_fusion.`; `blocks.N.` → `transformer_blocks.N.`, `attn.wq/wk/wv/wo/gate` → `attn.to_q/to_k/to_v/to_out.0/to_gate`, `mlp.*` → `ff.*`, `prenorm.scale/postnorm.scale` → `norm1.weight/norm2.weight`, `qknorm.*.scale` → `norm_q/norm_k.weight`, `mod.lin` → `scale_shift_table`; нормы `*.scale` → `*.weight`.
- `rep`: `scaled`, `naked`, `plain`, `reshaped`, `w8a8`, `bitexact`, `cast_to_bf16`, `storage_gib`, а также `nonweight_fp8` / `naked_nonweight` при наличии.

### `_install()` — W8A8 custom forward

**Путь:** `krea2_fp8_native.py:72`

```python
def _install(m, scale, w8a8):
    m.register_buffer("_k2_scale", scale)
    m._k2_w8a8 = bool(w8a8) and scale is not None and scale.numel() == 1

    if not m._k2_w8a8:                     # w8a8=False или скейл не скаляр → plain-путь
        def fwd_plain(x):
            dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
            wq = m.weight.to(dt)
            if m._k2_scale is not None:
                wq = wq * m._k2_scale.to(dt)
            b = m.bias
            return F.linear(x, wq, b.to(dt) if b is not None else None)
        m.forward = fwd_plain
        return

    def fwd(x):
        w, sc = m.weight, m._k2_scale
        dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        if m._k2_w8a8 and w.dtype == torch.float8_e4m3fn and x.is_cuda:
            try:
                x2 = x.reshape(-1, w.shape[1])
                if not x2.is_contiguous():
                    x2 = x2.contiguous()
                sa = (x2.abs().amax().float() / MAX8).clamp_min(1e-12).reshape(1)
                x8 = (x2 * (1.0 / sa).to(x2.dtype)).clamp(-MAX8, MAX8).to(torch.float8_e4m3fn)
                y = torch._scaled_mm(x8, w.t(), scale_a=sa, scale_b=sc.reshape(1),
                                     out_dtype=dt).reshape(*x.shape[:-1], w.shape[0])
                return y if m.bias is None else y + m.bias.to(dt)
            except Exception as e:
                m._k2_w8a8 = False
                m._k2_w8a8_err = f"{type(e).__name__}: {e}"
                if not getattr(m, "_k2_err_logged", False):
                    m._k2_err_logged = True
                    print(f"[w8a8 FAIL] {type(e).__name__}: {e}")
        # Fallback: деквант веса в dt и F.linear
        wq = w.to(dt)
        if sc is not None:
            wq = wq * sc.to(dt)
        b = m.bias
        return F.linear(x, wq, b.to(dt) if b is not None else None)

    m.forward = fwd
```

- При ошибке `_scaled_mm` модуль один раз логирует `[w8a8 FAIL]`, переводит `_k2_w8a8 = False` и дальше идёт plain-путём (ошибка хранится в `_k2_w8a8_err`).
- При `w8a8=False` вызывается `fwd_plain` без try/except на каждом вызове.

### `_tag()` / `restore_devices()`

- `_tag(m)` запоминает `m._k2_device` (устройство первого параметра) и вешает `forward_pre_hook`, который переносит входные тензоры на это устройство — так блоки на GPU0/GPU1 работают без ручного переноса между слоями.
- `restore_devices(net)` возвращает каждый модуль с `_k2_device` на его исходное устройство (используется после `park_to_ram()`).

### `w8a8_report()`

**Путь:** `krea2_fp8_native.py:236`

```python
def w8a8_report(net):
    mods = [(n, m) for n, m in net.named_modules() if hasattr(m, "_k2_w8a8")]
    errs = [(n, m._k2_w8a8_err) for n, m in mods if getattr(m, "_k2_w8a8_err", None)]
    return {"installed": len(mods),
            "alive": sum(bool(getattr(m, "_k2_w8a8", False)) for _, m in mods),
            "fallen": len(errs),
            "first_err": errs[0] if errs else None}
```

Вызывается после каждого изображения в `generate()`.

---

## 5. Генерация: `KreaGenerator.generate()`

**Путь:** `krea_generator.py:164`

```python
def generate(self, prompt, negative_prompt="", width=1024, height=1024, num_steps=8,
             guidance_scale=0.0, num_images=1, seed=None, model_name="KREA2", **kwargs):
    pipe = self.ensure_on_gpu()
    saver = ImageSaver(output_dir=Path(self.app_config.get_output_dir()),
                       fmt=self.app_config.get_output_format(),
                       quality=self.app_config.get_output_quality())

    for i in range(num_images):            # по 1 изображению (батча нет)
        current_seed = seed + i if seed is not None else random.SystemRandom().randint(10**15, 10**16 - 1)
        with torch.inference_mode():
            gen = torch.Generator(device="cuda:0").manual_seed(current_seed)
            # encode на GPU1 → перенос на GPU0
            pe, pm = pipe.encode_prompt(prompt, device=torch.device("cuda:1"))
            pe, pm = pe.to("cuda:0"), pm.to("cuda:0")
            npe = npm = None
            if guidance_scale > 0 and negative_prompt:        # Krea2: CFG при > 0
                npe, npm = pipe.encode_prompt(negative_prompt, device=torch.device("cuda:1"))
                npe, npm = npe.to("cuda:0"), npm.to("cuda:0")
            result = pipe(
                prompt=None, prompt_embeds=pe, prompt_embeds_mask=pm,
                negative_prompt_embeds=npe, negative_prompt_embeds_mask=npm,
                width=width, height=height, num_inference_steps=num_steps,
                guidance_scale=guidance_scale, generator=gen, output_type="pil")
        print("[w8a8]", w8a8_report(self._pipe.transformer))

        # тайминг CUDA-событиями, вывод VRAM по GPU
        output_path = saver.save_image(image=result.images[0], prompt=prompt, ...)   # синхронно
        generated.append(str(output_path))

        # auto_view: уведомление image_viewer.notify(...)
        #   dict: image, prompt, negative_prompt, model, variant, num_steps,
        #         guidance_scale, seed, width, height, sampler, schedule, elapsed,
        #         spool = <output_dir.parent>/_viewer
    return generated
```

- Генерация строго по одному изображению (`for i in range(num_images)`), без батча.
- Ограничение размера: в Web-UI (`ui_simple.py`) стороны округляются до кратного 64; если после округления вверх до 16 произведение сторон (в Мп) больше общего лимита `MAX_MP` (3.63 Мп из `config_defaults`, для всех моделей), генерация отклоняется. Консольное меню жёсткой блокировки не имеет — только предупреждение при >1.5 Мп.
- Эмбеддинги промпта (и негатива при `guidance_scale > 0`) считаются на GPU1 и переносятся на GPU0 **без каста в bf16** — см. `TODO_seed_stuck.md`.
- Сохранение синхронное (не через CPU-пул).
- `last_seeds` у `KreaGenerator` не заполняется (в отличие от `Flux2Generator`).
- `auto_view`: если в конфиге `output.auto_view` не задано или `True`, вызывается `image_viewer.notify(...)`; ошибки только логируются предупреждением.

---

## 6. Park/Restore: управление памятью

**Путь:** `krea_generator.py:236`

```python
def ensure_on_gpu(self):
    if self._pipe is None:
        self._pipe = self._build_pipeline()
        self._parked = False
    elif self._parked:
        restore_devices(self._pipe.transformer)    # из krea2_fp8_native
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

- `park_to_ram()` переносит трансформер и VAE на CPU; TE остаётся на GPU1.
- `ensure_on_gpu()` после park вызывает `restore_devices()` (возвращает модули с `_k2_device` на их GPU) и возвращает VAE на GPU1.

---

## Ключевые точки

| # | Модуль | Функция | Что делает |
|---|--------|---------|-----------|
| 1 | `main_menu.py` | `run_model_single()` (395) | Выбор модели/конфига, правка конфига, резолв params, кэш-генератор |
| 2 | `krea_generator.py` | `KreaGenerator.__init__()` (27) | Путь модели, variant (config → metadata → turbo), repo |
| 3 | `krea_generator.py` | `_build_pipeline()` (86) | Transformer W8A8 GPU0, VAE+TE GPU1, 2-GPU routing |
| 4 | `krea2_fp8_native.py` | `load_krea2_native()` (129) | Загрузка single-file → diffusers-модель, скейлы, bit-exact verify |
| 5 | `krea2_fp8_native.py` | `_install()` (72) | W8A8 custom forward (`torch._scaled_mm`) с fallback / plain-путь |
| 6 | `krea2_fp8_native.py` | `w8a8_report()` (236) | Статистика W8A8 (installed/alive/fallen/first_err) |
| 7 | `krea_generator.py` | `generate()` (164) | Цикл по 1, encode GPU1→GPU0, w8a8_report, синхронное сохранение |
| 8 | `krea_generator.py` | `ensure_on_gpu()` (236) / `park_to_ram()` (247) | Park/restore GPU↔RAM |
| 9 | `saves.py` | `ImageSaver.save_image()` (60) | Сохранение с metadata |
| 10 | `model_cache.py` | `get()` | Process-level кэш генератора |

---

## Импортная цепочка

```
krea_generator.py
  ├─ from colors import section, info, warning, success, error
  ├─ from blackwell_optimizer import BlackwellOptimizer
  ├─ from cpu_workers import configure
  ├─ from krea2_fp8_native import load_krea2_native, restore_devices
  ├─ from diffusers import Krea2Pipeline, Krea2Transformer2DModel
  ├─ from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler
  ├─ from transformers import Qwen3VLModel, AutoTokenizer
  ├─ from safetensors import safe_open                       (метаданные варианта)
  ├─ from saves import ImageSaver                            (локально в generate)
  ├─ from krea2_fp8_native import w8a8_report                (локально в generate)
  └─ from image_viewer import notify                         (опционально, локально в generate)
```

---

## Зависимости

| Модуль | Зачем | Кто вызывает |
|--------|-------|-------------|
| `krea2_fp8_native.py` | W8A8 загрузка, custom forward, report, restore_devices | `_build_pipeline()`, `generate()`, `ensure_on_gpu()` |
| `blackwell_optimizer.py` | Проверка FP8/BF16, очистка VRAM | `_init_blackwell(0)` |
| `cpu_workers.py` | Настройка CPU-пулов/потоков | `configure()` |
| `model_cache.py` | Кэш генератора между запусками | `main_menu.py::run_model_single()` |
| `session_store.py` | Сохранение параметров сессии | `main_menu.py::run_model_single()` |
| `saves.py` | ImageSaver — сохранение с metadata | `generate()` |
| `image_viewer.py` | Опциональное уведомление о сохранении | `generate()` (auto_view) |

---

## Отличия от FLUX 2

| Параметр | FLUX.2 Klein | Krea2 |
|----------|--------------|-------|
| **Пресеты `config_defaults`** | base: 32 шага / CFG 4.0 / 832×1152; distilled: 8 / 1.0 / 1024×1024 | 8 шагов / CFG 0.0 / 832×1216 |
| **Сигнатура `generate()`** | 832×1216, 20 шагов, CFG 3.5 | 1024×1024, 8 шагов, CFG 0.0 |
| **Transformer** | `Flux2Transformer2DModel` | `Krea2Transformer2DModel` |
| **Загрузка** | `from_config` + `flux2_fp8_native.load_transformer_fp8()` (native FP8) или layerwise fallback | `load_krea2_native()` из single-file (W8A8) |
| **FP8** | `FP8Linear` + `torch._scaled_mm` (native) / `enable_layerwise_casting` (fallback) | W8A8 custom forward (`torch._scaled_mm`), `w8a8=False` → plain |
| **VAE** | `AutoencoderKLFlux2`, GPU 1, `_decode_safe` (GPU1→GPU0→CPU) | `AutoencoderKLQwenImage`, GPU 1, decode → sample на GPU0 |
| **TE** | `Qwen3ForCausalLM` (NF4), GPU 1 | `Qwen3VLModel` (BF16), GPU 1 |
| **GPU-раскладка** | GPU0: Transformer; GPU1: VAE + TE | GPU0: Transformer (все блоки по умолчанию); GPU1: VAE + TE |
| **Батч** | Да (`performance.batch_size`) | Нет (по 1 изображению) |
| **Save** | CPU-пул (`get_save_pool().submit`) | Синхронно |
| **Park/Restore** | Нет | Да (`park_to_ram()` / `restore_devices()`) |
| **Embed cache** | Да (ключ `(prompt, max_seq)`, ≤16 записей) | Нет |
| **Auto-view** | Нет | Да (`image_viewer.notify`, `output.auto_view`) |
| **W8A8 report** | Нет | Да (после каждого изображения) |

---

## Точки разветвления

### 1. Turbo vs Base/RAW
```python
if v == "turbo":                       # config
    self._is_turbo = True
elif flag is not None:                 # metadata is_distilled
    self._is_turbo = str(flag).lower() != "false"
else:
    self._is_turbo = True              # default(turbo)
```
Имя репо: `Krea-2-Turbo-Diffusers` при `_is_turbo`, иначе `Krea-2-Base-Diffusers`.

### 2. W8A8 vs plain
```python
_install(parent, scale, w8a8)
# w8a8=True и скалярный скейл → torch._scaled_mm; при ошибке — fallback + _k2_w8a8=False
# w8a8=False → сразу fwd_plain
```
В `krea_generator.py` по умолчанию `w8a8=True` (берётся из `model.w8a8` в конфиге). W8A8 применяется не ко всем весам: в `_install()` его получают только линейные слои с подходящим скалярным scale (`scale.numel() == 1`); остальные слои и веса идут plain-путём. При `w8a8=False` все слои идут plain-путём, и генерация идёт дольше.

### 3. Negative prompt (только при CFG > 0)
```python
if guidance_scale > 0 and negative_prompt:
    npe, npm = pipe.encode_prompt(negative_prompt, device=torch.device(self._device_1))
    npe, npm = npe.to(self._device_0), npm.to(self._device_0)
```

### 4. Auto-view (опционально)
```python
if self.cfg.get("output", {}).get("auto_view", True):
    try:
        from image_viewer import notify as viewer_notify
        viewer_notify({..., "spool": str(Path(output_dir).parent / "_viewer")})
    except Exception as e:
        warning(f"viewer: {e}")
```

### 5. Деквант не-Linear FP8 весов при загрузке
```python
if not (is_low and key.endswith(".weight") and type(parent) is torch.nn.Linear):
    t = (t.float() * (scale if scale is not None else 1.0)).to(torch.bfloat16)
```

---

## Цикл жизни генератора

```
main_menu.py::run_model_single()
  │
  ├─ model_cache.get(KreaGenerator, ...)
  │   ├─ Если в кэше → ensure_on_gpu() → вернуть существующий
  │   └─ Если нет → evict_all() → создать новый → ensure_on_gpu() → сохранить в кэш
  │
  └─ gen.generate(**params)
      │
      ├─ ensure_on_gpu()
      │   ├─ Если _pipe is None → _build_pipeline()
      │   ├─ Если _parked → restore_devices() + VAE на GPU1
      │   └─ Иначе → вернуть self._pipe
      │
      └─ Цикл генерации (num_images)
          ├─ encode_prompt GPU1 → GPU0
          ├─ pipe(**call)
          ├─ w8a8_report()
          └─ saver.save_image() (синхронно)
```

**Кэш живёт** между вызовами `generate()`, пока не вызван `clear_model_cache()` / `evict_all()`.
**Park/Restore:** `park_to_ram()` переносит Transformer+VAE в RAM; следующий `ensure_on_gpu()` восстановит их на GPU.
