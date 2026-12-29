# Нитка 6: Конфиги — авто-создание и нормализация

## Схематично

```
main_menu.py::main()
  │
  ├─ set_models_dir(str(SESSION_MODEL_DIR))
  │   └─ global _models_dir = path
  │
  ├─ auto_create_configs_for_folder(str(SESSION_MODEL_DIR))
  │   │
  │   ├─ Для каждой модели в папке:
  │   │   ├─ detect_model_type(model_path) → flux2/krea2/other
  │   │   ├─ infer_variant(model_type, model_path, cfg) → base/distilled/turbo
  │   │   ├─ Если конфиг не существует:
  │   │   │   ├─ make_config(model_path, model_type) → шаблон
  │   │   │   └─ json.dump(cfg) → configs/{model_stem}_config.json
  │   │   └─ Если конфиг существует:
  │   │       ├─ apply_defaults(cfg, model_type, ...) → нормализация
  │   │       └─ json.dump(cfg) → обновление
  │   │
  │   └─ Возвращает список созданных/обновлённых конфигов
  │
  └─ run_model_single() → выбор конфига
      │
      ├─ configs_for_model(model_path, detector_type) → связанные + семейные
      ├─ load_config(config_path) → raw_config
      ├─ правка model.models_dir / model.model_filename / model_type / model.variant
      ├─ запись конфига
      ├─ AppConfig(config_path) → загрузка, нормализация
      └─ resolve(detector_type, model_path.name, cfg_gen, session, explicit=variant)
          └─ session > config > preset
```

---

## 1. Вход: `main_menu.py::main()`

**Путь:** `main_menu.py:597`

```python
def main():
    # ...
    get_session_path()
    set_models_dir(str(SESSION_MODEL_DIR))
    auto_create_configs_for_folder(str(SESSION_MODEL_DIR))
```

**`set_models_dir()` — `normalize_configs.py:23`:**
```python
def set_models_dir(path: str) -> None:
    global _models_dir
    _models_dir = path
    os.environ["SD_MODELS_DIR"] = path
```

**`auto_create_configs_for_folder()` — `normalize_configs.py:76`:**
```python
def auto_create_configs_for_folder(folder: str) -> list[Path]:
    from config_defaults import make_config, apply_defaults, is_converted
    from model_variant import infer_variant

    folder_path = Path(folder)
    if not folder_path.is_dir():
        return []
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    created_configs: list[Path] = []
    models = list(folder_path.glob("*.safetensors")) + list(folder_path.glob("*.ckpt"))

    for model_path in models:
        if is_converted(model_path.name):
            continue

        config_path = CONFIGS_DIR / f"{model_path.stem}_config.json"
        model_type = _detect_model_type(model_path)      # flux2 / krea2 / other

        if not config_path.exists():
            cfg = make_config(model_path, model_type)
            cfg["model"]["model_type"] = model_type
            # запись configs/{stem}_config.json
        else:
            # загрузка, сверка model_type и variant (infer_variant),
            # apply_defaults(...) → запись только при наличии изменений
```

- Пропускаются converted-имена (`is_converted`: подстрока `_bf16` или `_converted`).
- `_detect_model_type()` (`normalize_configs.py:33`) — по заголовку safetensors (`model_detector.detect_model_type`), имя файла не участвует; всё, что не `flux2`/`krea2`, становится `other`.
- `apply_defaults()` возвращает список изменений для лога; запись — только если список не пуст.

---

## 2. Выбор конфига: `main_menu.py::run_model_single()`

**Путь:** `main_menu.py:395` (блок выбора конфига — примерно строка 424)

```python
configs_dir = CONFIGS_DIR
configs = configs_for_model(model_path, detector_type)

if not configs:
    from config_defaults import make_config
    default_cfg_path = configs_dir / f"{model_path.stem}_config.json"
    default_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    template = make_config(model_path, detector_type)
    template["model"].update({"model_type": detector_type, "variant": ""})
    template["model"]["variant"] = resolve_variant(model_path, template, detector_type)
    pr = preset_for(detector_type, model_path.name, explicit=template["model"]["variant"])
    template["generation"].update({k: pr[k] for k in ("width", "height", "num_steps", "guidance_scale")})
    template["output"]["output_dir"] = "S:/test/output"
    # запись шаблона
    configs = [default_cfg_path]

# Пользователь выбирает номер конфига или вводит путь вручную
raw = load_config(config_path)              # ошибка JSONDecodeError → возврат в меню
raw["model"]["models_dir"] = str(model_path.parent)
raw["model"]["model_filename"] = model_path.name
variant_name = resolve_variant(model_path, raw, detector_type)
raw["model"]["model_type"] = detector_type
raw["model"]["variant"] = variant_name
Path(config_path).write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
app_config = AppConfig(config_path)
```

- `configs_for_model()` (`main_menu.py:66`): сначала конфиги с `model.model_filename == model_path.name`; если таких нет — все с `model.model_type == detector_type`. Пропускаются `_presets`-файлы и converted-имена. Битый JSON пропускается.
- `resolve_variant()` (`main_menu.py:83`): `model_variant.infer_variant` (config → metadata); при отсутствии — вопрос пользователю (Enter = первый допустимый вариант из `VARIANTS[detector_type]`).
- **Важно:** при каждом запуске выбранный конфиг перезаписывается актуальными `models_dir`/`model_filename`/`variant`.
- Режим `w` в цикле генерации записывает обновлённые `params` в секцию `generation` того же конфига.

---

## 3. Загрузка конфига: `config_loader.load_config()`

**Путь:** `config_loader.py:55`

```python
def _strict_pairs(pairs):
    """Ловит дубликаты ключей в JSON — json.load молча берёт последний."""
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"Дубликат ключа '{k}' в JSON ...")
        d[k] = v
    return d

def load_config(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f, object_pairs_hook=_strict_pairs)
    return config
```

- Дубликат ключа в JSON → `ValueError` (раньше `json.load` молча брал последний).
- `CONFIGS_DIR = Path(__file__).parent / "configs"`.
- Утилиты dot-ключей: `get_config_value(config, "a.b.c")`, `set_config_value(config, key, value)` (создаёт промежуточные словари).
- `save_config(config, path)` — запись с `indent=2`, `ensure_ascii=False`.
- `find_config_for_model()` — поиск конфига по `<stem>_config.json` → по `model_filename` → дефолтные `SDXLgen.json`/`SDgen.json`.

---

## 4. AppConfig: `app_config.AppConfig`

**Путь:** `app_config.py:13`

```python
class AppConfig:
    def __init__(self, config_path: str, model_path: Optional[str] = None):
        self.config_path = Path(config_path).resolve()
        self._config = load_config(self.config_path)
        self.raw_config = self._config  # ссылка — reload обновляет на месте
        # при переданном model_path подставляются model.models_dir/model_filename
        self.device_config = get_device_config(self.raw_config)
        self.model_path = self._get_model_path()
        self.model_name = self.model_path.name
        self.is_sdxl = self._detect_sdxl()          # model_detector.detect_sdxl_from_weights
        self.torch_dtype = self._get_dtype()        # parse_dtype / get_auto_dtype
        self.gen = self.raw_config.get("generation", {})
        self.output = self.raw_config.get("output", {})
        self.scheduler = self.raw_config.get("scheduler", {})
        self.performance = self.raw_config.get("performance", {})
        self.presets_path = self._find_presets_path()      # configs_old/...
```

| Метод | Что делает |
|-------|-----------|
| `get(key, default)` / `set(key, value)` | dot-ключи (`"generation.num_steps"`) |
| `__getitem__` / `__setitem__` / `__contains__` | то же через индексацию; отсутствие ключа → `KeyError` / `False` |
| `reload()` | перечитывает файл и обновляет `self._config` **на месте** (держатели `raw_config` видят изменения) |
| `save()` | `save_config(self._config, self.config_path)` |
| `get_output_dir()` | `Path(output.output_dir)`, создаёт каталог |
| `get_output_format()` | `output.format` (по умолчанию `"JPEG"`), `.upper()` |
| `get_output_quality()` | `output.quality` (по умолчанию 100) |
| `get_generation_params()` | словарь prompt/negative_prompt/width/height/num_steps/guidance_scale/num_images/seed |

Секции `model`, `generation`, `output` читаются напрямую из `raw_config`; отсутствующие ключи добираются значениями по умолчанию в `get_output_*` и `get_generation_params`.

---

## 5. Резолв параметров: `config_defaults.resolve()`

**Путь:** `config_defaults.py:142`

```python
def resolve(model_type: str, model_name: str, cfg_gen: dict, session: dict,
            explicit: str | None = None) -> tuple:
    pr = preset_for(model_type, model_name, explicit)
    params, source = {}, {}
    for k in ("prompt", "negative_prompt", "width", "height",
              "num_steps", "guidance_scale", "seed", "num_images"):
        if k in session:
            params[k], source[k] = session[k], "session"
        elif k in ("prompt", "negative_prompt"):
            v = cfg_gen.get(k)
            if v:
                params[k], source[k] = v, "config"
            else:
                params[k] = DEFAULT_PROMPTS.get(model_type, "") if k == "prompt" else ""
                source[k] = "preset"
        elif cfg_gen.get(k) is not None:  # 0.0 — валидное, не falsy
            params[k], source[k] = cfg_gen[k], "config"
        else:
            params[k] = pr.get(k, 1 if k == "num_images" else None)
            source[k] = "preset"
    return params, source
```

**Приоритет:** `session` (`.session_params.json` по имени модели) > `config` (секция `generation`) > `preset` (`PRESETS`).

Пресеты (`config_defaults.py:102`):

| Ключ | num_steps | guidance_scale | width × height |
|------|-----------|----------------|----------------|
| `flux2_base` | 32 | 4.0 | 832 × 1152 |
| `flux2_distilled` | 8 | 1.0 | 1024 × 1024 |
| `krea2` | 8 | 0.0 | 832 × 1216 |
| `other` | 28 | 5.5 | 832 × 1152 |

Выбор пресета — `variant(model_type, explicit)` (`config_defaults.py:123`): явный вариант из конфига/metadata (`base`, `distilled`, `turbo`) → `PRESET_KEY`; иначе legacy по имени файла (`base` → `flux2_base`; для `krea2` всегда `krea2` — отдельного RAW/Base-пресета в `PRESETS` нет); иначе `flux2_distilled` / `krea2` / `other`.

---

## 6. Применить дефолты: `config_defaults.apply_defaults()`

**Путь:** `config_defaults.py:290`

```python
def apply_defaults(cfg: dict, model_type: str, model_name: str = "",
                   explicit: str | None = None) -> list:
    ch, pr = [], preset_for(model_type, model_name, explicit)
    v = variant(model_type, model_name, explicit)
    gen = cfg.setdefault("generation", {})
    if not gen.get("prompt"):
        gen["prompt"] = DEFAULT_PROMPTS.get(model_type, "")
        ch.append("prompt ← default")
    for k in ("width", "height", "num_steps", "guidance_scale", "num_images"):
        if gen.get(k) is None:
            gen[k] = pr[k]
            ch.append(f"{k} ← {pr[k]}")
    gen.setdefault("negative_prompt", "")
    gen.setdefault("seed", None)
    gen.setdefault("max_sequence_length", default_max_seq(model_type))

    # правка опасных значений
    g, s = gen.get("guidance_scale", 1.0), gen.get("num_steps", pr["num_steps"])
    if v == "flux2_distilled":
        if g > 1.0:  gen["guidance_scale"] = 1.0; ch.append("CFG → 1.0 (distilled)")
        if s > 16:   gen["num_steps"] = 8;         ch.append("steps → 8 (distilled)")
    elif v == "flux2_base":
        if g <= 1.0: gen["guidance_scale"] = 4.0; ch.append("CFG → 4.0 (base без CFG)")
        if s < 20:   gen["num_steps"] = 32;        ch.append("steps → 32 (base)")
    elif v == "krea2":
        if s > 12:   gen["num_steps"] = 8;         ch.append("steps → 8 (turbo)")

    # model.torch_dtype → bfloat16 для flux2/krea2; performance.enable_model_cpu_offload → False
    return ch
```

- Дозаполняет пустое (в т.ч. `max_sequence_length`: 2048 для FLUX2 и 512 для Krea2 — родной лимит Krea2Pipeline) и правит опасные значения; валидные значения пользователя не трогает. Оба генератора читают `generation.max_sequence_length` через `config_defaults.get_max_seq()`.
- Для `krea2` `apply_defaults()` дописывает `model.w8a8 = true`, если ключ отсутствует (явно заданные `true`/`false` не трогает) — поэтому существующие Krea2-конфиги получат этот ключ при следующем авто-нормализующем старте.
- `build_model_config()` (`config_defaults.py`) — общий помощник создания конфига модели: шаблон + `model.model_type` + `variant` + `output_dir`; используется в `run_model_single()` и `normalize_configs.auto_create_configs_for_folder()`.
- Все чтения/записи JSON-конфигов идут через `config_loader.load_config()` / `save_config()` — ручные `json.dump` в `normalize_configs.py` и `main_menu.py` убраны, строгая проверка дублей ключей теперь действует и там.
- `make_config()` (`config_defaults.py:181`) создаёт шаблон с секциями `devices`, `model`, `generation` (включая `max_sequence_length`), `scheduler` (informational), `output`, `performance`, `presets_file`; для `krea2` в `model` сразу включается `w8a8: true`. Секция `scheduler` в самом коде генерации не читается: реальный шедулер — `FlowMatchEulerDiscreteScheduler` из репо + динамический mu.

---

## 7. Нормализация: `normalize_configs.py`

**Путь:** `normalize_configs.py`

| Функция | Назначение |
|---------|-----------|
| `set_models_dir(path)` | запомнить папку моделей, `os.environ["SD_MODELS_DIR"] = path` |
| `auto_create_configs_for_folder(folder)` (строка 76) | создать/нормализовать конфиги для всех `*.safetensors` / `*.ckpt` в папке |
| `fix_scheduler()` (строка 117) | в конфигах `flux2`/`krea2` заменить `DPMSolverMultistepScheduler` → `FlowMatchEulerDiscreteScheduler` (`use_dynamic_shifting=True`, `algorithm_type=None`, `use_karras_sigmas=False`, удалить `solver_order`/`clip_skip`) |
| `fix_output_dirs()` (строка 153) | убрать суффикс модели из `output.output_dir` (`S:/test/output/flux2` → `S:/test/output`) |

CLI:
```powershell
.venv\Scripts\python.exe normalize_configs.py auto [--folder S:/test/models/checkpoints]
.venv\Scripts\python.exe normalize_configs.py fix-scheduler
.venv\Scripts\python.exe normalize_configs.py fix-output
```

---

## 8. Сессия: `session_store.py`

**Путь:** `session_store.py`

- Хранилище `.session_params.json` в корне проекта: `{ "<model_filename>": {prompt, negative_prompt, width, height, num_steps, guidance_scale, seed, num_images} }`.
- `load(model_name)` — словарь параметров для модели (или `{}` при ошибке чтения).
- `save(model_name, params)` — перезапись записи модели (остальные записи сохраняются).

---

## Ключевые точки

| # | Модуль | Функция | Что делает |
|---|--------|---------|-----------|
| 1 | `main_menu.py` | `main()` (597) | `set_models_dir` + `auto_create_configs_for_folder` |
| 2 | `main_menu.py` | `run_model_single()` (395) | выбор конфига, правка, запись, `AppConfig` |
| 3 | `normalize_configs.py` | `auto_create_configs_for_folder()` (50) | создать/обновить конфиги для всех моделей |
| 4 | `normalize_configs.py` | `fix_scheduler()` (111) | DPMSolver → FlowMatchEulerDiscrete |
| 5 | `config_defaults.py` | `make_config()` (103) | создать шаблон конфига |
| 6 | `config_defaults.py` | `apply_defaults()` (142) | нормализация + правка опасных значений |
| 7 | `config_defaults.py` | `resolve()` (63) | session > config > preset |
| 8 | `config_loader.py` | `load_config()` (55) | загрузка JSON, ловля дублей ключей |
| 9 | `app_config.py` | `AppConfig` (13) | dot-ключи, reload/save, output-настройки |
| 10 | `model_variant.py` | `infer_variant()` (39) | base/distilled/turbo: config → metadata |
| 11 | `session_store.py` | `load()` / `save()` | параметры сессии в `.session_params.json` |

---

## Импортная цепочка

```
main_menu.py
  ├─ from normalize_configs import set_models_dir, auto_create_configs_for_folder
  ├─ from config_defaults import CONFIGS_DIR, preset_for, is_converted, SIZES, resolve, print_params
  ├─ from config_loader import load_config
  ├─ from app_config import AppConfig
  └─ from model_variant import repo_for
```

```
config_defaults.py → from config_loader import CONFIGS_DIR
normalize_configs.py → from config_loader import CONFIGS_DIR
normalize_configs.py (внутри) → model_detector.detect_model_type, model_variant.infer_variant, config_defaults
app_config.py → config_loader (load_config, get/set_config_value, save_config, _SENTINEL, get_device_config)
```

---

## Передача данных

| Шаг | Откуда | Куда | Что передаётся | Тип |
|-----|--------|------|---------------|-----|
| 1 | main_menu | set_models_dir | path | str |
| 2 | main_menu | auto_create_configs_for_folder | folder | str |
| 3 | auto_create_configs | model_detector.detect_model_type | model_path | Path |
| 4 | auto_create_configs | make_config | model_path, model_type | Path, str |
| 5 | auto_create_configs | infer_variant | model_type, model_path, cfg | str, Path, dict |
| 6 | auto_create_configs | apply_defaults | cfg, model_type, model_name, explicit | dict, str, str, str |
| 7 | run_model_single | load_config | config_path | str |
| 8 | run_model_single | AppConfig | config_path | str |
| 9 | run_model_single | resolve | model_type, model_name, cfg_gen, session, explicit | str, str, dict, dict, str |

---

## Зависимости

| Модуль | Зачем | Кто вызывает |
|--------|-------|-------------|
| `config_defaults.py` | make_config, apply_defaults, resolve, preset_for | normalize_configs, main_menu, генераторы |
| `model_detector.py` | detect_model_type | normalize_configs |
| `model_variant.py` | infer_variant, repo_for | normalize_configs, main_menu |
| `config_loader.py` | load_config, CONFIGS_DIR | main_menu, app_config, config_defaults |
| `app_config.py` | AppConfig | main_menu, ui_simple |
| `huggingface_hub` | snapshot_download (download_klein_components) | normalize_configs (опционально) |

---

## Точки разветвления

### 1. Конфиг существует vs нет
```python
if not config_path.exists():
    cfg = make_config(model_path, model_type)
    # создать новый
else:
    cfg = json.load(...)        # нормализация
    changes = apply_defaults(...)
```

### 2. Variant из config vs metadata
```python
v, src = infer_variant(model_type, model_path, raw)   # config → metadata → ('', 'none')
if not v:                                              # спросить один раз
    choice = ask_choice(...)
```

### 3. Правка опасных значений
```python
if v == "flux2_distilled":
    if g > 1.0: gen["guidance_scale"] = 1.0
    if s > 16:  gen["num_steps"] = 8
elif v == "flux2_base":
    if g <= 1.0: gen["guidance_scale"] = 4.0
    if s < 20:   gen["num_steps"] = 32
elif v == "krea2":
    if s > 12:   gen["num_steps"] = 8
```

### 4. Scheduler fix
```python
if model_type in ("flux2", "krea2") and old_type == "DPMSolverMultistepScheduler":
    cfg["scheduler"]["type"] = "FlowMatchEulerDiscreteScheduler"
    cfg["scheduler"]["use_dynamic_shifting"] = True
```

---

## Цикл жизни конфигов

```
main_menu.py::main()
  │
  ├─ set_models_dir(path)
  ├─ auto_create_configs_for_folder(path)
  │   ├─ Для каждой модели:
  │   │   ├─ detect_model_type() → flux2/krea2/other
  │   │   ├─ infer_variant() → base/distilled/turbo
  │   │   ├─ Если конфиг не существует → make_config()
  │   │   └─ Если существует → apply_defaults()
  │   └─ Возвращает список созданных/обновлённых
  │
  └─ run_model_single()
      ├─ configs_for_model(model_path, detector_type) → связанные + семейные
      ├─ load_config(config_path) → raw_config
      ├─ правка path/filename/variant → запись
      ├─ AppConfig(config_path)
      └─ resolve(detector_type, model_path.name, cfg_gen, session, explicit=variant)
          └─ session > config > preset
```

**Конфиги живут** в `configs/` между запусками; `auto_create_configs_for_folder()` обновляет их при каждом старте.

**Session params** живут в `.session_params.json` между запусками и применяются в `resolve()`.
