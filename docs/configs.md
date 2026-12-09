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
  │   │   ├─ infer_variant(model_type, model_path, cfg) → base/distilled/turbo/raw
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
      ├─ AppConfig(config_path) → validate + defaults
      └─ resolve(detector_type, model_path.name, cfg_gen, session, explicit=variant)
          └─ session > config > preset
```

---

## 1. Вход: `main_menu.py::main()`

**Путь:** `main_menu.py:595`

```python
def main():
    # ...
    get_session_path()
    set_models_dir(str(SESSION_MODEL_DIR))
    auto_create_configs_for_folder(str(SESSION_MODEL_DIR))
    # ...
```

**set_models_dir():**
```python
def set_models_dir(path: str) -> None:
    """Set the global models directory path."""
    global _models_dir
    _models_dir = path
    os.environ["SD_MODELS_DIR"] = path
```

**auto_create_configs_for_folder():**
```python
def auto_create_configs_for_folder(folder: str) -> list[Path]:
    """Авто-создание/нормализация конфигов для всех моделей в папке."""
    from config_defaults import make_config, apply_defaults, is_converted
    from model_variant import infer_variant

    folder_path = Path(folder)
    if not folder_path.is_dir():
        return []

    created_configs: list[Path] = []
    models = list(folder_path.glob("*.safetensors")) + list(folder_path.glob("*.ckpt"))

    for model_path in models:
        if is_converted(model_path.name):
            continue

        config_path = CONFIGS_DIR / f"{model_path.stem}_config.json"
        model_type = _detect_model_type(model_path)

        try:
            if not config_path.exists():
                cfg = make_config(model_path, model_type)
                cfg.setdefault("model", {})["model_type"] = model_type
                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2, ensure_ascii=False)
                print(f"[+] Created: {config_path}")
                created_configs.append(config_path)
            else:
                with open(config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)

                changes = []
                stored = cfg.setdefault("model", {}).get("model_type", "")
                if stored != model_type:
                    cfg["model"]["model_type"] = model_type
                    changes.append(f"model_type: {stored or '∅'} → {model_type}")
                v, vsrc = infer_variant(model_type, model_path, cfg)
                if v and cfg["model"].get("variant") != v:
                    cfg["model"]["variant"] = v
                    changes.append(f"variant ← {v} ({vsrc})")
                changes += apply_defaults(cfg, model_type, model_path.name,
                                          explicit=cfg["model"].get("variant") or None)
                if changes:
                    with open(config_path, "w", encoding="utf-8") as f:
                        json.dump(cfg, f, indent=2, ensure_ascii=False)
                    print(f"[~] Normalized {model_path.name}: {'; '.join(changes)}")
                    created_configs.append(config_path)
                else:
                    print(f"[✓] Already OK: {model_path.name}")

        except Exception as e:
            print(f"[!] Error processing {model_path.name}: {e}")

    return created_configs
```

---

## 2. Выбор конфига: `main_menu.py::run_model_single()`

**Путь:** `main_menu.py:317`

```python
# Выбор конфига — ищем по glob + используем CONFIGS_DIR из config_defaults
configs_dir = CONFIGS_DIR
configs = configs_for_model(model_path, detector_type)

if not configs:
    info(f"No {model_type} config found. Creating template...")
    from config_defaults import make_config
    default_cfg_path = configs_dir / f"{model_path.stem}_config.json"
    default_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    template = make_config(model_path, detector_type)
    template.setdefault("model", {}).update({"model_type": detector_type, "variant": ""})
    template["model"]["variant"] = resolve_variant(model_path, template, detector_type)
    pr = preset_for(detector_type, model_path.name, explicit=template["model"]["variant"])
    template["generation"].update({k: pr[k] for k in ("width", "height", "num_steps", "guidance_scale")})
    template["output"]["output_dir"] = "S:/test/output"
    with open(default_cfg_path, "w", encoding="utf-8") as f:
        json.dump(template, f, indent=2, ensure_ascii=False)
    configs = [default_cfg_path]
```

---

## 3. Загрузка конфига: `config_loader.load_config()`

**Путь:** `config_loader.py`

```python
def load_config(path: str) -> dict:
    """Load and validate JSON config."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg
```

---

## 4. AppConfig: `app_config.AppConfig`

**Путь:** `app_config.py`

```python
class AppConfig:
    def __init__(self, config_path: str):
        self.config_path = config_path
        self.raw_config = load_config(config_path)
        self.validate_config()
        self.apply_defaults()

    def validate_config(self):
        """Validate required fields."""
        ...

    def apply_defaults(self):
        """Apply missing defaults."""
        ...

    def get_output_dir(self) -> str:
        return self.raw_config["output"]["output_dir"]

    def get_output_format(self) -> str:
        return self.raw_config["output"]["format"]

    def get_output_quality(self) -> int:
        return self.raw_config["output"]["quality"]
```

---

## 5. Резолв параметров: `config_defaults.resolve()`

**Путь:** `config_defaults.py:72`

```python
def resolve(model_type: str, model_name: str, cfg_gen: dict, session: dict,
            explicit: str | None = None) -> tuple:
    """Резолв параметров: session > config > preset.

    Returns:
        (params: dict, source: dict) — значения и источник каждого ключа.
    """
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

**Приоритет:** session > config > preset

---

## 6. Применить дефолты: `config_defaults.apply_defaults()`

**Путь:** `config_defaults.py:120`

```python
def apply_defaults(cfg: dict, model_type: str, model_name: str = "",
                   explicit: str | None = None) -> list:
    """Дозаполняет пустое, правит опасное. Валидные значения пользователя не трогает.
    Возвращает список изменений для лога."""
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

    # Правка опасных значений
    g, s = gen.get("guidance_scale", 1.0), gen.get("num_steps", pr["num_steps"])
    if v == "flux2_distilled":
        if g > 1.0:
            gen["guidance_scale"] = 1.0
            ch.append(f"CFG {g} → 1.0 (distilled: CFG игнорируется)")
        if s > 16:
            gen["num_steps"] = 8
            ch.append(f"steps {s} → 8 (distilled: 4-8 достаточно)")
    elif v == "flux2_base":
        if g <= 1.0:
            gen["guidance_scale"] = 4.0
            ch.append(f"CFG {g} → 4.0 (base без CFG = мыло)")
        if s < 20:
            gen["num_steps"] = 32
            ch.append(f"steps {s} → 32 (base недожог при <20)")
    elif v == "krea2":
        if s > 12:
            gen["num_steps"] = 8
            ch.append(f"steps {s} → 8 (turbo: 8 достаточно)")

    # ... performance defaults
    return ch
```

---

## 7. Исправление scheduler: `normalize_configs.fix_scheduler()`

**Путь:** `normalize_configs.py:115`

```python
def fix_scheduler() -> list[Path]:
    """Исправляет scheduler в конфигах FLUX2/KREA2: DPMSolver → FlowMatchEulerDiscrete.

    Для FLUX2 и KREA2 используется FlowMatchEulerDiscreteScheduler с dynamic shifting.
    DPMSolverMultistepScheduler — унаследованный из SD-эпохи, несовместим с FLUX.2.
    """
    from config_defaults import is_converted
    updated: list[Path] = []
    for cfg_path in CONFIGS_DIR.glob("*.json"):
        if "_presets" in cfg_path.name or is_converted(cfg_path.stem):
            continue
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

            sched = cfg.get("scheduler", {})
            old_type = sched.get("type", "")
            model_type = _type_from_config(cfg)

            if model_type in ("flux2", "krea2") and old_type == "DPMSolverMultistepScheduler":
                cfg.setdefault("scheduler", {})["type"] = "FlowMatchEulerDiscreteScheduler"
                cfg["scheduler"]["algorithm_type"] = None
                cfg["scheduler"]["use_karras_sigmas"] = False
                cfg["scheduler"]["use_dynamic_shifting"] = True
                cfg["scheduler"].pop("solver_order", None)
                cfg["scheduler"].pop("clip_skip", None)
                with open(cfg_path, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2, ensure_ascii=False)
                print(f"[~] {cfg_path.name}: DPMSolverMultistepScheduler → FlowMatchEulerDiscreteScheduler")
                updated.append(cfg_path)
            else:
                print(f"[✓] {cfg_path.name}: scheduler OK")
        except Exception as e:
            print(f"[!] {cfg_path.name}: {e}")

    return updated
```

---

## Ключевые точки

| # | Модуль | Функция | Что делает |
|---|--------|---------|-----------|
| 1 | `main_menu.py` | `main()` | set_models_dir + auto_create_configs |
| 2 | `main_menu.py` | `run_model_single()` | configs_for_model + load_config + AppConfig |
| 3 | `normalize_configs.py` | `auto_create_configs_for_folder()` | Создать/обновить конфиги для всех моделей |
| 4 | `normalize_configs.py` | `fix_scheduler()` | DPMSolver → FlowMatchEulerDiscrete |
| 5 | `config_defaults.py` | `make_config()` | Создать шаблон конфига |
| 6 | `config_defaults.py` | `apply_defaults()` | Нормализация + правка опасных значений |
| 7 | `config_defaults.py` | `resolve()` | session > config > preset |
| 8 | `config_loader.py` | `load_config()` | Загрузка JSON |
| 9 | `app_config.py` | `AppConfig.__init__()` | Валидация + дефолты |
| 10 | `model_variant.py` | `infer_variant()` | base/distilled/turbo/raw |

---

## Импортная цепочка

```
main_menu.py
  ├─ from normalize_configs import set_models_dir, auto_create_configs_for_folder
  ├─ from config_defaults import CONFIGS_DIR, preset_for, resolve, print_params
  ├─ from config_loader import load_config
  ├─ from app_config import AppConfig
  │
  ├─ set_models_dir(str(SESSION_MODEL_DIR))
  ├─ auto_create_configs_for_folder(str(SESSION_MODEL_DIR))
  ├─ configs = configs_for_model(model_path, detector_type)
  ├─ raw = load_config(config_path)
  ├─ app_config = AppConfig(config_path)
  └─ params, src = resolve(detector_type, model_path.name, cfg_gen, session, explicit=variant_name)
```

---

## Передача данных

| Шаг | Откуда | Куда | Что передаётся | Тип |
|-----|--------|------|---------------|-----|
| 1 | main_menu | set_models_dir | path | str |
| 2 | main_menu | auto_create_configs | folder | str |
| 3 | auto_create_configs | detect_model_type | model_path | Path |
| 4 | auto_create_configs | make_config | model_path, model_type | Path, str |
| 5 | auto_create_configs | infer_variant | model_type, model_path, cfg | str, Path, dict |
| 6 | auto_create_configs | apply_defaults | cfg, model_type, model_name | dict, str, str |
| 7 | run_model_single | load_config | config_path | str |
| 8 | run_model_single | AppConfig | config_path | str |
| 9 | run_model_single | resolve | model_type, model_name, cfg_gen, session, explicit | str, str, dict, dict, str |

---

## Зависимости

| Модуль | Зачем | Кто вызывает |
|--------|-------|-------------|
| `config_defaults.py` | make_config, apply_defaults, resolve, preset_for | normalize_configs, main_menu |
| `model_detector.py` | detect_model_type | normalize_configs |
| `model_variant.py` | infer_variant | normalize_configs |
| `config_loader.py` | load_config | main_menu, app_config |
| `app_config.py` | AppConfig (validate + defaults) | main_menu |
| `huggingface_hub` | snapshot_download (download_klein_components) | normalize_configs (опционально) |

---

## Точки разветвления

### 1. Конфиг существует vs нет
```python
if not config_path.exists():
    cfg = make_config(model_path, model_type)
    # создать новый
else:
    with open(config_path, "r") as f:
        cfg = json.load(f)
    changes = []
    # нормализация
```

### 2. Variant из config vs metadata
```python
if v == "turbo":
    self._is_turbo, src = True, "config"
elif flag is not None:
    self._is_turbo, src = str(flag).lower() != "false", "metadata"
else:
    self._is_turbo, src = True, "default(turbo)"
```

### 3. Правка опасных значений
```python
if v == "flux2_distilled":
    if g > 1.0:
        gen["guidance_scale"] = 1.0
        ch.append(f"CFG {g} → 1.0 (distilled: CFG игнорируется)")
elif v == "flux2_base":
    if g <= 1.0:
        gen["guidance_scale"] = 4.0
        ch.append(f"CFG {g} → 4.0 (base без CFG = мыло)")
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
  │   │   ├─ infer_variant() → base/distilled/turbo/raw
  │   │   ├─ Если конфиг не существует → make_config()
  │   │   └─ Если существует → apply_defaults()
  │   └─ Возвращает список созданных/обновлённых
  │
  └─ run_model_single()
      ├─ configs_for_model(model_path, detector_type) → связанные + семейные
      ├─ load_config(config_path) → raw_config
      ├─ AppConfig(config_path) → validate + defaults
      └─ resolve(detector_type, model_path.name, cfg_gen, session, explicit=variant)
          └─ session > config > preset
```

**Конфиги живут** в `configs/` между запусками. `auto_create_configs_for_folder()` обновляет их при каждом старте.

**Session params** живут в `.session_params.json` между запусками генерации (в одном процессе).
