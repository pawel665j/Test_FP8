# Нитка 5: Кэш генераторов — model_cache + session_store

## Схематично

```
main_menu.py::run_model_single()
  │
  ├─ model_cache.get(Flux2Generator, app_config, model_path, repo)
  │   │
  │   ├─ key_for(model_path, repo) → "path|repo|mtime_ns"
  │   ├─ Если в кэше:
  │   │   ├─ gen.ensure_on_gpu() → restore из RAM если parked (Krea2)
  │   │   ├─ _ORDER.remove(k) → _ORDER.append(k) → LRU update
  │   │   └─ return gen
  │   └─ Если нет:
  │       ├─ evict_all() → unload всех, empty_cache
  │       ├─ gen = generator_class(app_config)
  │       ├─ gen.ensure_on_gpu() → _build_pipeline()
  │       ├─ _CACHE[k] = gen
  │       └─ _ORDER.append(k)
  │
  ├─ gen.generate(**params)
  │   │
  │   └─ session_store.save(model_path.name, params) → .session_params.json
  │
  └─ (повтор) gen.generate(**params) → кэш-хит, не грузим заново
```

---

## 1. Точка входа: `main_menu.py::run_model_single()`

**Путь:** `main_menu.py:395` (получение генератора — строка 494)

```python
# Получение генератора из кэша
from model_variant import repo_for
repo = repo_for(detector_type, variant_name)
gen = model_cache.get(generator_class, app_config, model_path, repo)

# Генерация (в цикле до выхода по 0)
gen.generate(**params, model_name=model_type)
session_store.save(model_path.name, params)
```

**Входные данные:**
- `generator_class` = `Flux2Generator` или `KreaGenerator`
- `app_config` = AppConfig (конфигурация выбранного конфига)
- `model_path` = Path к `.safetensors`
- `repo` = str из `model_variant.repo_for(model_type, variant_name)`; используется только как часть ключа кэша

---

## 2. Кэш: `model_cache.get()`

**Путь:** `model_cache.py:30`

```python
_CACHE: dict = {}
_ORDER: list = []

def key_for(model_path, repo: str) -> str:
    p = Path(model_path)
    return f"{p.resolve()}|{repo}|{p.stat().st_mtime_ns}"

def get(generator_class, app_config, model_path, repo):
    """Get or create a generator from the process-level cache."""
    k = key_for(model_path, repo)

    if k in _CACHE:
        gen = _CACHE[k]
        gen.ensure_on_gpu()          # from RAM if parked (только Krea2)
        _ORDER.remove(k)
        _ORDER.append(k)             # LRU update
        return gen

    # Кэш-мисс: сначала выгружаем всё (реально держится одна запись)
    evict_all()

    gen = generator_class(app_config)
    gen.ensure_on_gpu()              # сборка пайплайна сразу
    _CACHE[k] = gen
    _ORDER.append(k)
    return gen
```

**Ключ кэша:** `key_for(model_path, repo)` → `"{path.resolve()}|{repo}|{mtime_ns}"` — смена файла модели или repo даёт новый ключ.

**Уровни резидентности:**
| Уровень | Статус | Время повторного запуска |
|---------|--------|-------------------------|
| 1 | VRAM-resident | 0 s (мгновенно) |
| 2 | RAM-parked (только Krea2, `park_to_ram`) | 1–2 s (restore transformers/VAE) |
| 3 | disk | холодный старт |

> `Flux2Generator` не поддерживает park — его `unload()` только сбрасывает ссылки и чистит кэш. TE у Krea2 остаётся на GPU1 и в park не участвует.

---

## 3. Eviction: `model_cache.evict_all()`

**Путь:** `model_cache.py:55`

```python
def evict_all():
    for k in list(_ORDER):
        try:
            _CACHE[k].unload()
        except Exception:
            pass
        _CACHE.pop(k, None)
        _ORDER.remove(k)
    gc.collect()
    torch.cuda.empty_cache()
```

**Вызывается:** при кэш-миссе перед созданием нового генератора, а также из `clear_model_cache()` (меню, пункт 0).

---

## 4. Generator.ensure_on_gpu()

**Путь:** `flux2_generator.py:336`, `krea_generator.py:236`

```python
# Flux2Generator
def ensure_on_gpu(self):
    if self._pipe is None:
        self._pipe = self._build_pipeline()
        self._loaded = True
    return self._pipe

# KreaGenerator
def ensure_on_gpu(self):
    if self._pipe is None:
        self._pipe = self._build_pipeline()
        self._parked = False
    elif self._parked:
        restore_devices(self._pipe.transformer)  # из krea2_fp8_native
        self._pipe.vae.to(self._device_1)
        self._parked = False
        info("Transformer+VAE: RAM -> GPU")
    return self._pipe
```

---

## 5. Generator.unload()

**Путь:** `flux2_generator.py:342`, `krea_generator.py:256`

```python
# Flux2Generator
def unload(self):
    self._embed_cache.clear()   # там GPU-тензоры, чистим ДО gc
    self._pipe = None
    self._loaded = False
    self._accepts_embeds = None
    gc.collect()
    torch.cuda.empty_cache()

# KreaGenerator
def unload(self):
    self._pipe = None
    self._loaded = False
    self._parked = False
    gc.collect(); torch.cuda.empty_cache()
```

---

## 6. Park/Restore (только Krea2)

**Путь:** `krea_generator.py:247`

```python
def park_to_ram(self):
    if self._pipe is None or self._parked:
        return
    self._pipe.transformer.to("cpu")
    self._pipe.vae.to("cpu")
    self._parked = True
    torch.cuda.empty_cache()
    info("Transformer+VAE: GPU -> RAM")
```

**Зачем:** экономить VRAM на 16GB картах — Transformer и VAE переезжают в RAM, TE остаётся на GPU1. Следующий `ensure_on_gpu()` вернёт их на исходные устройства (`restore_devices` по `_k2_device`, VAE — на GPU1).

> `model_cache.get()` теперь вызывает `park_to_ram()` для Krea2 при LRU-вытеснении и восстанавливает слот через `ensure_on_gpu()` при повторном выборе модели; генераторы без `park_to_ram()` (Flux2) выгружаются через `unload()`.

---

## 7. Session Store: `session_store`

**Путь:** `session_store.py`

```python
STORE = Path(__file__).parent / ".session_params.json"
KEYS = ("prompt", "negative_prompt", "width", "height",
        "num_steps", "guidance_scale", "seed", "num_images")

def load(model_name: str) -> dict:      # читает запись модели из .session_params.json
def save(model_name: str, params: dict) # пишет {model_name: {k: params[k] for k in KEYS}}
```

**Файл:** `.session_params.json` — `{ "<model_filename>": {prompt, negative_prompt, width, height, num_steps, guidance_scale, seed, num_images}, ... }`.

**Использование:** `resolve()` в `config_defaults.py` берёт параметры `session > config > preset`.

---

## Ключевые точки

| # | Модуль | Функция | Что делает |
|---|--------|---------|-----------|
| 1 | `main_menu.py` | `run_model_single()` (395) | Точка входа: get() + generate() + save() |
| 2 | `model_cache.py` | `get()` (30) | Получение/создание генератора из кэша |
| 3 | `model_cache.py` | `key_for()` (24) | Уникальный ключ: `path|repo|mtime_ns` |
| 4 | `model_cache.py` | `evict_all()` (55) | Очистка кэша, unload всех |
| 5 | `flux2_generator.py` | `ensure_on_gpu()` (336) | Загрузка или возврат из кэша |
| 6 | `flux2_generator.py` | `unload()` (342) | Очистка embed_cache + empty_cache |
| 7 | `krea_generator.py` | `ensure_on_gpu()` (236) | Загрузка или restore из RAM |
| 8 | `krea_generator.py` | `park_to_ram()` (247) | Перенос в RAM (VRAM экономия) |
| 9 | `session_store.py` | `save()` | Сохранение параметров сессии |
| 10 | `session_store.py` | `load()` | Загрузка параметров сессии |

---

## Импортная цепочка

```
main_menu.py
  ├─ from model_cache import _LOADER_CACHE, get, evict_all
  ├─ import model_cache
  ├─ import session_store
  │
  ├─ gen = model_cache.get(Flux2Generator, app_config, model_path, repo)
  ├─ gen.generate(**params)
  └─ session_store.save(model_path.name, params)
```

---

## Передача данных

| Шаг | Откуда | Куда | Что передаётся | Тип |
|-----|--------|------|---------------|-----|
| 1 | main_menu | model_cache.get | generator_class, app_config, model_path, repo | class, AppConfig, Path, str |
| 2 | model_cache.get | key_for | model_path, repo | Path, str |
| 3 | model_cache.get | generator_class.__init__ | app_config | AppConfig |
| 4 | model_cache.get | gen.ensure_on_gpu | self | Flux2Generator/KreaGenerator |
| 5 | main_menu | gen.generate | **params (kwargs)** | dict |
| 6 | main_menu | session_store.save | model_path.name, params | str, dict |

---

## Зависимости

| Модуль | Зачем | Кто вызывает |
|--------|-------|-------------|
| `flux2_generator.py` | Flux2Generator с embed_cache | model_cache.get() |
| `krea_generator.py` | KreaGenerator с park/restore | model_cache.get() |
| `session_store.py` | Сохранение параметров сессии | main_menu.py |
| `model_variant.py` | repo_for (часть ключа кэша) | main_menu.py |
| `config_defaults.py` | resolve() (session > config > preset) | main_menu.py |

---

## Точки разветвления

### 1. Кэш-хит vs кэш-мисс
```python
k = key_for(model_path, repo)
if k in _CACHE:
    gen = _CACHE[k]
    gen.ensure_on_gpu()
    _ORDER.remove(k); _ORDER.append(k)
    return gen
# кэш-мисс: evict_all() + создать новый
```

### 2. Parked vs loaded (Krea2)
```python
if self._pipe is None:
    self._pipe = self._build_pipeline()
    self._parked = False
elif self._parked:
    restore_devices(self._pipe.transformer)
    self._pipe.vae.to(self._device_1)
    self._parked = False
return self._pipe
```

### 3. Embed cache (Flux2)
```python
key = (prompt, self._max_seq)
hit = self._embed_cache.get(key)
if hit is not None:
    return hit
# ... кодируем и сохраняем; при len >= 16 — clear()
```

### 4. Web UI
`ui_simple.py` не использует `model_cache` — у него собственный однослотовый кэш `_GEN` (`_get_gen` / `_drop_gen`) и настройки конфига только в памяти (на диск конфиги/сессия не пишутся, кроме автосоздания конфига модели через `auto_create_configs_for_folder` при его отсутствии).

---

## Цикл жизни кэша

```
main_menu.py::run_model_single()
  │
  ├─ model_cache.get(Flux2Generator, ...)
  │   ├─ Если в кэше → ensure_on_gpu() → return gen
  │   └─ Если нет → evict_all() → create → ensure_on_gpu() → return gen
  │
  ├─ gen.generate(**params)
  │   ├─ ensure_on_gpu() → _build_pipeline() (если None)
  │   ├─ _get_embeds(pipe, prompt) → encode_prompt + кэш
  │   └─ цикл генерации (num_images)
  │
  └─ session_store.save(model_path.name, params)
      │
      └─ .session_params.json {model_filename: {params}}
```

**Кэш живёт** пока процесс не завершён. Между вызовами `generate()` модель не грузится заново.

**Session params** живут между запусками процесса (в файле `.session_params.json`).
