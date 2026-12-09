# Нитка 5: Кэш генераторов — model_cache + session_store

## Схематично

```
main_menu.py::run_model_single()
  │
  ├─ model_cache.get(Flux2Generator, app_config, model_path, repo)
  │   │
  │   ├─ key_for(model_path, repo) → "path|repo|mtime"
  │   ├─ Если в кэше:
  │   │   ├─ gen.ensure_on_gpu() → restore из RAM если parked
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

**Путь:** `main_menu.py:337`

```python
# Получение генератора из кэша
from model_cache import get as get_gen
gen = get_gen(generator_class, app_config, model_path, repo)

# Генерация
gen.generate(**params, model_name=model_type)

# Сохранение сессии
session_store.save(model_path.name, params)
```

**Входные данные:**
- `generator_class` = `Flux2Generator` или `KreaGenerator`
- `app_config` = AppConfig (конфигурация)
- `model_path` = Path к .safetensors
- `repo` = str (HF-репо или локальная папка)

---

## 2. Кэш: `model_cache.get()`

**Путь:** `model_cache.py:30`

```python
_CACHE: dict = {}
_ORDER: list = []

def get(generator_class, app_config, model_path, repo):
    """Get or create a generator from the process-level cache.

    Если генератор был evicted в RAM, перезагружает transformer+VAE на GPU0.
    Если VRAM полный, evicts LRU-запись перед созданием нового.
    """
    k = key_for(model_path, repo)

    if k in _CACHE:
        gen = _CACHE[k]
        gen.ensure_on_gpu()          # from RAM if parked
        _ORDER.remove(k)
        _ORDER.append(k)             # LRU update
        return gen

    # VRAM full — evict LRU
    evict_all()

    gen = generator_class(app_config)
    gen.ensure_on_gpu()
    _CACHE[k] = gen
    _ORDER.append(k)
    return gen
```

**Ключ кэша:** `key_for(model_path, repo)` → `"{path.resolve()}|{repo}|{mtime_ns}"`

**Уровни резидентности:**
| Уровень | Статус | Время повторного запуска |
|---------|--------|-------------------------|
| 1 | VRAM-resident | 0s (мгновенно) |
| 2 | RAM-parked | 1-2s (reload transformer+VAE) |
| 3 | disk | 40-60s (cold start) |

**TE (Qwen3 NF4) НЕ parked** — живёт на GPU1 постоянно.

---

## 3. Eviction: `model_cache.evict_all()`

**Путь:** `model_cache.py:48`

```python
def evict_all():
    """Unload all cached generators and free VRAM/RAM."""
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

**Вызывается:** когда кэш переполнен (только одна запись в кэше).

---

## 4. Generator.ensure_on_gpu()

**Путь:** `flux2_generator.py:260`, `krea_generator.py:210`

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
        restore_devices(self._pipe.transformer)  # из RAM
        self._pipe.vae.to(self._device_1)
        self._parked = False
        info("Transformer+VAE: RAM -> GPU")
    return self._pipe
```

---

## 5. Generator.unload()

**Путь:** `flux2_generator.py:268`, `krea_generator.py:220`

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
    gc.collect()
    torch.cuda.empty_cache()
```

---

## 6. Park/Restore (только Krea2)

**Путь:** `krea_generator.py:210`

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

**Зачем:** Krea2 не помещается в 16GB на одном GPU. Park/restore позволяет переносить модель в RAM и обратно.

---

## 7. Session Store: `session_store`

**Путь:** `session_store.py` (файл не прочитан, но используется в main_menu.py)

```python
# main_menu.py::run_model_single()
session_store.save(model_path.name, params)

# params: dict с prompt, width, height, num_steps, guidance_scale, seed, num_images
# source: dict с источником каждого параметра (session, config, preset)
```

**Файл:** `.session_params.json`

```json
{
  "model_filename": {
    "prompt": "session",
    "width": "session",
    "height": "session",
    "num_steps": "session",
    "guidance_scale": "session",
    "seed": "session",
    "num_images": "session"
  }
}
```

**Использование:** `resolve()` в `config_defaults.py` берёт параметры из session > config > preset.

---

## Ключевые точки

| # | Модуль | Функция | Что делает |
|---|--------|---------|-----------|
| 1 | `main_menu.py` | `run_model_single()` | Точка входа: get() + generate() + save() |
| 2 | `model_cache.py` | `get()` | Получение/создание генератора из кэша |
| 3 | `model_cache.py` | `key_for()` | Уникальный ключ: path|repo|mtime |
| 4 | `model_cache.py` | `evict_all()` | Очистка кэша, unload всех |
| 5 | `flux2_generator.py` | `Flux2Generator.ensure_on_gpu()` | Загрузка или возврат из кэша |
| 6 | `flux2_generator.py` | `Flux2Generator.unload()` | Очистка embed_cache + empty_cache |
| 7 | `krea_generator.py` | `KreaGenerator.ensure_on_gpu()` | Загрузка или restore из RAM |
| 8 | `krea_generator.py` | `KreaGenerator.park_to_ram()` | Перенос в RAM (VRAM экономия) |
| 9 | `session_store.py` | `save()` | Сохранение параметров сессии |
| 10 | `session_store.py` | `load()` | Загрузка параметров сессии |

---

## Импортная цепочка

```
main_menu.py
  ├─ from model_cache import _LOADER_CACHE, get as get_gen, evict_all
  ├─ from session_store import save as save_session, load as load_session
  │
  ├─ gen = get_gen(Flux2Generator, app_config, model_path, repo)
  ├─ gen.generate(**params)
  └─ save_session(model_path.name, params)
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
| `model_detector.py` | detect_model_type (для session) | main_menu.py |
| `config_defaults.py` | resolve() (session > config > preset) | main_menu.py |

---

## Точки разветвления

### 1. Кэш-хит vs кэш-мисс
```python
k = key_for(model_path, repo)
if k in _CACHE:
    gen = _CACHE[k]
    gen.ensure_on_gpu()          # restore из RAM если parked
    _ORDER.remove(k)
    _ORDER.append(k)             # LRU update
    return gen
# кэш-мисс: evict_all() + создать новый
```

### 2. Parked vs loaded (Krea2)
```python
if self._pipe is None:
    self._pipe = self._build_pipeline()
    self._parked = False
elif self._parked:
    restore_devices(self._pipe.transformer)  # из RAM
    self._pipe.vae.to(self._device_1)
    self._parked = False
    info("Transformer+VAE: RAM -> GPU")
return self._pipe
```

### 3. Embed cache (Flux2)
```python
def _get_embeds(self, pipe, prompt):
    hit = self._embed_cache.get(prompt)
    if hit is not None:
        return hit  # кэш-хит
    # ... кодируем и сохраняем
```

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
      └─ .session_params.json {model_filename: {params, source}}
```

**Кэш живёт** пока процесс не завершён. Между вызовами `generate()` модель не грузится заново.

**Session params** живут между запусками процесса (в файле `.session_params.json`).
