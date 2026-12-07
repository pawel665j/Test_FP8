# Путь детекции моделей — полный trace

## Схематично

```
main_menu.py
  │
  ├─ scan_models_for_menu() ──→ model_detector.probe_file()
  │                                │
  │                                ├─ fingerprint() → суффиксы+shapes
  │                                ├─ detect_from_fingerprint() → RULES matching
  │                                └─ detect_quant_from_header() → FP8/NF4
  │                                │
  │                                └→ model_type="flux2"|"krea2"|"flux"|...
  │
  ├─ run_model_single()
  │   ├─ probe_one() → pre-flight verdict (model_test.py)
  │   │     ├─ LOADER_MAP → какой загрузчик/пайплайн/TE
  │   │     ├─ estimate_bf16_gb() → VRAM estimate
  │   │     └─ check_hf_cache() → offline готовность
  │   │
  │   ├─ Flux2Generator.generate() → flux2_generator.py
  │   └─ KreaGenerator.generate()  → krea_generator.py
  │
  └─ model_test.run_model_test() → ручной probe (меню пункт 3)
```

---

## 1. Вход: `main_menu.py`

```
main_menu.py
├── main() — главное меню
│   ├── _ensure_dependencies() → main_utils.py (CUDA backend, venv, pip)
│   ├── get_session_path() — выбор папки с моделями
│   └── choice "1" → run_model_single("FLUX 2", "flux2", Flux2Generator, ...)
│   └── choice "2" → run_model_single("KREA2 TURBO", "krea2", KreaGenerator, ...)
│   └── choice "3" → run_model_test() → model_test.py (ручной тест)
```

---

## 2. Сканирование папки: `main_menu.py::scan_models_for_menu()`

```python
# main_menu.py:142
def scan_models_for_menu(folder, verbose=True):
    safetensors = sorted(p.glob("*.safetensors"))
    # Параллельный скан через CPU-пул
    probed = list(get_probe_pool().map(_one, safetensors))
    for st, entry in probed:
        mt = entry.get("model_type", "")
        if mt in ("flux2", "krea2"):
            filtered.append((st, mt, entry))
```

---

## 3. Ядро детекции: `model_detector.py` → `model_probe.py`

```python
# model_detector.py:84 — фасад
def detect_model_type(model_path):
    with model_path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    suffixes, shapes = fingerprint(hdr)          # ← один проход по заголовку
    mt = detect_from_fingerprint(suffixes, shapes)  # ← rules matching
    return mt or _detect_legacy(hdr, name)       # ← fallback
```

---

## 4. Fingerprint: `model_probe.py::fingerprint()`

```python
# model_probe.py:56
def fingerprint(hdr):
    pfx, pfx_len = _normalize_prefix(keys)  # ищет model./diffusion_model./net./model.
    suffixes = set()
    for k in keys:
        if k.startswith(pfx):
            s = k[pfx_len:] if pfx else k
            suffixes.add(s)
            shapes[s] = hdr[k]["shape"]
    return suffixes, shapes
```

---

## 5. Rules matching: `model_probe.py::RULES`

```python
# model_probe.py:84 — правила детекции (priority-based)
RULES = [
    dict(id="flux2", priority=95, all=("double_stream_modulation_img.",)),
    dict(id="krea2", priority=90, all=("txtfusion.", "mod.lin")),
    dict(id="flux", priority=70, all=("double_blocks.", "single_blocks.")),
    dict(id="sdxl", priority=65, all=("input_blocks.", "output_blocks.", "middle_block.")),
    # ... flux3, sd3, wan, qwen_image, lumina, zimage, pid, moss, fibo, chroma
]
```

---

## 6. Pre-flight verdict: `model_test.py::probe_one()`

```python
# main_menu.py:337 — перед запуском FLUX2/KREA2
def run_model_single(...):
    section("PRE-FLIGHT VERDICT", "🔬")
    from model_test import probe_one
    probe_one(model_path)
    # → model_test.py::probe_one() → probe_file(detect=True)
    # → fingerprint + rules → LOADER_MAP вердикт
    # → VRAM estimate (BF16)
    # → HF cache check
```

---

## 7. Генераторы: `flux2_generator.py` / `krea_generator.py`

```
flux2_generator.py::Flux2Generator
├── __init__() — резолв пути модели, определение base/distilled
├── _build_pipeline()
│   ├── Flux2Transformer2DModel.from_config(REPO)
│   ├── load_state_dict(bf16_checkpoint)
│   ├── enable_layerwise_casting(fp8→bf16)
│   ├── GPU 0: Transformer + VAE
│   └── GPU 1: Qwen3-8B TE (NF4)
└── generate() — цикл генерации с embed-cache на GPU1

krea_generator.py::KreaGenerator
├── __init__() — резолв пути, turbo vs raw по metadata
├── _build_pipeline()
│   ├── Krea2Transformer2DModel.from_single_file()
│   ├── enable_layerwise_casting(fp8→bf16)
│   ├── GPU 0: Transformer + Qwen-Image VAE
│   └── GPU 1: Qwen3-VL-4B TE
└── generate() — encode_prompt на GPU1 → перенос на GPU0 → генерация
```

---

## 8. Сохранение: `saves.py::ImageSaver`

```python
# saves.py
class ImageSaver:
    def save_image(self, image, prompt, model_name, seed, ...):
        # PNG с Comment metadata / JPEG / WEBP
        # Имя: {timestamp}_{seed_short}.png
        # Вызывается из flux2_generator.py (через CPU-пул)
        # и из krea_generator.py (синхронно)
```

---

---

## Правила детекции (RULES)

### Приоритеты

| ID | Приоритет | Условие | Маркер |
|----|-----------|---------|--------|
| flux2 | 95 | `all=("double_stream_modulation_img.", "double_stream_modulation_txt.")` | Вынесенная модуляция потоков |
| krea2 | 92 | `all=("txtfusion.", "last.modulation.")` | txtfusion + modulation |
| flux | 70 | `all=("double_blocks.", "single_blocks.")` | Классическая FLUX.1 |
| sdxl | 65 | `all=("input_blocks.", "output_blocks.", "middle_block.")` | SDXL |

### Почему KREA2 раньше не определялся

**Проблема:** старое правило требовало `mod.lin`, но в KREA2-чекпоинтах ключ `last.modulation.lin.weight`.

```python
# БЫЛО (не работало):
dict(id="krea2", priority=90, all=("txtfusion.", "mod.lin"))

# СТАЛО (работает):
dict(id="krea2", priority=92, all=("txtfusion.", "last.modulation."))
```

**Результат тестирования:**

| Сценарий | Результат |
|----------|-----------|
| KREA2 checkpoint (`txtfusion.` + `last.modulation.lin`) | **krea2** ✓ |
| FLUX2 FP8 (BFL, `double_stream_modulation_img/txt`) | **flux2** ✓ |
| FLUX.1 (dev, `double_blocks.` + `single_blocks.`) | **flux** ✓ |
| FLUX2 diffusers (`double_stream_modulation_img.linear`) | **flux2** ✓ |

FLUX.1 правило **не срабатывает** на KREA2 — у KREA2 `blocks.` а не `double_blocks.`/`single_blocks.`.

### Имя файла больше не участвует в детекции

```python
# БЫЛО (model_detector.py):
return mt or _detect_legacy(hdr, model_path.name.lower()) or "unknown"

# СТАЛО:
return mt or _detect_legacy(hdr, "") or "unknown"
```

Legacy fallback теперь использует только ключи, не имя файла.

---

## Ключевые точки детекции

| # | Модуль | Функция | Что делает |
|---|--------|---------|------------|
| 1 | `main_menu.py` | `scan_models_for_menu()` | Фильтрация папки по model_type |
| 2 | `model_probe.py` | `fingerprint()` | Один проход по заголовку → суффиксы+shapes |
| 3 | `model_probe.py` | `detect_from_fingerprint()` | Rules matching (priority-based) |
| 4 | `model_probe.py` | `detect_quant_from_header()` | FP8/NF4 по dtype тензоров |
| 5 | `model_probe.py` | `_detect_legacy()` | Fallback по имени файла |
| 6 | `model_test.py` | `probe_one()` | Pre-flight verdict перед запуском |
| 7 | `model_test.py` | `LOADER_MAP` | Какой загрузчик/пайплайн/TE использовать |
| 8 | `model_test.py` | `estimate_bf16_gb()` | VRAM estimate в BF16 |
| 9 | `model_test.py` | `check_hf_cache()` | Offline готовность компонентов |
| 10 | `flux2_generator.py` | `_build_pipeline()` | GPU 0: Transformer+VAE, GPU 1: TE |
| 11 | `krea_generator.py` | `_build_pipeline()` | GPU 0: Transformer+VAE, GPU 1: TE |
| 12 | `saves.py` | `ImageSaver.save_image()` | Сохранение с метаданными |

---

## Файлы проекта

| Файл | Роль |
|------|------|
| `main_menu.py` | CLI меню, авто-установка зависимостей, сканирование папки |
| `model_detector.py` | Фасад детекции (объединяет model_probe + model_keys) |
| `model_probe.py` | Ядро: fingerprint, rules matching, quant detection |
| `model_keys.py` | Анализ state_dict, remapping ключей, dtype utils |
| `model_test.py` | Pre-flight verdict, VRAM estimate, HF cache check |
| `main_utils.py` | CUDA backend detection, venv, pip/uv установка |
| `flux2_generator.py` | FLUX.2 Klein pipeline (2x GPU, FP8→BF16) |
| `krea_generator.py` | Krea2 Turbo pipeline (2x GPU, FP8→BF16) |
| `saves.py` | ImageSaver — сохранение изображений с метаданными |
| `run.py` | Worker engine — запуск генерации через AppConfig |
| `app_config.py` | Централизованная конфигурация |
| `config_loader.py` | Загрузка и валидация JSON конфигов |

---

## Потребители

```python
# Импорт из model_detector (публичный API)
from model_detector import (
    probe_file,       # инвентаризация + детекция
    probe_gpu,        # FP8 scaled_mm тест
    detect_model_type, # convenience wrapper
    detect_quantization,
    detect_sdxl_from_weights,
    parse_dtype,
    get_auto_dtype,
    RULES,
    fingerprint,
)

# Потребители импортируют ОТСЮДА
from model_detector import probe_file, detect_sdxl_from_weights, parse_dtype, get_auto_dtype
```

---

## Fallback цепочка

```
1. fingerprint() → суффиксы+shapes
2. detect_from_fingerprint() → RULES matching (priority-based)
3. _detect_legacy() → имя файла + простые сигнатуры ключей
4. "unknown"
```

## Quant detection цепочка

```
1. detect_quant_from_header() → по dtype тензоров (F8_E4M3, F8_E5M2, NF4, I8)
2. НЕ по имени ключей (scale_keys — только подсказка, не доказательство)
```
