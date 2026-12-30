# 🧈 ХРЕНЬ НА ПОСТНОМ МАСЛЕ 🧈

**FLUX 2 + KREA2 TURBO** — standalone runner (NO FORGE, NO COMFYUI)

2x GPU 16GB FP8 | Blackwell (sm_120) | CUDA 13.2 | Python 3.12

---

## 📁 Структура

- **`samples/`** — старые, тестовые, прототипы и нереализованные скрипты.
  Не удалять до завершения проекта — используются для референса и планирования.
  Папка не отслеживается в git (`.gitignore`), но файлы остаются локально.
- **Корень** — только код, импортируемый проектом или entry points (`__main__`).

## 🚀 Быстрый старт

```powershell
# 1. Запуск (автоматически создаст .venv и установит зависимости)
run.bat

# Или вручную:
uv venv .venv
.venv\Scripts\python.exe main_menu.py

# Web UI (опционально)
.venv\Scripts\python.exe ui_simple.py --folder S:/test/models   → http://127.0.0.1:7862
```

**При первом запуске `main_menu.py` автоматически:**
1. Определяет GPU (Blackwell sm_120 → cu132)
2. Проверяет `torch==2.15.0+cu132` и `torchvision==0.29.2+cu132`
3. Устанавливает недостающие зависимости через `uv pip install` или `pip`
4. Показывает VRAM и рекомендует backend

---

## 📋 Требования

| Компонент | Версия | Примечание |
|-----------|--------|------------|
| **GPU** | RTX 50xx (Blackwell, sm_120) | FP8 GEMM нативно |
| **CUDA** | 13.2+ | PyTorch 2.15+ |
| **Python** | 3.12 | |
| **torch** | 2.15.0+cu132 | **ТОЛЬКО** с PyTorch index |
| **torchvision** | 0.29.2+cu132 | **ТОЛЬКО** с PyTorch index |
| **diffusers** | 0.43.0 | Flux2KleinPipeline |
| **transformers** | 5.24.1 | Qwen2VL Krea2 support |
| **bitsandbytes** | 0.50.2 | sm_120 Blackwell |

> ⚠️ `torchvision==0.29.2+cu132` **не существует на PyPI**. Только `https://download.pytorch.org/whl/cu132`.

---

## 🎮 Архитектура 2x GPU

```
┌─────────────────────────────────────────────────────┐
│  GPU 0 (RTX 5060 Ti 16GB)                           │
│  ├── FLUX.2 Klein Transformer (FP8 native scaled_mm)│
│  │   └── fallback: enable_layerwise_casting(fp8→bf16)│
│  └── Krea2 Transformer (FP8 W8A8; часть блоков на   │
│      GPU1 при model.blocks_on_gpu1 > 0)             │
├─────────────────────────────────────────────────────┤
│  GPU 1 (RTX 5060 Ti 16GB)                           │
│  ├── FLUX.2: AutoencoderKLFlux2 (BF16) +            │
│  │          Qwen3-8B Text Encoder (NF4)             │
│  └── Krea2: AutoencoderKLQwenImage (BF16) +         │
│             Qwen3-VL-4B Text Encoder (BF16)         │
└─────────────────────────────────────────────────────┘
```

### VRAM usage (оценочно)

| Модель | GPU 0 | GPU 1 |
|--------|-------|-------|
| **FLUX.2 Klein** | ~9–10 GB (FP8 DiT) | ~8 GB (NF4 TE + VAE BF16) |
| **Krea2 Turbo** | ~10 GB (FP8 W8A8 DiT) | ~10 GB (Qwen3-VL-4B + VAE BF16) |

Точная раскладка и декод VAE — в `docs/generation_flux2.md` и `docs/generation_krea2.md`.

**Зачем так:** VAE и текстовый энкодер вынесены на GPU 1 для экономии VRAM GPU 0 под трансформер — на одной карте с VAE всё не умещалось (OOM). У Krea2 на GPU 0 остаются только веса DiT; изображения до 3.63 Мп помещаются впритык к 16 ГБ (Web-UI блокирует размер больше 3.63 Мп).

---

## 📂 Структура проекта

```
S:/test/
├── main_menu.py          # Главное меню + авто-установка зависимостей (или запуск ui_simple.py)
├── main_utils.py         # CUDA detection, GPU info, venv, установка зависимостей
├── run.bat               # Стартовый скрипт (создаёт .venv)
├── ui_simple.py          # Web UI (Gradio) → http://127.0.0.1:7862
├── flux2_generator.py    # FLUX.2 Klein pipeline (2x GPU)
├── flux2_fp8_native.py   # FLUX.2 native FP8 загрузка (Blackwell)
├── krea_generator.py     # Krea2 Turbo pipeline (2x GPU)
├── krea2_fp8_native.py   # Krea2 W8A8 native загрузчик и custom forward
├── quant_loader.py       # split_recipes + inject FP8/NVFP4 Linear
├── quant_runtime.py      # NVFP4Linear / build_linear
├── fp8_runtime.py        # FP8Linear + quantize_weight
├── convert_fp8_checkpoint.py # Remap FP8 checkpointов (native и деквант)
├── fp8_cast_fixer.py     # fp32 norm → bf16 после layerwise casting
├── blackwell_optimizer.py# FP8/BF16 утилиты для RTX 50xx (Blackwell)
│
├── model_detector.py     # Фасад детекции (model_probe + model_keys)
├── model_probe.py        # Fingerprint + RULES + quant detection
├── model_keys.py         # Анализ state_dict, remapping ключей, dtype utils
├── model_test.py         # Probe safetensors + вердикт + repo/HF cache check
├── model_cache.py        # Кэш загрузчиков/генераторов (process-level)
├── model_variant.py      # Вариант модели (base/distilled/turbo): config → metadata
│
├── app_config.py         # Централизованная конфигурация приложения
├── config_loader.py      # Загрузка и валидация JSON конфигов
├── config_defaults.py    # Пресеты, дефолты, resolve (session > config > preset)
├── normalize_configs.py  # Нормализация конфигов, авто-создание
├── session_store.py      # Сохранение/загрузка сессий (.session_params.json)
├── cpu_workers.py        # Авто-определение пулов потоков по железу
│
├── saves.py              # ImageSaver (PNG/JPEG/WEBP + metadata)
├── preview.py            # Превью изображений (Tk)
├── monitor.py            # SystemMonitor (CPU/RAM/GPU/VRAM)
├── colors.py             # Цветное форматирование вывода
├── png_info.py           # Чтение метаданных PNG/JPEG/WEBP (CLI)
├── validate_quant.py     # Оракул FP8/NVFP4 и дамп архитектуры чекпойнта
├── prompt.txt            # Текущий промпт
│
├── docs/                 # Документация
│   ├── startup.md        # Запуск, зависимости, Web UI
│   ├── generation_flux2.md
│   ├── generation_krea2.md
│   ├── test_model.md     # Probe safetensors, вердикт, GPU FP8 тест
│   ├── configs.md        # Конфигурация, пресеты, нормализация
│   ├── cache.md          # Кэш генераторов и сессии
│   ├── search.md         # Детекция моделей: fingerprint → RULES
│   └── TODO_seed_stuck.md
├── configs/              # JSON-конфиги моделей (контент автосоздаётся)
├── reports/              # Отчёты probe и метаданные моделей
├── samples/              # Образцы кода, сниппеты, аудиты (не в git)
├── .hwinfo.json          # Кэш информации о железе
├── .model_history.json   # История папок с моделями
├── .session_params.json  # Параметры текущей сессии
├── .deps_ok.json         # Штамп проверки зависимостей
├── pyproject.toml        # Зависимости (uv)
├── requirements.txt      # Зависимости (pip)
└── uv.lock               # Lock-файл uv
```

---

## 🔧 Меню

Консольное меню используется, если `ui_simple.py` отсутствует. При наличии `ui_simple.py` `main_menu.py` после выбора папки запускает Web-UI и после его закрытия завершается.

```
  1 - FLUX 2.0 (FP4 mixed / FP8, 2x GPU)
  2 - Krea2 Turbo (FP8, 2x GPU, 8 steps)
  3 - Тест модели (probe safetensors)
  0 - Очистить кэш моделей
  9 - Выход
```

### Web UI

```powershell
.venv\Scripts\python.exe ui_simple.py --folder S:/test/models
```

Открывает Gradio UI на `http://127.0.0.1:7862`.
- Автопереход из консоли (`main_menu.py`) после выбора папки — запускает `ui_simple.py --folder ...`
- Выбор модели из папки
- Настройка параметров (prompt, CFG, steps, seed, размер ×64)
- Генерация с live-превью
- Параметры только в памяти (конфиги/история/сессия не пишутся; при отсутствии конфига модели Web-UI может один раз создать шаблон через `auto_create_configs_for_folder`)

### Пункт 3: Тест модели

| Подпункт | Описание |
|----------|----------|
| **1** | Probe одного файла: архитектура, квантизация, рецепты, вердикт (loader/pipeline/TE), VRAM estimate, repo check (локальная папка / HF cache) |
| **2** | Batch probe всех файлов + `probe_report.json` (в текущей папке) |
| **3** | GPU FP8 test (`scaled_mm`: tensorwise / rowwise / bias + NVFP4/MXFP8 пробы) |
| **4** | Полный аудит (файлы + GPU) в один JSON |

**Pre-flight verdict:** перед запуском FLUX.2/Krea2 автоматически показывает:
- Архитектура (flux2/krea2/flux/sdxl)
- LOADER_MAP (справочно: загрузчик / пайплайн / TE)
- VRAM estimate (предупреждение если >16GB)
- Repo check: локальная папка репо, иначе HF cache (готовы ли компоненты для offline-загрузки)

---

## ⚙️ Конфигурация

### FLUX.2 Klein параметры

```json
{
  "generation": {
    "width": 832,
    "height": 1152,
    "num_steps": 32,
    "guidance_scale": 4.0,
    "num_images": 1,
    "seed": null,
    "max_sequence_length": 2048
  }
}
```

- **Пресеты `config_defaults`:** base — 32 шага / CFG 4.0 / 832×1152; distilled — 8 шагов / CFG 1.0 / 1024×1024.
- **Steps (base):** нормализация поднимает `<20` шагов до 32; **CFG (base):** `≤1.0` поднимается до 4.0 (CFG с негативным промптом).
- **Distilled:** CFG `>1.0` опускается до 1.0, шаги `>16` — до 8.
- **Resolution:** 832×1152 по умолчанию (модель обучена на 1024).
- **max_sequence_length:** 2048 по умолчанию (ключ `generation.max_sequence_length` читает генератор); при превышении промпт обрезается с предупреждением.

### Krea2 Turbo параметры

```json
{
  "generation": {
    "width": 832,
    "height": 1216,
    "num_steps": 8,
    "guidance_scale": 0.0
  }
}
```

- Turbo режим: 8 steps, CFG=0.0, mu=1.15; при `num_steps > 12` нормализация ставит 8.
- **max_sequence_length:** 512 по умолчанию (родной лимит Krea2Pipeline); `generation.max_sequence_length` читает и передаёт в `encode_prompt` KreaGenerator. Значение 2048 проверено: TE начинает обрабатывать 2048 токенов и генерация 896×1280 замедляется с ~25.8 до ~37.4 с.
- Вариант определяется: config → metadata (`krea2_is_distilled` / `is_distilled`) → `turbo` по умолчанию.

### CPU Workers — авто по железу

`cpu_workers.py` автоматически определяет размеры пулов потоков по формуле:

| Пул | Формула SSD | Формула NVMe | Формула HDD | Формула SATA SSD |
|-----|-------------|-------------|-------------|-----------------|
| **probe** (скан моделей) | `min(16, max(4, лог/4))` | `min(32, max(8, лог/2))` | `2` | `min(16, max(4, лог/4))` |
| **save** (PNG-сжатие) | `min(8, max(2, физ/4))` | `min(8, max(2, физ/4))` | `min(8, max(2, физ/4))` | `min(8, max(2, физ/4))` |
| **torch_threads** | `ядра_на_сокет` | `ядра_на_сокет` | `ядра_на_сокет` | `ядра_на_сокет` |

**Приоритет настройки:** явное число в конфиге > переменная окружения > auto

```json
"performance": {
  "workers": {"probe": "auto", "save": "auto", "torch_threads": "auto"},
  "batch_size": 1,
  "embed_cache": true
}
```

Вместо `"auto"` — любое число: `"save": 12`, `"torch_threads": 28`.

**Переменные окружения:** `FLUX_PROBE_WORKERS`, `FLUX_SAVE_WORKERS`, `FLUX_TORCH_THREADS`

> ⚠️ Больше потоков ≠ быстрее. PNG-сжатие редкое (картинки приходят раз в десятки секунд) — больше 8 просто простаивает. Probe на HDD больше 2 реально **вредит** (головка мечется). Auto — это потолок разумного, а не «все 56 ядер».

### `.hwinfo.json` — кэш железа

При первом запуске определяется тип диска (SSD/NVMe/HDD) и ядра на сокет через PowerShell. Результат кэшируется в `.hwinfo.json`.

**Когда удалять:** новый диск / перестановка CPU / автоопределение сломалось.

---

## 🔍 Диагностика

### Проверка safetensors файла

```powershell
# Probe заголовка одного файла (без загрузки весов), JSON в stdout
.venv\Scripts\python.exe model_probe.py --detect-file "S:\test\models\checkpoints\flux-2-klein-base-9b-fp8.safetensors"

# Или через меню: пункт 3 → 1 (model_test.py <папка с моделями>)
```

**Ищет:**
- `double_stream_modulation_img.` + `double_stream_modulation_txt.` → flux2
- `txtfusion.` + `last.modulation.` → krea2
- `double_blocks.` + `single_blocks.` / `single_transformer_blocks.` → flux
- dtype: `F8_E4M3` → fp8; `U8` + `weight_scale` + `weight_scale_2` → nvfp4

### Проверка GPU FP8

```powershell
# Меню: пункт 3 → 3
# Тестирует torch._scaled_mm:
#   - tensorwise (scale_a, scale_b)
#   - rowwise (scale_a[M,1], scale_b[1,N])
#   - tensorwise с bias
#   - NVFP4 block16 и MXFP8 block32 (пробы для sm_120)
```

---

## 🐛 Решение проблем

### `KeyError: 'time_in.in_layer.bias'`

**Причина:** используется `FluxTransformer2DModel` (FLUX.1) вместо `Flux2Transformer2DModel` (FLUX.2).

**Решение:** `flux2_generator.py` использует `Flux2Transformer2DModel` (`load_config` + `from_config` + загрузка весов через `flux2_fp8_native.load_transformer_fp8()` или `load_state_dict(assign=True)` в fallback), а не `FluxTransformer2DModel`.

### `torchvision` не устанавливается

**Причина:** `torchvision==0.29.2+cu132` нет на PyPI.

**Решение:** `main_menu.py` автоматически использует `--extra-index-url https://download.pytorch.org/whl/cu132`.

### `Flux2KleinPipeline` не найден

**Причина:** `diffusers < 0.37`.

**Решение:** `diffusers==0.43.0` в `pyproject.toml`.

### `CUDA out of memory`

**Причина:** BF16 weights 9B ≈ 18 GB не влезает в 16 GB.

**Решение:** на Blackwell используется native FP8 (`flux2_fp8_native.load_transformer_fp8()` → `torch._scaled_mm`); fallback при отсутствии FP8 — `enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)` (~9.6 GB хранения). VAE и TE вынесены на GPU 1.

---

## 📦 Установка зависимостей

### Автоматически (рекомендуется)

```powershell
run.bat
# Или:
python main_menu.py
```

### Вручную

```powershell
# 1. Создать venv
uv venv .venv

# 2. Установить зависимости
uv sync

# Или через pip:
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
```

### Проверка версий

```powershell
pip show torch torchvision diffusers transformers bitsandbytes
```

**Ожидаемые версии:**
- torch: `2.15.0+cu132`
- torchvision: `0.29.2+cu132`
- diffusers: `0.43.0`
- transformers: `5.24.1`
- bitsandbytes: `0.50.2`

---

## 📝 Лицензии

- **FLUX.2 Klein:** black-forest-labs (gated, примите лицензию на HuggingFace)
- **Qwen3-8B:** Apache 2.0
- **Этот проект:** MIT

---

## 🔗 Ресурсы

- [FLUX.2 Klein on HF](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)
- [diffusers Flux2KleinPipeline](https://huggingface.co/docs/diffusers/main/api/pipelines/flux2)
- [Blackwell FP8 GEMM](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
