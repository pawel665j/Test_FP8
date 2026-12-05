# 🧈 ХРЕНЬ НА ПОСТНОМ МАСЛЕ 🧈

**FLUX 2 + KREA2 TURBO** — standalone runner (NO FORGE, NO COMFYUI)

2x GPU 16GB FP8 | Blackwell (sm_120) | CUDA 13.2 | Python 3.12

---

## 🚀 Быстрый старт

```powershell
# 1. Запуск (автоматически создаст .venv и установит зависимости)
run.bat

# Или вручную:
uv venv .venv
.venv\Scripts\python.exe main_menu.py
```

**При первом запуске `main_menu.py` автоматически:**
1. Определяет GPU (Blackwell sm_120 → cu132)
2. Проверяет `torch==2.15.0+cu132` и `torchvision==0.29.2+cu132`
3. Устанавливает зависимости через `uv sync` или `pip`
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
│  ├── FLUX.2 Klein Transformer (FP8 storage)        │
│  │   └── enable_layerwise_casting(fp8→bf16)        │
│  └── VAE (BF16, AutoencoderKLFlux2)                │
├─────────────────────────────────────────────────────┤
│  GPU 1 (RTX 5060 Ti 16GB)                           │
│  ├── Qwen3-8B Text Encoder (NF4 quantized)         │
│  └── [опционально] Qwen2-VL 4B (Krea2)             │
└─────────────────────────────────────────────────────┘
```

### VRAM usage

| Модель | GPU 0 | GPU 1 |
|--------|-------|-------|
| **FLUX.2 Klein** | ~12 GB (FP8 DiT + VAE) | ~6 GB (NF4 TE) |
| **Krea2 Turbo** | ~10 GB (FP8 SingleStreamDiT) | ~8 GB (Qwen2-VL + VAE) |

---

## 📂 Структура

```
S:/test/
├── main_menu.py          # Главное меню + авто-установка зависимостей
├── main_utils.py         # CUDA detection, GPU info, venv creation
├── run.bat               # Стартовый скрипт (создаёт .venv)
├── flux2_generator.py    # FLUX.2 Klein pipeline (2x GPU)
├── krea_generator.py     # Krea2 Turbo pipeline (2x GPU)
├── model_test.py         # Probe safetensors + вердикт + HF cache check
├── model_detector.py     # Fingerprint detector (flux2/krea2/flux/sdxl)
├── model_probe.py        # FP8 scaled_mm GPU test
├── download_klein_components.py  # Одноразовый download HF компонентов
├── pyproject.toml        # Зависимости (uv)
├── requirements.txt      # Зависимости (pip)
├── configs/              # JSON конфиги моделей
└── models/               # .safetensors файлы
```

---

## 🔧 Меню

```
  1 - FLUX 2.0 (FP4 mixed / FP8, 2x GPU)
  2 - Krea2 Turbo (FP8, 2x GPU, 8 steps)
  3 - Тест модели (probe safetensors)
  0 - Очистить кэш моделей
  9 - Выход
```

### Пункт 3: Тест модели

| Подпункт | Описание |
|----------|----------|
| **1** | Probe одного файла: архитектура, квантизация, вердикт (loader/pipeline/TE), VRAM estimate, HF cache check |
| **2** | Batch probe всех файлов + `probe_report.json` |
| **3** | GPU FP8 test (`scaled_mm` tensorwise/rowwise/bias) |
| **4** | Полный аудит (файлы + GPU) в один JSON |

**Pre-flight verdict:** перед запуском FLUX.2/Krea2 автоматически показывает:
- Архитектура (flux2/krea2/flux/sdxl)
- Рекомендуемый загрузчик (`Flux2Transformer2DModel` vs `FluxTransformer2DModel`)
- VRAM estimate (предупреждение если >16GB)
- HF cache status (готовы ли компоненты для offline-загрузки)

---

## ⚙️ Конфигурация

### FLUX.2 Klein параметры

```json
{
  "generation": {
    "width": 832,
    "height": 1216,
    "num_steps": 28,
    "guidance_scale": 3.5,
    "num_images": 1,
    "seed": null
  }
}
```

- **Steps:** 28–50 (base модель, не дистиллированная)
- **CFG:** 3.5–4.5 (настоящий CFG с негативным промптом)
- **Resolution:** 832×1216 (модель обучена на 1024)

### Krea2 Turbo параметры

```json
{
  "generation": {
    "width": 1024,
    "height": 1024,
    "num_steps": 8,
    "guidance_scale": 0.0
  }
}
```

- Turbo режим: 8 steps, CFG=0.0, mu=1.15
- Raw режим не помещается на 2x16GB

---

## 🔍 Диагностика

### Проверка safetensors файла

```powershell
# Probe заголовка (без загрузки весов)
python probe.py S:/models/flux-2-klein-base-9b-fp8.safetensors

# Или через меню: пункт 3 → 1
```

**Ищет:**
- `double_stream_modulation_img` → flux2
- `txtfusion` + `mod.lin` → krea2
- `double_blocks` + `single_transformer_blocks` → flux
- dtype: `F8_E4M3` → fp8, `U8` + `weight_scale_2` → nvfp4

### Проверка GPU FP8

```powershell
# Меню: пункт 3 → 3
# Тестирует:
#   - tensorwise scaled_mm (scale_a, scale_b)
#   - rowwise scaled_mm (scale_a[M,1], scale_b[1,N])
#   - tensorwise с bias
```

### Проверка HF кэша

```powershell
# Меню: пункт 3 → 1 (автоматически для flux2)
# Проверяет наличие в ~/.cache/huggingface/hub:
#   - model_index.json
#   - transformer/config.json
#   - text_encoder/config.json
#   - vae/config.json
#   - tokenizer/tokenizer_config.json
#   - scheduler/scheduler_config.json
```

**Если что-то отсутствует:**
```powershell
python download_klein_components.py
```

---

## 🐛 Решение проблем

### `KeyError: 'time_in.in_layer.bias'`

**Причина:** используется `FluxTransformer2DModel` (FLUX.1) вместо `Flux2Transformer2DModel` (FLUX.2).

**Решение:** `flux2_generator.py` уже исправлен → `Flux2Transformer2DModel.from_single_file(config=REPO, subfolder='transformer')`.

### `torchvision` не устанавливается

**Причина:** `torchvision==0.29.2+cu132` нет на PyPI.

**Решение:** `main_menu.py` автоматически использует `--extra-index-url https://download.pytorch.org/whl/cu132`.

### `Flux2KleinPipeline` не найден

**Причина:** `diffusers < 0.37`.

**Решение:** `diffusers==0.43.0` в `pyproject.toml`.

### `CUDA out of memory`

**Причина:** BF16 weights 9B ≈ 18 GB не влезает в 16 GB.

**Решение:** `enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)` → хранение ~9.6 GB.

### Offline режим не работает

**Причина:** Нет компонентов в HF кэше.

**Решение:**
```powershell
python download_klein_components.py
```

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
