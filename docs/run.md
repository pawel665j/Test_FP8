# ПУСК — Запуск и зависимости

## Поток запуска

```
run.bat
  └─ .venv\Scripts\python.exe main_menu.py
       └─ main_menu.py::main()
           ├─ _ensure_dependencies()  → main_utils.py
           ├─ setup_cpu()
           ├─ print_gpu_info()
           ├─ get_session_path()
           ├─ set_models_dir()
           ├─ auto_create_configs_for_folder()
           └─ Главное меню (цикл)
```

## run.bat

**Путь:** `S:/test/run.bat`

Единственная точка входа. Делает три вещи:
1. Создаёт `.venv` если нет (через `uv venv`)
2. Запускает `main_menu.py` через `.venv\Scripts\python.exe`
3. `pause` в конце — ожидание клавиши

Код батника не копируем — он обёртка. Логика в Python.

## main_menu.py::main()

**Путь:** `main_menu.py:595`

```python
def main():
    _ensure_dependencies()          # main_utils.py — зависимости
    setup_cpu()                     # cpu_workers.py — CPU-пул
    print_gpu_info()               # main_utils.py — GPU/VRAM
    get_session_path()             # выбор папки + история
    set_models_dir()               # normalize_configs.py
    auto_create_configs_for_folder()  # normalize_configs.py
    while True:                    # Главное меню
```

## _ensure_dependencies()

**Путь:** `main_menu.py:585` → `main_utils.py`

```
_ensure_dependencies()
  ├─ ensure_venv()              — создаёт .venv если нет
  ├─ detect_cuda_backend()      — cu132 / cpu (nvidia-smi → sm_*)
  ├─ .deps_ok.json stamp        — хэш от backend+пинов+mtime; пропуск если совпадает
  ├─ audit_dependencies()       — проверка каждой версии (SpecifierSet)
  ├─ install_dependencies()     — точечная доустановка (uv/pip)
  ├─ import_smoke_test()        — проверка импортов критичных модулей
  └─ Перезапуск в .venv         — если sys.executable != venv_python
```

## main_utils.py

**Путь:** `main_utils.py`

| Функция | Что делает |
|---------|-----------|
| `ensure_venv()` | Создаёт `.venv` через `uv venv` или fallback `python -m venv` |
| `detect_cuda_backend()` | cu132 если CUDA ≥ 13 или sm ≥ 9, иначе cpu |
| `audit_dependencies()` | Сравнивает installed versions с пинами из CRITICAL_PACKAGES |
| `install_dependencies()` | `uv pip install` или `pip install`, torch через `--index-url cu132` |
| `import_smoke_test()` | Smoke-import: diffusers, transformers, safetensors, huggingface_hub, torch |
| `get_installed_versions()` | Запрашивает версии у целевого python subprocess |
| `install_requirements()` | Разделяет torch/не-torch, разные флаги индекса |

## Пины зависимостей

**Источник:** `main_utils.py::CRITICAL_PACKAGES` + `TORCH_VERSIONS`

| Пакет | Требование |
|-------|-----------|
| diffusers | ==0.43.0 |
| transformers | ==5.24.1 |
| bitsandbytes | ==0.50.2 |
| torch | ==2.15.0+cu132 |
| torchvision | ==0.29.2+cu132 |
| safetensors | >=0.8.0 |
| accelerate | >=1.1.0 |
| huggingface_hub | >=1.32.0,<3.0 |

## get_session_path()

**Путь:** `main_menu.py:115`

Выбор папки с моделями. История из `.model_history.json` (до 10 папок). При смене — очистка `_PROBE_CACHE`.

## Главное меню

**Путь:** `main_menu.py:610`

| Кнопка | Вызов |
|--------|-------|
| 1 | `run_model_single("FLUX 2", "flux2", Flux2Generator, 20, 3.5)` |
| 2 | `run_model_single("KREA2 TURBO", "krea2", KreaGenerator, 8, 0.0)` |
| 3 | `model_test.run_model_test()` |
| 0 | `clear_model_cache()` |
| 9 | break |

## Импортная цепочка запуска

```
main_menu.py
  ├─ from main_utils import ensure_venv, detect_cuda_backend, audit_dependencies, install_dependencies, get_torch_packages, print_gpu_info
  ├─ from cpu_workers import setup_cpu, get_probe_pool
  ├─ from model_detector import probe_file
  ├─ from model_test import probe_one, run_model_test
  ├─ from model_cache import get, evict_all
  ├─ from session_store import save, load
  ├─ from normalize_configs import set_models_dir, auto_create_configs_for_folder
  ├─ from config_defaults import CONFIGS_DIR, preset_for, resolve, print_params
  ├─ from config_loader import load_config
  ├─ from app_config import AppConfig
  ├─ from flux2_generator import Flux2Generator
  ├─ from krea_generator import KreaGenerator
  ├─ from saves import ImageSaver
  ├─ from monitor import SystemMonitor
  └─ from colors import section, info, success, warning, error
```

## Страницы сети

| Документ | Тема |
|----------|------|
| `пуск.md` | Запуск: run.bat → main_menu.py → зависимости → меню |
| `architecture.md` | Детекция моделей: fingerprint → rules → генерация |
