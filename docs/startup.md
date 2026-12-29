# ПУСК — Запуск и зависимости

## Поток запуска

```
run.bat
  └─ .venv\Scripts\python.exe main_menu.py
       └─ main_menu.py::main()  (main_menu.py:597)
            ├─ _ensure_dependencies()          (main_menu.py:554)
            │    ├─ ensure_venv()               → main_utils.py
            │    ├─ detect_cuda_backend()
            │    ├─ штамп .deps_ok.json
            │    ├─ audit_dependencies() → install_dependencies() при расхождениях
            │    └─ перезапуск в .venv, если sys.executable != venv_python
            ├─ setup_cpu()                     (cpu_workers.py)
            ├─ проверка torch.cuda.is_available()
            ├─ project_logo(), print_gpu_info(), вывод GPU/VRAM
            ├─ get_session_path()              (main_menu.py:125)
            ├─ set_models_dir(SESSION_MODEL_DIR)
            ├─ auto_create_configs_for_folder(SESSION_MODEL_DIR)
            ├─ если существует ui_simple.py:
            │    subprocess.Popen([python, ui_simple.py, "--folder", SESSION_MODEL_DIR])
            │    ожидание завершения (Ctrl+C = выход) → return
            └─ иначе консольное меню (цикл while True)
```

> ⚠️ Пока `ui_simple.py` лежит рядом с `main_menu.py`, после выбора папки `main()` запускает Web-UI и после его закрытия завершает работу. Консольное меню в этом случае недостижимо: по комментарию в коде откат к нему — удалить (или убрать из папки) `ui_simple.py`.

## run.bat

**Путь:** `S:/test/run.bat`

Единственная точка входа. Делает три вещи:
1. Создаёт `.venv` если нет (через `uv venv`, при отсутствии uv ставит uv)
2. Запускает `main_menu.py` через `.venv\Scripts\python.exe`
3. `pause` в конце — ожидание клавиши

Код батника не копируем — он обёртка. Логика в Python.

## main_menu.py::main()

**Путь:** `main_menu.py:597`

```python
def main():
    _ensure_dependencies()            # main_menu.py:554 — зависимости
    setup_cpu()                       # cpu_workers.py — CPU-пул
    # проверка torch.cuda.is_available(), иначе sys.exit(1)
    project_logo()                    # colors.py
    print_gpu_info()                  # main_utils.py — GPU/VRAM
    get_session_path()                # выбор папки + история
    set_models_dir(SESSION_MODEL_DIR)
    auto_create_configs_for_folder(SESSION_MODEL_DIR)
    if (Path(__file__).parent / "ui_simple.py").is_file():
        # subprocess.Popen([sys.executable, ui_simple.py, "--folder", ...])
        # _p.wait(); return
    while True:
        # консольное меню (если ui_simple.py нет)
```

## _ensure_dependencies()

**Путь:** `main_menu.py:554` → `main_utils.py`

```
_ensure_dependencies()
  ├─ ensure_venv()              — создаёт .venv если нет
  ├─ detect_cuda_backend()      — cu132 / cpu (nvidia-smi → torch.cuda)
  ├─ .deps_ok.json stamp        — sha256 от backend + CRITICAL_PACKAGES + TORCH_VERSIONS + mtime python в .venv
  ├─ audit_dependencies()       — проверка каждой версии (SpecifierSet)
  ├─ install_dependencies()     — точечная доустановка (uv pip / pip) + повторный аудит + smoke-import
  ├─ import_smoke_test()        — проверка импортов критичных модулей
  └─ Перезапуск в .venv         — если sys.executable != venv_python
```

Если штамп `.deps_ok.json` совпадает с текущим расчётом, субпроцесс аудита пропускается.

## main_utils.py

**Путь:** `main_utils.py`

| Функция | Что делает |
|---------|-----------|
| `ensure_venv()` | Создаёт `.venv` через `uv venv` или fallback `python -m venv` |
| `detect_cuda_backend()` | `cu132`, если nvidia-smi показывает CUDA ≥ 12.8 (или torch видит compute capability ≥ 9); иначе `cpu` |
| `audit_dependencies()` | Сравнивает установленные версии с `CRITICAL_PACKAGES` + `TORCH_VERSIONS` |
| `install_requirements()` | `uv pip install` или `pip install`; torch/torchvision отдельно с `--index-url https://download.pytorch.org/whl/cu132`, остальные с `--extra-index-url` |
| `install_dependencies()` | аудит → установка → повторный аудит → `import_smoke_test()` |
| `import_smoke_test()` | Smoke-import в целевом python: diffusers, transformers, safetensors, huggingface_hub, torch и др. |
| `get_installed_versions()` | Запрашивает версии у целевого python subprocess |
| `get_torch_packages()` | Возвращает `(torch, torchvision)` для backend (`cu132` / `cpu`) |

## Пины зависимостей

**Источник:** `main_utils.py::CRITICAL_PACKAGES` + `TORCH_VERSIONS`

| Пакет | Требование |
|-------|-----------|
| diffusers | ==0.43.0 |
| transformers | ==5.24.1 |
| bitsandbytes | ==0.50.2 |
| torch (cu132) | ==2.15.0+cu132 |
| torchvision (cu132) | ==0.29.2+cu132 |
| torch (cpu) | ==2.5.1 |
| torchvision (cpu) | ==0.20.1 |
| safetensors | >=0.8.0 |
| accelerate | >=1.1.0 |
| huggingface_hub | >=1.32.0,<3.0 |
| tokenizers | >=0.23.1,<0.24.0 |
| peft | >=0.17.0 |
| gguf | >=0.10.0 |
| sentencepiece | >=0.1.91,!=0.1.92 |
| protobuf | >=3.20.3 |
| pydantic | >=2.14.0 |
| fastapi | >=0.109.0 |
| starlette | >=0.36.0 |
| piexif | >=1.1.3 |

## get_session_path()

**Путь:** `main_menu.py:125`

Выбор папки с моделями. История из `.model_history.json` (до 10 папок); при входе `_PROBE_CACHE.clear()`. В списке истории для каждой папки показывается число найденных FLUX2/KREA2. Можно выбрать номер из истории или указать другой путь; путь принимается, если в папке найдены модели `flux2`/`krea2`. Выбранная папка поднимается в начало истории.

## Главное меню (консольный режим)

**Путь:** `main_menu.py:635`

| Кнопка | Вызов |
|--------|-------|
| 1 | `run_model_single("FLUX 2", "flux2", Flux2Generator, 20, 3.5)` |
| 2 | `run_model_single("KREA2 TURBO", "krea2", KreaGenerator, 8, 0.0)` |
| 3 | `model_test.run_model_test(SESSION_MODEL_DIR)` |
| 0 | `clear_model_cache()` |
| 9 | break |

`run_model_single` находится в `main_menu.py:395`.

## Web UI

Если рядом есть `ui_simple.py`, `main()` после выбора папки и автосоздания конфигов запускает его дочерним процессом:

```python
subprocess.Popen([sys.executable, str(_ui), "--folder", str(SESSION_MODEL_DIR)])
```

UI поднимается на `http://127.0.0.1:7862` (Gradio, `inbrowser=True`). Процесс `main_menu.py` ждёт завершения UI; Ctrl+C в консоли — выход.

## Импортная цепочка запуска

```
main_menu.py
  ├─ from main_utils import detect_cuda_backend, ensure_venv, install_dependencies, print_gpu_info, audit_dependencies
  ├─ from cpu_workers import setup_cpu, get_probe_pool
  ├─ from model_detector import probe_file
  ├─ from model_test import probe_one, run_model_test
  ├─ from model_cache import _LOADER_CACHE, get, evict_all
  ├─ from session_store import save, load
  ├─ from normalize_configs import set_models_dir, auto_create_configs_for_folder
  ├─ from config_defaults import CONFIGS_DIR, preset_for, is_converted, SIZES, resolve, print_params
  ├─ from config_loader import load_config
  ├─ from app_config import AppConfig
  ├─ from flux2_generator import Flux2Generator
  ├─ from krea_generator import KreaGenerator
  ├─ from saves import ImageSaver
  ├─ from monitor import SystemMonitor
  └─ from colors import section, info, success, warning, error
```

## Другие документы

| Документ | Тема |
|----------|------|
| `generation_flux2.md` | Генерация FLUX.2 Klein: загрузка, FP8 native/fallback, генерация |
| `generation_krea2.md` | Генерация Krea2: загрузка W8A8, генерация |
| `test_model.md` | Probe safetensors, вердикт, GPU FP8 тест |
| `configs.md` | Конфиги: автосоздание, нормализация, резолв параметров |
| `cache.md` | Кэш генераторов и сессии |
| `search.md` | Детекция моделей: fingerprint → RULES |
| `TODO_seed_stuck.md` | Открытый вопрос: залипание картинок Krea2 без сида |
