#!/usr/bin/env python3
"""
🧈 ХРЕНЬ НА ПОСТНОМ МАСЛЕ 🧈
Главное меню — FLUX 2 + KREA2 TURBO, 2x GPU 16GB FP8.
Без Forge, без comfyui.
"""
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["PYTHONIOENCODING"] = "utf-8"

import torch
import logging

# Подавить предупреждение Triton (нет на Windows)
logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)
logging.getLogger("torch._dynamo").setLevel(logging.ERROR)
logging.getLogger("torch._inductor").setLevel(logging.ERROR)

from run import start_worker, _LOADER_CACHE
from config_loader import load_config, CONFIGS_DIR
from app_config import AppConfig
from flux2_generator import Flux2Generator
from krea_generator import KreaGenerator
from normalize_configs import set_models_dir, auto_create_configs_for_folder
from monitor import SystemMonitor
from main_utils import (
    detect_cuda_backend, get_torch_packages, ensure_venv,
    install_dependencies, print_gpu_info, audit_dependencies,
)
from colors import (
    project_logo, banner, section, success, error, warning, info,
    separator, Colors, cpu_info, ram_info, vram_info,
)

# ====== КОНСТАНТЫ ======
HISTORY_FILE = Path(__file__).parent / ".model_history.json"
SESSION_MODEL_DIR = None

# Кэш probe: (folder, mtime, size) -> list[(Path, model_type, entry)]
_PROBE_CACHE: dict[tuple, list] = {}


# ====== ИСТОРИЯ ПУТЕЙ ======
def load_history() -> list:
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return [p for p in data if Path(p).is_dir()]
        except Exception:
            pass
    return []


def save_history(paths: list):
    unique = []
    for p in paths:
        if p not in unique:
            unique.append(p)
    unique = unique[:10]
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(unique, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def get_session_path():
    global SESSION_MODEL_DIR
    # Очистка кэша при смене папки
    _PROBE_CACHE.clear()
    
    history = load_history()
    print(f"\n{'='*60}")
    print("  ВЫБОР ПАПКИ С МОДЕЛЯМИ")
    print(f"{'='*60}")
    if history:
        print("\n  История (введите номер или новый путь):")
        for i, p in enumerate(history):
            models_count = len(scan_models_for_menu(p, verbose=False))
            print(f"    {i} - {p} ({models_count} FLUX2/KREA2)")
        print(f"    {len(history)} - Указать другой путь...")
        choice = input("\n  Выбор: ").strip().strip('"')
        if choice.isdigit() and 0 <= int(choice) < len(history):
            SESSION_MODEL_DIR = history[int(choice)]
            print(f"[OK] Папка: {SESSION_MODEL_DIR}")
            history.remove(SESSION_MODEL_DIR)
            history.insert(0, SESSION_MODEL_DIR)
            save_history(history)
            return
    while True:
        path = input("\n[INIT] Укажите путь к папке с моделями: ").strip().strip('"')
        p = Path(path)
        if p.is_dir():
            models = scan_models_for_menu(str(p))
            if models:
                SESSION_MODEL_DIR = path
                print(f"[OK] Папка принята: {path} ({len(models)} FLUX2/KREA2)")
                history.insert(0, path)
                save_history(history)
                return
            else:
                print("[!] В этой папке нет FLUX 2 или KREA2 моделей.")
        else:
            print("[!] Папка не найдена. Проверьте путь.")


# ====== УТИЛИТЫ ======
def scan_folder(folder: str, ext: str) -> list:
    p = Path(folder)
    if not p.is_dir():
        return []
    return sorted(list(p.glob(ext)))


def scan_models_for_menu(folder: str, verbose: bool = True) -> list:
    """Сканирует папку и возвращает ТОЛЬКО FLUX 2 + KREA2 модели.
    Возвращает список кортежей: (Path, model_type, entry).
    Использует кэш по (path, mtime, size) чтобы не пересканировать.
    verbose=False — для истории (без info вывода).
    """
    from model_detector import probe_file

    p = Path(folder)
    if not p.is_dir():
        return []

    # Кэш: (folder, mtime, size) -> результат
    try:
        stat = p.stat()
        cache_key = (str(p.resolve()), stat.st_mtime, stat.st_size)
        if cache_key in _PROBE_CACHE:
            return _PROBE_CACHE[cache_key]
    except Exception:
        pass

    safetensors = sorted(p.glob("*.safetensors"))
    if not safetensors:
        return []

    filtered = []
    skipped = 0
    errors = 0
    for st in safetensors:
        # Пропускаем кэш конвертера (не настоящая модель)
        if "_bf16" in st.name:
            skipped += 1
            continue
        try:
            entry = probe_file(st, detect=True)
            mt = entry.get("model_type", "")
            if mt in ("flux2", "krea2"):
                filtered.append((st, mt, entry))
            else:
                skipped += 1
        except Exception:
            errors += 1

    if verbose and skipped > 0:
        info(f"Skipped {skipped} non-FLUX2/KREA2 models")
    if verbose and errors > 0:
        info(f"Errors on {errors} files (skipped)")

    # Сохраняем в кэш
    try:
        _PROBE_CACHE[cache_key] = filtered
    except Exception:
        pass

    return filtered


def select_item(items: list, label: str, size_unit: str = "GB") -> int:
    """Показывает список и возвращает индекс выбранного элемента.
    items: список кортежей (path, model_type, entry) или Path.
    size_unit: 'GB' для моделей, 'MB' для конфигов."""
    print(f"\n[>] {label}:")
    for i, item in enumerate(items):
        if isinstance(item, tuple) and len(item) >= 2:
            m = item[0]
            entry = item[2]
            size = entry.get("disk_gb", m.stat().st_size / 1024**3)
            print(f"    {i} - {m.name} ({size:.1f} {size_unit})")
        elif hasattr(item, 'stat'):
            size = item.stat().st_size / (1024**3 if size_unit == "GB" else 1024**2)
            unit = "GB" if size_unit == "GB" else "MB"
            print(f"    {i} - {item.name} ({size:.1f} {unit})")
        else:
            display = item.name if hasattr(item, 'name') else str(item)
            print(f"    {i} - {display}")

    while True:
        try:
            idx = int(input(f"  Введите номер (0-{len(items)-1}): "))
            if 0 <= idx < len(items):
                return idx
            print("  [!] Номер вне диапазона.")
        except ValueError:
            print("  [!] Введите целое число.")


def print_system_status():
    """Print complete system status including CPU, RAM, GPU, VRAM."""
    section("SYSTEM STATUS", "💻")
    monitor = SystemMonitor("cuda:0")
    cpu = monitor.get_cpu_info()
    cpu_info(cpu['usage_percent'])
    info(f"{cpu['cores_logical']} cores | {cpu['freq_mhz']:.0f} MHz" if cpu['freq_mhz'] else f"{cpu['cores_logical']} cores")
    ram = monitor.get_ram_info()
    ram_info(ram['used_gb'], ram['total_gb'])
    info(f"Swap: {ram['swap_used_gb']:.1f}/{ram['swap_total_gb']:.1f} GB")
    gpu = monitor.get_gpu_info()
    if gpu["available"]:
        info(f"GPU: {gpu['name']}")
    for i in range(torch.cuda.device_count()):
        vram = SystemMonitor(f"cuda:{i}").get_vram_info()
        vram_info(vram['allocated_gb'], vram['total_gb'])


# ====== ОБЩИЙ ГЕНЕРАТОР КОНФИГА ======
def make_config_template(model_path: Path, detector_type: str) -> dict:
    """Создаёт шаблон конфига для FLUX2 или KREA2.
    Значения соответствуют фактическим параметрам генератора.
    """
    is_base = "base" in model_path.name.lower()
    if detector_type == "flux2":
        return {
            "devices": {"generation": "cuda:0", "upscale": "cuda:1"},
            "model": {
                "models_dir": str(model_path.parent),
                "model_filename": model_path.name,
                "torch_dtype": "bfloat16",
                "use_safetensors": True
            },
            "generation": {
                "prompt": "professional portrait photo, detailed, 8k uhd",
                "negative_prompt": "",
                "width": 832,
                "height": 1216,
                "num_steps": 32 if is_base else 8,
                "guidance_scale": 4.0 if is_base else 1.0,
                "num_images": 1,
                "seed": None
            },
            "scheduler": {"type": "FlowMatchEulerDiscreteScheduler", "use_karras_sigmas": False},
            "output": {"output_dir": "S:/test/output/flux2", "format": "PNG", "quality": 100},
            "performance": {
                "enable_vae_slicing": True,
                "enable_vae_tiling": True,
                "enable_attention_slicing": False,
                "enable_cpu_offload": False,
                "enable_model_cpu_offload": False
            }
        }
    else:  # krea2
        return {
            "devices": {"generation": "cuda:0", "upscale": "cuda:1"},
            "model": {
                "models_dir": str(model_path.parent),
                "model_filename": model_path.name,
                "torch_dtype": "bfloat16",
                "use_safetensors": True
            },
            "generation": {
                "prompt": "professional portrait photo, detailed, 8k uhd",
                "negative_prompt": "",
                "width": 1024,
                "height": 1024,
                "num_steps": 8,
                "guidance_scale": 0.0,
                "num_images": 1,
                "seed": None
            },
            "scheduler": {"type": "FlowMatchEulerDiscreteScheduler", "use_karras_sigmas": False},
            "output": {"output_dir": "S:/test/output/krea2", "format": "PNG", "quality": 100},
            "performance": {
                "enable_vae_slicing": True,
                "enable_vae_tiling": True,
                "enable_attention_slicing": False,
                "enable_cpu_offload": False,
                "enable_model_cpu_offload": False
            }
        }


def ask_choice(prompt: str, allowed: set) -> str:
    """Спрашивает до валидного ответа. Пустой ввод НЕ запускает генерацию."""
    empty = 0
    while True:
        try:
            raw = input(prompt)
        except (EOFError, KeyboardInterrupt):
            warning("stdin закрыт/прервано → возврат в меню")
            return "0"
        choice = raw.strip()
        if choice in allowed:
            return choice
        if choice == "":
            empty += 1
            print(f"  [DEBUG] пустой ввод #{empty}, closed={sys.stdin.closed}")
            if empty >= 3:
                error("stdin не отвечает → возврат в меню без повтора")
                return "0"
        else:
            warning(f"Неверный ввод: {choice!r}. Нужно 0 или 1.")


# ====== ОБЩИЙ ЗАПУСК МОДЕЛИ ======
def run_model_single(model_type: str, detector_type: str, generator_class, default_steps: int, default_cfg: float):
    """Общий паттерн запуска FLUX2 или KREA2.
    
    Args:
        model_type: "FLUX 2" или "KREA2 TURBO" (для отображения)
        detector_type: "flux2" или "krea2" (для model_detector)
        generator_class: Flux2Generator или KreaGenerator
        default_steps: шаги по умолчанию (20 для FLUX2, 8 для KREA2)
        default_cfg: guidance_scale по умолчанию (3.5 для FLUX2, 0.0 для KREA2)
    """
    section(f"{model_type} MODE", "⚡")

    # 1. Выбор модели из найденных
    models = scan_models_for_menu(str(SESSION_MODEL_DIR))
    filtered = [(p, mt, e) for p, mt, e in models if mt == detector_type]

    if not filtered:
        error(f"{model_type} модели не найдены в текущей папке")
        return

    m_idx = select_item(filtered, f"Выберите {model_type} модель")
    model_path, _, _ = filtered[m_idx]
    info(f"Выбрана: {model_path.name}")

    # ── Pre-flight verdict: архитектура + загрузчик + предупреждение ──
    section("PRE-FLIGHT VERDICT", "🔬")
    from model_test import probe_one
    probe_one(model_path)

    # 2. Выбор конфига
    configs_dir = CONFIGS_DIR
    if model_type == "FLUX 2":
        configs = sorted({c for p in ("*flux2*.json", "*flux-2*.json") for c in configs_dir.glob(p) if "_presets" not in c.name})
    else:
        configs = [c for c in configs_dir.glob("*krea*.json") if "_presets" not in c.name]

    if not configs:
        info(f"No {model_type} config found. Creating template...")
        cfg_name = f"{prefix}_config.json"
        default_cfg_path = configs_dir / cfg_name
        default_cfg_path.parent.mkdir(parents=True, exist_ok=True)
        template = make_config_template(model_path, detector_type)
        with open(default_cfg_path, "w", encoding="utf-8") as f:
            json.dump(template, f, indent=2, ensure_ascii=False)
        configs = [default_cfg_path]

    info("Available configs:")
    for i, cfg in enumerate(configs):
        print(f"    {i} - {cfg.name}")
    print(f"    {len(configs)} - Ввести путь вручную")
    choice = input("  Выберите конфиг (0 по умолчанию): ").strip()

    if choice.isdigit() and 0 <= int(choice) < len(configs):
        config_path = str(configs[int(choice)])
    elif choice.isdigit() and int(choice) == len(configs):
        config_path = input("  Путь к JSON: ").strip().strip('"')
        if not Path(config_path).exists():
            warning("Файл не найден. Использую первый из списка.")
            config_path = str(configs[0])
    else:
        config_path = str(configs[0])

    # Подменяем пути ДО создания AppConfig, чтобы validate_config не упал
    app_config = AppConfig(config_path)
    app_config.raw_config["model"]["models_dir"] = str(model_path.parent)
    app_config.raw_config["model"]["model_filename"] = model_path.name

    # Авто-пресет: base → 32/4.0, distilled → 8/1.0 (мягко — только если ключа нет)
    is_base_model = "base" in model_path.name.lower()
    if model_type == "FLUX 2":
        gen = app_config.raw_config["generation"]
        if is_base_model:
            if "num_steps" not in gen:
                gen["num_steps"] = 32
                info("Пресет: base 32/4.0 (num_steps из конфига)")
            elif gen["num_steps"] != 32:
                info(f"Пресет base: конфиг {gen['num_steps']} → пресет 32")
            if "guidance_scale" not in gen:
                gen["guidance_scale"] = 4.0
            elif gen["guidance_scale"] != 4.0:
                info(f"Пресет base: конфиг {gen['guidance_scale']} → пресет 4.0")
        else:
            if "num_steps" not in gen:
                gen["num_steps"] = 8
                info("Пресет: distilled 8/1.0 (num_steps из конфига)")
            elif gen["num_steps"] != 8:
                info(f"Пресет distilled: конфиг {gen['num_steps']} → пресет 8")
            if "guidance_scale" not in gen:
                gen["guidance_scale"] = 1.0
            elif gen["guidance_scale"] != 1.0:
                info(f"Пресет distilled: конфиг {gen['guidance_scale']} → пресет 1.0")

    # 3. Цикл генерации — generator создаётся ОДИН РАЗ, unload в конце
    generator = generator_class(app_config)
    try:
        while True:
            gen_params = app_config.raw_config["generation"]
            try:
                generator.generate(
                    prompt=gen_params["prompt"],
                    negative_prompt=gen_params.get("negative_prompt", ""),
                    width=gen_params.get("width", 832 if model_type == "FLUX 2" else 1024),
                    height=gen_params.get("height", 1216 if model_type == "FLUX 2" else 1024),
                    num_steps=gen_params.get("num_steps", default_steps),
                    guidance_scale=gen_params.get("guidance_scale", default_cfg),
                    num_images=1,
                    seed=gen_params.get("seed"),
                    model_name=model_type
                )
            except Exception as e:
                error(f"{model_type} generation error: {e}")
                import traceback
                traceback.print_exc()

            separator()
            print("  1 - Повторить генерацию")
            print("  0 - Вернуться в главное меню")
            separator()
            if ask_choice("  Ваш выбор: ", {"0", "1"}) == "0":
                success("Возврат в главное меню.")
                break
    finally:
        generator.unload()


# ====== ЗАГЛУШКИ ======
def stub_mode(name: str):
    print(f"\n[!] Режим '{name}' в разработке.")


# ====== СИСТЕМА ======
def clear_model_cache():
    from run import _LOADER_CACHE
    count = len(_LOADER_CACHE)
    for key, loader in list(_LOADER_CACHE.items()):
        try:
            loader.unload()
        except Exception as e:
            print(f"  [!] Error unloading {key}: {e}")
    _LOADER_CACHE.clear()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print(f"[OK] Cache cleared. {count} model(s) freed.")
    print_system_status()


# ====== ЗАВИСИМОСТИ: аудит + авто-установка при первом запуске ======
def _ensure_dependencies():
    """Аудит ВСЕХ критичных пакетов в целевом venv.
    Torch не трогается (уже совпал → early return).
    Diffusers/transformers/bnb доустанавливаются точечно.
    После установки — smoke-import проверка.
    """
    venv_python = ensure_venv()
    if not venv_python:
        error("Не удалось создать .venv.")
        sys.exit(1)

    backend = detect_cuda_backend()
    info(f"GPU backend: {backend}")

    # 1) Аудит ВСЕХ критичных пакетов в целевом venv
    missing = audit_dependencies(venv_python, backend, verbose=True)
    if missing:
        if not install_dependencies(venv_python, backend):
            error("Зависимости не приведены в порядок. Выход.")
            sys.exit(1)
    else:
        success("  ✓ Все критичные пакеты совпадают с пинами.")

    # 2) Если работаем НЕ в том venv — перезапуск в нём
    if Path(sys.executable).resolve() != Path(venv_python).resolve():
        warning(f"Перезапуск в {venv_python} ...")
        sys.exit(subprocess.run([venv_python, *sys.argv]).returncode)


# ====== ОСНОВНОЕ МЕНЮ ======
def main():
    # ── Авто-установка зависимостей ──
    section("DEPENDENCY CHECK", "📦")
    _ensure_dependencies()

    if not torch.cuda.is_available():
        error("CUDA не доступна. Выход.")
        sys.exit(1)
    gpu_count = torch.cuda.device_count()

    project_logo()
    print_gpu_info()

    info(f"GPU: {gpu_count} | VRAM GPU0: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
    if gpu_count > 1:
        info(f"VRAM GPU1: {torch.cuda.get_device_properties(1).total_memory/1024**3:.1f} GB")

    get_session_path()
    set_models_dir(str(SESSION_MODEL_DIR))
    auto_create_configs_for_folder(str(SESSION_MODEL_DIR))

    while True:
        # Кэш probe уже заполнен при входе в папку, не пересканируем
        print()
        banner("🧈 ХРЕНЬ НА ПОСТНОМ МАСЛЕ 🧈")
        print("  ГЛАВНОЕ МЕНЮ — FLUX 2 + KREA2 TURBO")
        print()
        print(f"  {Colors.BOLD}{Colors.CYAN}1{Colors.RESET} - FLUX 2.0 (FP4 mixed / FP8, 2x GPU)")
        print(f"  {Colors.BOLD}{Colors.BRIGHT_CYAN}2{Colors.RESET} - Krea2 Turbo (FP8, 2x GPU, 8 steps)")
        print(f"  {Colors.BOLD}{Colors.YELLOW}3{Colors.RESET} - Тест модели (probe safetensors)")
        print(f"  {Colors.BOLD}{Colors.BRIGHT_RED}0{Colors.RESET} - Очистить кэш моделей")
        print(f"  {Colors.BOLD}{Colors.WHITE}9{Colors.RESET} - Выход")
        print()
        separator()
        choice = input("  Ваш выбор: ").strip()

        if choice == "1":
            run_model_single("FLUX 2", "flux2", Flux2Generator, 20, 3.5)
        elif choice == "2":
            run_model_single("KREA2 TURBO", "krea2", KreaGenerator, 8, 0.0)
        elif choice == "3":
            from model_test import run_model_test
            run_model_test(SESSION_MODEL_DIR)
        elif choice == "0":
            clear_model_cache()
        elif choice == "9":
            success("Выход.")
            break
        else:
            warning("Неверный выбор. Введите цифру от 0 до 9.")


if __name__ == "__main__":
    main()
