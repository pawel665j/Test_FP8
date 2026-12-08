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

from model_cache import _LOADER_CACHE
from config_loader import load_config, CONFIGS_DIR
from app_config import AppConfig
from flux2_generator import Flux2Generator
from krea_generator import KreaGenerator
from normalize_configs import set_models_dir, auto_create_configs_for_folder
from config_defaults import CONFIGS_DIR, preset_for, variant, is_converted, DEFAULT_PROMPTS, SIZES, resolve, print_params
from monitor import SystemMonitor
from main_utils import (
    detect_cuda_backend, get_torch_packages, ensure_venv,
    install_dependencies, print_gpu_info, audit_dependencies,
)
from colors import (
    project_logo, banner, section, success, error, warning, info,
    separator, Colors, cpu_info, ram_info, vram_info,
)
import model_cache
import session_store

# ====== КОНСТАНТЫ ======
HISTORY_FILE = Path(__file__).parent / ".model_history.json"
SESSION_MODEL_DIR = None

# Кэш probe: (folder, mtime, size) -> list[(Path, model_type, entry)]
_PROBE_CACHE: dict[tuple, list] = {}


def _is_converter_cache(entry: dict) -> bool:
    """Кэш конвертера = diffusers-имена без BFL-имён. Имя файла не при чём."""
    pref = entry.get("prefixes", {})
    diffusers = "transformer_blocks" in pref or "single_transformer_blocks" in pref
    bfl = "double_blocks" in pref or "single_blocks" in pref
    return diffusers and not bfl


def configs_for_model(model_path: Path, detector_type: str) -> list:
    """Находит конфиги: связанные по имени → связанные по семейству."""
    bound, family = [], []
    for c in sorted(CONFIGS_DIR.glob("*.json")):
        if "_presets" in c.name or is_converted(c.stem):
            continue
        try:
            m = json.loads(c.read_text("utf-8")).get("model", {})
        except Exception:
            continue
        if m.get("model_filename") == model_path.name:
            bound.append(c)
        elif m.get("model_type") == detector_type:
            family.append(c)
    return bound or family


def resolve_variant(model_path: Path, raw: dict, detector_type: str) -> str:
    """Определяет вариант: config → metadata → вопрос (один раз)."""
    from model_variant import VARIANTS, infer_variant
    allowed = VARIANTS[detector_type]
    v, src = infer_variant(detector_type, model_path, raw)
    if v:
        if src == "metadata":
            info(f"Вариант {v} — из metadata чекпойнта")
        return v
    default = allowed[0]
    info("Ключи base/distilled идентичны; варианта нет ни в конфиге, ни в metadata.")
    choice = ask_choice(f"  Вариант [{'/'.join(allowed)}] (Enter={default}): ",
                        set(allowed) | {""})
    return default if choice in ("", "0") else choice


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
    """Параллельный скан на 16 потоков (SSD). Кэш по сигнатуре файлов."""
    from model_detector import probe_file
    from cpu_workers import get_probe_pool
    p = Path(folder)
    if not p.is_dir():
        return []
    safetensors = sorted(p.glob("*.safetensors"))
    if not safetensors:
        return []
    cache_key = None
    try:
        sig = tuple((st.name, st.stat().st_mtime_ns, st.stat().st_size) for st in safetensors)
        cache_key = (str(p.resolve()), hash(sig))
        if cache_key in _PROBE_CACHE:
            return _PROBE_CACHE[cache_key]
    except Exception:
        pass

    def _one(st):
        try:
            return st, probe_file(st, detect=True)
        except Exception:
            return st, None

    probed = list(get_probe_pool().map(_one, safetensors))  # порядок сохраняется
    filtered, skipped, errors = [], 0, 0
    for st, entry in probed:
        if entry is None:
            errors += 1
            continue
        if _is_converter_cache(entry):
            skipped += 1
            continue
        mt = entry.get("model_type", "")
        if mt in ("flux2", "krea2"):
            filtered.append((st, mt, entry))
        else:
            skipped += 1
    if verbose and skipped:
        info(f"Skipped {skipped} non-FLUX2/KREA2 models")
    if verbose and errors:
        info(f"Errors on {errors} files (skipped)")
    if cache_key is not None:
        _PROBE_CACHE[cache_key] = filtered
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
    from config_defaults import preset_for
    pr = preset_for(detector_type, model_path.name)
    known = detector_type in ("flux2", "krea2")
    return {
        "_comment": f"{detector_type} — авто-шаблон из main_menu",
        "devices": {"generation": "cuda:0", "upscale": "cuda:0"},
        "model": {
            "models_dir": str(model_path.parent),
            "model_filename": model_path.name,
            "torch_dtype": "bfloat16",
            "force_fp32": False,
            "use_safetensors": True,
            "add_watermark": False,
        },
        "generation": {
            "prompt": DEFAULT_PROMPTS.get(detector_type, ""),
            "negative_prompt": "",
            "width": pr["width"],
            "height": pr["height"],
            "num_steps": pr["num_steps"],
            "guidance_scale": pr["guidance_scale"],
            "num_images": 1,
            "seed": None,
        },
        "scheduler": {
            "type": "FlowMatchEulerDiscreteScheduler" if known else "DPMSolverMultistepScheduler",
            "use_karras_sigmas": not known,
            "use_dynamic_shifting": known,
        },
        "output": {"output_dir": f"S:/test/output/{detector_type}", "format": "PNG", "quality": 100},
        "performance": {
            "enable_xformers": False,
            "enable_vae_slicing": True,
            "enable_vae_tiling": False,
            "enable_attention_slicing": False,
            "enable_cpu_offload": False,
            "enable_model_cpu_offload": False,
        },
        "presets_file": "",
        "upscale": {"enabled": False, "scale": 2, "type": "model", "tile_pad": 128,
                    "parallel": True, "denoise_strength": 0.32, "num_steps": 24,
                    "guidance_scale": 5.5, "tile_width": 512, "tile_height": 768,
                    "offload_mode": "none", "enable_xformers": False},
    }


def ask_line(prompt: str = "") -> str:
    """Безопасный ввод строки: EOF/KeyboardInterrupt → пустая."""
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return ""


def ask_int(prompt: str, lo: int, hi: int, tries: int = 3) -> int:
    """Безопасный ввод целого в диапазоне [lo, hi]."""
    for _ in range(tries):
        s = ask_line(prompt)
        if s.isdigit() and lo <= int(s) <= hi:
            return int(s)
        warning(f"Нужно число {lo}..{hi}")
    return lo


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


def pick_size(params: dict, src: dict, model_type: str = "flux2"):
    """Размер: пресеты SIZES или свой ШxВ. Единый пикер для всего меню."""
    import re
    step = 32 if model_type == "flux2" else 16
    print(f"\n  Размер (сейчас {params['width']}x{params['height']}):")
    for i, (name, w, h) in enumerate(SIZES):
        print(f"    {i} - {name}")
    print("    ШxВ — свой размер (например 1152x896) · Enter — оставить")
    s = ask_line("  > ")
    if not s:
        return
    if s.isdigit() and int(s) < len(SIZES):
        w, h = SIZES[int(s)][1], SIZES[int(s)][2]
    else:
        m = re.fullmatch(r"(\d{3,4})\s*[xх×*]\s*(\d{3,4})", s.lower())
        if not m:
            warning("Введи номер пресета или ШxВ, например 1024x1536")
            return
        w0, h0 = int(m.group(1)), int(m.group(2))
        w = max(256, min(2048, round(w0 / step) * step))
        h = max(256, min(2048, round(h0 / step) * step))
        if (w, h) != (w0, h0):
            info(f"Округлено до кратного {step}: {w0}x{h0} → {w}x{h}")
        if w * h > 1_500_000:
            warning(f"{w}x{h} = {w*h/1e6:.1f} Мп — риск OOM на 16 ГБ (пресеты ≤1.4 Мп)")
    params["width"], params["height"] = w, h
    src["width"] = src["height"] = "session"
    success(f"Размер: {w}x{h}")


def edit_params(params: dict, src: dict, model_type: str = "flux2"):
    """Редактирование параметров: p=промпт, g=CFG, s=шаги, e=seed, n=негатив, r=размер."""
    from colors import info
    while True:
        print("\n  Редактирование:")
        print("    p - prompt")
        print("    n - negative prompt")
        print(f"    g - CFG: {params['guidance_scale']}")
        print(f"    s - steps: {params['num_steps']}")
        print(f"    e - seed: {params['seed']}")
        print(f"    i - num_images: {params['num_images']}")
        print(f"    r - размер: {params['width']}x{params['height']}")
        print("    0 - готово")
        c = ask_line("  > ").lower()
        if c == "0":
            break
        elif c == "p":
            params["prompt"] = ask_line("  prompt: ")
            src["prompt"] = "session"
        elif c == "n":
            params["negative_prompt"] = ask_line("  negative prompt: ")
            src["negative_prompt"] = "session"
        elif c == "g":
            try:
                params["guidance_scale"] = float(ask_line("  CFG: "))
                src["guidance_scale"] = "session"
            except ValueError:
                warning("Не число")
        elif c == "s":
            try:
                params["num_steps"] = int(ask_line("  steps: "))
                src["num_steps"] = "session"
            except ValueError:
                warning("Не число")
        elif c == "e":
            s = ask_line("  seed (None = random): ")
            params["seed"] = int(s) if s else None
            src["seed"] = "session"
        elif c == "i":
            try:
                params["num_images"] = int(ask_line("  num_images: "))
                src["num_images"] = "session"
            except ValueError:
                warning("Не число")
        elif c == "r":
            pick_size(params, src, model_type)
        else:
            warning("Неизвестная команда")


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
    section(f"{model_type} · ШАГ 1/3 — МОДЕЛЬ", "⚡")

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

    # 2. Выбор конфига — ищем по glob + используем CONFIGS_DIR из config_defaults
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

    section("ШАГ 2/3 — КОНФИГ", "📄")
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
    try:
        raw = load_config(config_path)
    except json.JSONDecodeError as e:
        error(f"Битый JSON: {config_path}\n  строка {e.lineno}, колонка {e.colno}: {e.msg}")
        info('Кавычки внутри промпта пиши как \\" или используй «типографские».')
        return
    raw["model"]["models_dir"] = str(model_path.parent)
    raw["model"]["model_filename"] = model_path.name
    variant_name = resolve_variant(model_path, raw, detector_type)
    raw["model"]["model_type"] = detector_type
    raw["model"]["variant"] = variant_name
    Path(config_path).write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
    app_config = AppConfig(config_path)

    # 3. Цикл генерации — generator из кэша (не unload между итерациями)
    # Определяем repo для ключа кэша
    from model_variant import repo_for
    repo = repo_for(detector_type, variant_name)

    # Резолв параметров: session > config > preset
    cfg_gen = app_config.raw_config["generation"]
    session = session_store.load(model_path.name)
    params, src = resolve(detector_type, model_path.name, cfg_gen, session, explicit=variant_name)
    print_params(params, src)

    # Подсказка: дистиллированная модель не использует негатив
    if variant_name in ("distilled", "turbo"):
        info("Дистиллированная модель: негатив не применяется (один проход, CFG нет)")

    if ask_line("  Enter — генерация · e — параметры (вкл. размер): ").lower() == "e":
        edit_params(params, src, detector_type)
        print_params(params, src)

    gen = model_cache.get(generator_class, app_config, model_path, repo)

    while True:
        try:
            gen.generate(**params, model_name=model_type)
            session_store.save(model_path.name, params)
        except Exception as e:
            error(str(e))
            import traceback
            traceback.print_exc()

        print("\n  Enter — повтор · e — параметры · r — размер · w — в конфиг · 0 — выход")
        c = ask_line("  > ").lower()
        if c == "0":
            session_store.save(model_path.name, params)
            success("Возврат в главное меню (generator остаётся в кэше).")
            break
        elif c == "r":
            pick_size(params, src, detector_type)
        elif c == "e":
            edit_params(params, src, detector_type)
        elif c == "w":
            app_config.raw_config["generation"].update(params)
            Path(config_path).write_text(
                json.dumps(app_config.raw_config, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            success("Записано в конфиг (кавычки экранированы автоматически)")
        print_params(params, src)


# ====== ЗАГЛУШКИ ======
def stub_mode(name: str):
    print(f"\n[!] Режим '{name}' в разработке.")


# ====== СИСТЕМА ======
def clear_model_cache():
    from model_cache import _LOADER_CACHE
    count = len(_LOADER_CACHE)
    for key, loader in list(_LOADER_CACHE.items()):
        try:
            loader.unload()
        except Exception as e:
            print(f"  [!] Error unloading {key}: {e}")
    _LOADER_CACHE.clear()

    # Очищаем кэш генераторов (process-level)
    model_cache.evict_all()
    print(f"[OK] Cache cleared. {count} model(s) freed.")
    print_system_status()


# ====== ЗАВИСИМОСТИ: аудит + авто-установка при первом запуске ======
def _ensure_dependencies():
    """Аудит со штампом: повторный старт пропускает субпроцесс, если пины не менялись."""
    import hashlib
    from main_utils import CRITICAL_PACKAGES, TORCH_VERSIONS
    venv_python = ensure_venv()
    if not venv_python:
        error("Не удалось создать .venv.")
        sys.exit(1)
    backend = detect_cuda_backend()
    info(f"GPU backend: {backend}")

    stamp_path = Path(__file__).parent / ".deps_ok.json"
    payload = json.dumps({"backend": backend, "crit": CRITICAL_PACKAGES,
                          "torch": TORCH_VERSIONS,
                          "py": Path(venv_python).stat().st_mtime_ns}, sort_keys=True)
    stamp = hashlib.sha256(payload.encode()).hexdigest()
    need_audit = True
    try:
        if stamp_path.exists() and json.loads(stamp_path.read_text("utf-8")).get("stamp") == stamp:
            need_audit = False
            success("  ✓ Штамп зависимостей актуален — аудит пропущен")
    except Exception:
        pass

    if need_audit:
        missing = audit_dependencies(venv_python, backend, verbose=True)
        if missing:
            if not install_dependencies(venv_python, backend):
                error("Зависимости не приведены в порядок. Выход.")
                sys.exit(1)
        else:
            success("  ✓ Все критичные пакеты совпадают с пинами.")
        try:
            stamp_path.write_text(json.dumps({"stamp": stamp}), "utf-8")
        except Exception:
            pass

    if Path(sys.executable).resolve() != Path(venv_python).resolve():
        warning(f"Перезапуск в {venv_python} ...")
        sys.exit(subprocess.run([venv_python, *sys.argv]).returncode)


# ====== ОСНОВНОЕ МЕНЮ ======
def main():
    # ── Авто-установка зависимостей ──
    section("DEPENDENCY CHECK", "📦")
    _ensure_dependencies()

    from cpu_workers import setup_cpu
    setup_cpu()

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
