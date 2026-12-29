#!/usr/bin/env python3
"""main_utils.py — автоопределение CUDA/cu-версии и установка зависимостей.

Поддерживаемые GPU:
    - RTX 50xx Series (Blackwell, sm_120) -> CUDA 13.2+ (cu132)
    - CPU fallback -> cpu

Примечание: проект заточен под Blackwell (sm_120) + CUDA 13.2.
Для других GPU можно добавить backend'ы в TORCH_VERSIONS.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from paths import PROJECT_ROOT

# === Версии torch/torchvision по cu-backend ===
# torchvision==0.29.2+cu132 существует ТОЛЬКО на PyTorch index, не на PyPI!
TORCH_VERSIONS = {
    "cu132": ("2.15.0+cu132", "0.29.2+cu132"),
    "cpu":   ("2.5.1",        "0.20.1"),
}

PYTORCH_INDEX = "https://download.pytorch.org/whl/cu132"

# === Критичные пакеты и их пины (зеркало requirements.txt) ===
CRITICAL_PACKAGES = {
    "diffusers":       "==0.43.0",
    "transformers":    "==5.24.1",
    "huggingface_hub": ">=1.32.0,<3.0",
    "tokenizers":      ">=0.23.1,<0.24.0",
    "safetensors":     ">=0.8.0",
    "accelerate":      ">=1.1.0",
    "bitsandbytes":    "==0.50.2",
    "peft":            ">=0.17.0",
    "gguf":            ">=0.10.0",
    "sentencepiece":   ">=0.1.91,!=0.1.92",
    "protobuf":        ">=3.20.3",
    "pydantic":        ">=2.14.0",
    "fastapi":         ">=0.109.0",
    "starlette":       ">=0.36.0",
    "piexif":          ">=1.1.3",
}

# === Smoke-import'ы для критичных пакетов ===
# protobuf убран: модуль называется google.protobuf, а не protobuf.
# Версия protobuf уже проверяется аудитом версий.
SMOKE_IMPORTS = {
    "diffusers": ["Flux2KleinPipeline", "Flux2Transformer2DModel", "AutoencoderKLFlux2",
                  "Krea2Pipeline", "Krea2Transformer2DModel", "AutoencoderKLQwenImage"],
    "transformers": ["Qwen3ForCausalLM", "Qwen3VLModel", "AutoTokenizer"],
    "bitsandbytes": [],  # нет публичных импортов, только bnb.nn
    "safetensors": ["safe_open"],
    "accelerate": [],
    "huggingface_hub": ["snapshot_download", "try_to_load_from_cache"],
    "tokenizers": [],
    "gguf": [],
    "sentencepiece": [],
    "torch": ["cuda"],
    "torchvision": [],
}


def detect_cuda_backend() -> str:
    """Определяет cu-backend по nvidia-smi или torch.cuda.

    Returns:
        "cu132" / "cpu"
    """
    # --- Уровень 1: nvidia-smi (версия CUDA драйвера) ---
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            match = re.search(r"CUDA.*?(\d+\.\d+)", result.stdout)
            if match:
                cuda_ver = match.group(1)
                major, minor = int(cuda_ver.split(".")[0]), int(cuda_ver.split(".")[1])
                if major >= 13 or (major == 12 and minor >= 8):
                    return "cu132"
    except Exception:
        pass

    # --- Уровень 2: torch.cuda.get_device_capability (sm_*) ---
    try:
        import torch
        if torch.cuda.is_available():
            major = torch.cuda.get_device_capability(0)[0]
            if major >= 9:   # sm120+ Blackwell (RTX 50xx)
                return "cu132"
    except Exception:
        pass

    return "cpu"


def get_torch_packages(backend: str) -> tuple[str, str]:
    """Возвращает (torch, torchvision) для данного backend."""
    if backend not in TORCH_VERSIONS:
        backend = "cpu"
    return TORCH_VERSIONS[backend]


def get_installed_versions(python_exe: str, names: list) -> dict:
    """Спрашивает версии у ЦЕЛЕВОГО интерпретатора (не у текущего процесса).

    Returns:
        dict {name: version_str_or_None}
    """
    code = (
        "import json, importlib.metadata as im\n"
        f"names = {names!r}\n"
        "out = {}\n"
        "for n in names:\n"
        "    try:\n"
        "        out[n] = im.version(n)\n"
        "    except im.PackageNotFoundError:\n"
        "        out[n] = None\n"
        "print(json.dumps(out))\n"
    )
    try:
        r = subprocess.run(
            [python_exe, "-c", code],
            capture_output=True, text=True, timeout=60,
        )
        if r.returncode != 0:
            return {}
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {}


def audit_dependencies(venv_python: str, backend: str, verbose: bool = True) -> list:
    """Аудит всех критичных пакетов. Возвращает список requirement-строк,
    которые надо доустановить. Пусто = всё ОК.

    Args:
        venv_python: путь к python в целевом venv
        backend: cu-backend
        verbose: выводить ли прогресс

    Returns:
        list[str] — пакеты для установки/обновления
    """
    torch_ver, tv_ver = get_torch_packages(backend)
    required = {
        "torch": f"=={torch_ver}",
        "torchvision": f"=={tv_ver}",
        **CRITICAL_PACKAGES,
    }

    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
    except ImportError:
        # packaging ещё нет — ставим всё
        return [f"{n}{s}" for n, s in required.items()]

    installed = get_installed_versions(venv_python, list(required))
    missing = []
    if verbose:
        from colors import section, success, warning
        section("DEPENDENCY AUDIT", "🔍")
    for name, spec in required.items():
        ver = installed.get(name)
        ok = False
        if ver:
            try:
                ok = Version(ver) in SpecifierSet(spec)
            except Exception:
                ok = False
        if verbose:
            if ok:
                success(f"  ✓ {name:<18} {ver:<20} (need {spec})")
            else:
                warning(f"  ⚠ {name:<18} {str(ver or 'НЕТ'):<20} (need {spec}) → установить")
        if not ok:
            missing.append(f"{name}{spec}")
    return missing


def import_smoke_test(venv_python: str, verbose: bool = True) -> bool:
    """Smoke-import критичных модулей через ЦЕЛЕВОЙ интерпретатор.

    Ловит не только версии, но и битые импорты (ABI mismatch, missing symbols).

    Returns:
        True если все импорты успешны
    """
    if verbose:
        from colors import section, success, error
        section("SMOKE IMPORT TEST", "🧪")

    # БЕЗ .format: литеральные {} в коде ломали бы .format().
    # JSON внедряем f-строкой только в spec, остальные строки — обычные.
    code = (
        "import json\n"
        f"spec = {json.dumps(SMOKE_IMPORTS)}\n"
        "out = {}\n"
        "for pkg, imports in spec.items():\n"
        "    out[pkg] = {}\n"
        "    try:\n"
        "        mod = __import__(pkg)\n"
        "        out[pkg]['_import'] = 'OK'\n"
        "    except Exception as e:\n"
        "        out[pkg]['_import'] = 'FAIL: ' + str(e)\n"
        "        continue\n"
        "    for imp in imports:\n"
        "        try:\n"
        "            getattr(mod, imp)\n"
        "            out[pkg][imp] = 'OK'\n"
        "        except Exception as e:\n"
        "            out[pkg][imp] = 'FAIL: ' + str(e)\n"
        "print(json.dumps(out))\n"
    )

    try:
        r = subprocess.run(
            [venv_python, "-c", code],
            capture_output=True, text=True, timeout=120,
        )
        if r.returncode != 0:
            if verbose:
                error(f"Smoke test stderr: {r.stderr[:300]}")
            return False
        results = json.loads(r.stdout.strip().splitlines()[-1])
        all_ok = True
        for pkg, imports in results.items():
            for imp, status in imports.items():
                if status == "OK":
                    if verbose:
                        success(f"  ✓ {pkg}.{imp}")
                else:
                    if verbose:
                        error(f"  ✗ {pkg}.{imp} → {status}")
                    all_ok = False
        return all_ok
    except Exception as e:
        if verbose:
            error(f"Smoke test error: {e}")
        return False


def install_requirements(venv_python: str, requirements: list, backend: str, verbose: bool = True) -> bool:
    """uv если есть (параллельные загрузки, в разы быстрее), иначе pip."""
    if not requirements:
        return True
    import shutil
    uv = shutil.which("uv")
    torch_reqs = [r for r in requirements if r.startswith(("torch==", "torchvision=="))]
    other_reqs = [r for r in requirements if r not in torch_reqs]

    def _cmd(reqs, primary):
        if uv:
            cmd = [uv, "pip", "install", "--python", venv_python, *reqs]
        else:
            cmd = [venv_python, "-m", "pip", "install", *reqs]
        if backend != "cpu":
            cmd += ["--index-url" if primary else "--extra-index-url", PYTORCH_INDEX]
        return cmd

    ok = True
    if torch_reqs:
        if verbose:
            from colors import info
            info(f"{'uv' if uv else 'pip'} install {' '.join(torch_reqs)}")
        ok &= subprocess.run(_cmd(torch_reqs, True)).returncode == 0
    if other_reqs:
        if verbose:
            from colors import info
            info(f"{'uv' if uv else 'pip'} install {' '.join(other_reqs)}")
        ok &= subprocess.run(_cmd(other_reqs, False)).returncode == 0
    return ok


def install_dependencies(venv_python: str, backend: str, verbose: bool = True) -> bool:
    """Аудит → точечная доустановка → повторный аудит → smoke-import."""
    missing = audit_dependencies(venv_python, backend, verbose)
    if not missing:
        success = __import__('colors', fromlist=['success']).success
        success("  ✓ Все зависимости на месте.")
        return True

    warning = __import__('colors', fromlist=['warning']).warning
    warning(f"→ Нужно установить/обновить: {len(missing)} пакетов")

    install_ok = install_requirements(venv_python, missing, backend, verbose)
    if not install_ok:
        error = __import__('colors', fromlist=['error']).error
        error("  ✗ pip install вернул ошибку.")
        return False

    # Повторный аудит — проверяем что реально всё встало
    still = audit_dependencies(venv_python, backend, verbose=False)
    if still:
        error = __import__('colors', fromlist=['error']).error
        error(f"  ✗ После установки не совпадает: {still}")
        return False

    # Smoke-import — проверяем что модули реально импортируются
    if not import_smoke_test(venv_python, verbose=True):
        error = __import__('colors', fromlist=['error']).error
        error("  ✗ Smoke-import провалился — битые импорты.")
        return False

    success = __import__('colors', fromlist=['success']).success
    success("  ✓ Установка завершена — все пины совпали + smoke-import OK.")
    return True


def ensure_venv(venv_dir: str | None = None, verbose: bool = True) -> str | None:
    """Создаёт .venv если нет, возвращает абсолютный путь к python.

    Returns:
        Абсолютный путь к python или None при ошибке
    """
    base = Path(venv_dir) if venv_dir else PROJECT_ROOT / ".venv"
    venv_python = base / "Scripts" / "python.exe" if os.name == "nt" else base / "bin" / "python"

    if venv_python.exists():
        if verbose:
            print(f"[OK] Virtual environment found: {venv_python}")
        return str(venv_python.resolve())

    if verbose:
        print("[INFO] Virtual environment not found. Creating...")

    try:
        import subprocess
        # Пробуем uv
        result = subprocess.run(["uv", "--version"], capture_output=True, timeout=5)
        if result.returncode != 0:
            if verbose:
                print("[INFO] Installing uv...")
            subprocess.run([
                "powershell", "-ExecutionPolicy", "Bypass", "-c",
                "irm https://astral.sh/uv/install.ps1 | iex"
            ])

        result = subprocess.run(["uv", "venv", str(base)])
        if result.returncode != 0:
            if verbose:
                print("[FATAL] Не удалось создать .venv.")
            return None

        if verbose:
            print(f"[OK] Created: {venv_python}")
        return str(venv_python.resolve())
    except FileNotFoundError:
        if verbose:
            print("[WARN] uv not found, falling back to venv module...")
        result = subprocess.run([sys.executable, "-m", "venv", venv_dir])
        if result.returncode == 0:
            return str(venv_python.resolve())
        if verbose:
            print("[FATAL] Не удалось создать .venv.")
        return None


def print_gpu_info():
    """Выводит информацию о GPU и рекомендуемом cu-backend."""
    try:
        import torch
        if not torch.cuda.is_available():
            print("[WARN] CUDA не доступна.")
            return

        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            major, minor = prop.major, prop.minor
            sm = f"sm_{major}{minor}"
            cuda_req = "cu132" if major >= 9 else "cpu"
            print(f"  GPU{i}: {prop.name}  ({sm}) -> {cuda_req}")
            print(f"         VRAM: {prop.total_memory / 1024**3:.1f} GB")

        backend = detect_cuda_backend()
        torch_pkg, tv_pkg = get_torch_packages(backend)
        print(f"\n  Рекомендуемый backend: {backend}")
        print(f"  torch=={torch_pkg}  torchvision=={tv_pkg}")
    except Exception as e:
        print(f"[WARN] GPU info: {e}")
