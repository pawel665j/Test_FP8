#!/usr/bin/env python3
"""main_utils.py — автоопределение CUDA/cu-версии и установка зависимостей.

Поддерживаемые GPU:
    - RTX 50xx Series (Blackwell, sm120) -> CUDA 13.2+
    - RTX 40xx (Ada, sm89) -> CUDA 12.4+
    - RTX 30xx (Ampere, sm86) -> CUDA 12.1+
    - RTX 20xx (Turing, sm75) -> CUDA 11.8+
    - GTX 10xx (Pascal, sm61) -> CUDA 11.3+
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

# === Версии torch/torchvision по cu-backend ===
TORCH_VERSIONS = {
    "cu128": ("2.7.0+cu128", "0.22.0+cu128"),
    "cu124": ("2.5.1+cu124", "0.20.1+cu124"),
    "cu121": ("2.5.1+cu121", "0.20.1+cu121"),
    "cu118": ("2.4.1+cu118", "0.19.1+cu118"),
    "cpu":   ("2.5.1",       "0.20.1"),
}

PYTORCH_INDEX = "https://download.pytorch.org/whl/cu128"


def detect_cuda_backend() -> str:
    """Определяет cu-backend по nvidia-smi или torch.cuda.

    Returns:
        "cu128" / "cu124" / "cu121" / "cu118" / "cpu"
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
                    return "cu128"
                elif major == 12 and minor >= 4:
                    return "cu124"
                elif major == 12:
                    return "cu121"
                elif major == 11 and minor >= 8:
                    return "cu118"
    except Exception:
        pass

    # --- Уровень 2: torch.cuda.get_device_capability (sm_*) ---
    try:
        import torch
        if torch.cuda.is_available():
            major = torch.cuda.get_device_capability(0)[0]
            if major >= 9:   # sm120+ Blackwell (RTX 50xx)
                return "cu128"
            elif major == 8:  # sm8x Ada/Ampere (RTX 40xx/30xx)
                return "cu124"
            elif major == 7:  # sm7x Turing (RTX 20xx)
                return "cu118"
    except Exception:
        pass

    return "cpu"


def get_torch_packages(backend: str) -> tuple[str, str]:
    """Возвращает (torch, torchvision) для данного backend."""
    if backend not in TORCH_VERSIONS:
        backend = "cpu"
    return TORCH_VERSIONS[backend]


def install_dependencies(venv_python: str, backend: str, verbose: bool = True) -> bool:
    """Устанавливает зависимости проекта через uv sync / pip install.

    Args:
        venv_python: путь к python в виртуальной среде
        backend: cu-backend (cu128, cu124, cu121, cu118, cpu)
        verbose: выводить ли прогресс

    Returns:
        True если успешно
    """
    if verbose:
        print(f"\n[INFO] Устанавливаем зависимости (backend={backend})...")

    pyproject = Path(__file__).parent / "pyproject.toml"
    requirements = Path(__file__).parent / "requirements.txt"

    # --- Пробуем uv sync (быстрее, решает зависимости) ---
    try:
        import subprocess
        cmd = [venv_python, "-m", "uv", "sync"]
        if pyproject.exists():
            cmd = ["uv", "sync", "--python", venv_python]
            if verbose:
                print("[INFO] uv sync --python ...")
            result = subprocess.run(cmd, cwd=str(Path(__file__).parent))
            if result.returncode == 0:
                if verbose:
                    print("[OK] uv sync completed.")
                return True
    except FileNotFoundError:
        pass  # uv не установлен, пробуем pip

    # --- Fallback: pip install -r requirements.txt ---
    if requirements.exists():
        pip_cmd = [venv_python, "-m", "pip", "install", "-r", str(requirements)]
        if backend != "cpu":
            pip_cmd += ["--extra-index-url", PYTORCH_INDEX]
        # torch/torchvision устанавливаем отдельно с правильным cu-backend
        torch_pkg, torchvision_pkg = get_torch_packages(backend)
        pip_cmd_extra = [venv_python, "-m", "pip", "install", torch_pkg, torchvision_pkg]
        if backend != "cpu":
            pip_cmd_extra += ["--extra-index-url", PYTORCH_INDEX]

        if verbose:
            print(f"[INFO] pip install torch=={torch_pkg} torchvision=={torchvision_pkg} ...")
        result = subprocess.run(pip_cmd_extra)
        if result.returncode != 0:
            if verbose:
                print("[WARN] torch/torchvision install failed, trying without versions...")
            subprocess.run([venv_python, "-m", "pip", "install", torch_pkg.split("==")[0],
                            torchvision_pkg.split("==")[0], "--extra-index-url", PYTORCH_INDEX])

        if verbose:
            print("[INFO] pip install -r requirements.txt ...")
        result = subprocess.run(pip_cmd)
        if result.returncode == 0:
            if verbose:
                print("[OK] pip install completed.")
            return True

    if verbose:
        print("[ERROR] Dependency installation failed.")
    return False


def ensure_venv(venv_dir: str = ".venv", verbose: bool = True) -> str | None:
    """Создаёт .venv если нет, возвращает путь к python.

    Returns:
        Путь к python или None при ошибке
    """
    venv_python = Path(venv_dir) / "Scripts" / "python.exe" if os.name == "nt" else Path(venv_dir) / "bin" / "python"

    if venv_python.exists():
        if verbose:
            print(f"[OK] Virtual environment found: {venv_python}")
        return str(venv_python)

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

        result = subprocess.run(["uv", "venv", venv_dir])
        if result.returncode != 0:
            if verbose:
                print("[FATAL] Не удалось создать .venv.")
            return None

        if verbose:
            print(f"[OK] Created: {venv_python}")
        return str(venv_python)
    except FileNotFoundError:
        if verbose:
            print("[WARN] uv not found, falling back to venv module...")
        result = subprocess.run([sys.executable, "-m", "venv", venv_dir])
        if result.returncode == 0:
            return str(venv_python)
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
            sm = f"sm{major}{minor * 10}"
            cuda_req = "cu128" if major >= 9 else "cu124" if major >= 8 else "cu118"
            print(f"  GPU{i}: {prop.name}  ({sm}) -> {cuda_req}")
            print(f"         VRAM: {prop.total_memory / 1024**3:.1f} GB")

        backend = detect_cuda_backend()
        torch_pkg, tv_pkg = get_torch_packages(backend)
        print(f"\n  Рекомендуемый backend: {backend}")
        print(f"  torch=={torch_pkg}  torchvision=={tv_pkg}")
    except Exception as e:
        print(f"[WARN] GPU info: {e}")
