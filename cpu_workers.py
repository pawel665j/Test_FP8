"""cpu_workers.py — гибкие пулы потоков.
Приоритет: число в конфиге > env (FLUX_*_WORKERS) > auto по железу.
Железо определяется один раз (PowerShell + psutil), кэш в .hwinfo.json.
"""
from __future__ import annotations
import atexit
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_HW_CACHE = Path(__file__).parent / ".hwinfo.json"
_HW_VERSION = 1
_ENV_NAMES = {"probe": "FLUX_PROBE_WORKERS", "save": "FLUX_SAVE_WORKERS",
              "torch_threads": "FLUX_TORCH_THREADS"}

_state = {"probe": None, "save": None, "torch_threads": None, "media": "ssd"}
_pools: dict[str, ThreadPoolExecutor] = {}
_hw: dict | None = None

_PS_SCRIPT = r"""
$ErrorActionPreference='SilentlyContinue'
$cpus=@(Get-CimInstance Win32_Processor | ForEach-Object { @{cores=$_.NumberOfCores} })
$disks=@(Get-PhysicalDisk | ForEach-Object { @{id=$_.DeviceId; media=[string]$_.MediaType; bus=[string]$_.BusType} })
$parts=@(Get-Partition | Where-Object DriveLetter | ForEach-Object { @{letter=[string]$_.DriveLetter; disk=$_.DiskNumber} })
@{cpus=$cpus; disks=$disks; parts=$parts} | ConvertTo-Json -Depth 6 -Compress
"""


def _powershell_hw() -> dict:
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _PS_SCRIPT],
            capture_output=True, text=True, timeout=25,
        )
        if r.returncode != 0:
            return {}
        return json.loads(r.stdout.strip())
    except Exception:
        return {}


def detect_hardware(refresh: bool = False) -> dict:
    """Ядра (физ/лог/на сокет) + тип диска по буквам. Кэшируется на диск."""
    global _hw
    if _hw is not None and not refresh:
        return _hw
    if not refresh and _HW_CACHE.exists():
        try:
            d = json.loads(_HW_CACHE.read_text("utf-8"))
            if d.get("v") == _HW_VERSION:
                _hw = d
                return _hw
        except Exception:
            pass

    logical = os.cpu_count() or 8
    phys = logical // 2
    try:
        import psutil
        phys = psutil.cpu_count(logical=False) or phys
    except Exception:
        pass
    cores_per_socket = phys
    drives: dict[str, str] = {}

    if os.name == "nt":
        raw = _powershell_hw()
        cpus = raw.get("cpus") or []
        if cpus:
            cores_per_socket = max(int(c.get("cores") or 0) for c in cpus) or phys
        disks = {str(d["id"]): d for d in (raw.get("disks") or [])}
        for p in (raw.get("parts") or []):
            d = disks.get(str(p.get("disk")))
            if not d:
                continue
            media = (d.get("media") or "").lower()
            bus = (d.get("bus") or "").lower()
            kind = "hdd" if media == "hdd" else ("nvme" if bus == "nvme" else "ssd")
            drives[str(p.get("letter", "")).upper()] = kind

    _hw = {"v": _HW_VERSION, "phys": phys, "logical": logical,
           "cores_per_socket": cores_per_socket, "drives": drives}
    try:
        _HW_CACHE.write_text(json.dumps(_hw), "utf-8")
    except Exception:
        pass
    return _hw


def _media_for(models_dir: str | None, hw: dict) -> str:
    if not models_dir:
        return "ssd"
    letter = Path(models_dir).drive.rstrip(":").upper()   # "S:" -> "S"
    return hw["drives"].get(letter, "ssd")


def _auto(kind: str, hw: dict, media: str) -> int:
    phys, logical = hw["phys"], hw["logical"]
    if kind == "probe":
        if media == "hdd":
            return 2                                   # HDD: больше = головка мечется
        if media == "nvme":
            return min(32, max(8, logical // 2))       # NVMe держит много очередей
        return min(16, max(4, logical // 4))           # SATA SSD
    if kind == "save":
        return min(8, max(2, phys // 4))               # PNG редкие, больше 8 простаивают
    if kind == "torch_threads":
        return max(1, hw["cores_per_socket"])          # 1 сокет = без прыжков через NUMA
    return 4


def _resolve(kind: str, perf: dict | None, media: str) -> tuple[int, str]:
    w = (perf or {}).get("workers") or {}
    v = w.get(kind, "auto")
    if isinstance(v, int) and v >= 1:
        return min(v, 64), "config"
    env = os.environ.get(_ENV_NAMES[kind], "")
    if env.isdigit() and int(env) >= 1:
        return min(int(env), 64), "env"
    return _auto(kind, detect_hardware(), media), "auto"


def configure(perf: dict | None = None, models_dir: str | None = None,
              verbose: bool = True) -> dict:
    """Вызывать при старте и при загрузке конфига модели. Меняет размеры пулов."""
    import torch
    hw = detect_hardware()
    media = _media_for(models_dir, hw)
    resolved = {}
    for kind in ("probe", "save", "torch_threads"):
        val, src = _resolve(kind, perf, media)
        resolved[kind] = val
        if kind == "torch_threads":
            torch.set_num_threads(val)
        elif _state.get(kind) is not None and _state[kind] != val and kind in _pools:
            _pools.pop(kind).shutdown(wait=True)       # пул не ресайзится — пересоздаём
    _state.update(resolved)
    _state["media"] = media
    if verbose:
        from colors import info
        info(f"workers[{media}]: probe={resolved['probe']}, save={resolved['save']}, "
             f"torch_threads={resolved['torch_threads']}")
    return resolved


def _get_pool(kind: str) -> ThreadPoolExecutor:
    pool = _pools.get(kind)
    if pool is None:
        if _state[kind] is None:
            configure(verbose=False)
        pool = ThreadPoolExecutor(max_workers=_state[kind], thread_name_prefix=kind)
        _pools[kind] = pool
    return pool


def get_probe_pool() -> ThreadPoolExecutor:
    return _get_pool("probe")


def get_save_pool() -> ThreadPoolExecutor:
    return _get_pool("save")


def setup_cpu():
    """Один раз при старте main(). Конфиг модели потом уточнит через configure()."""
    import torch
    configure(verbose=True)
    torch.backends.cudnn.benchmark = True
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


def shutdown_pools():
    for p in list(_pools.values()):
        p.shutdown(wait=True)                          # дозапись PNG при выходе
    _pools.clear()


atexit.register(shutdown_pools)


# Совместимость со старым кодом: from cpu_workers import PROBE_POOL / SAVE_POOL
def __getattr__(name):
    if name == "PROBE_POOL":
        return get_probe_pool()
    if name == "SAVE_POOL":
        return get_save_pool()
    raise AttributeError(name)
