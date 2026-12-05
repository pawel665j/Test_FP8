"""
System resource monitoring module.
Monitors: CPU, RAM, GPU, VRAM, and execution timing.
"""
import time
import psutil
from typing import Optional
import torch


class SystemMonitor:
    """System resource monitor for CPU, RAM, GPU, VRAM."""
    
    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.device_idx = int(device.split(":")[-1]) if ":" in device else 0
        
        self._start_time: Optional[float] = None
        self._last_snapshot: dict = {}
        
    def get_cpu_info(self) -> dict:
        """Returns CPU usage and frequency."""
        cpu_percent = psutil.cpu_percent(interval=0.1)
        cpu_freq = psutil.cpu_freq()
        cpu_count = psutil.cpu_count(logical=True)
        
        return {
            "usage_percent": cpu_percent,
            "freq_mhz": cpu_freq.current if cpu_freq else None,
            "cores_logical": cpu_count
        }
    
    def get_ram_info(self) -> dict:
        """Returns RAM usage info."""
        mem = psutil.virtual_memory()
        swap = psutil.swap_memory()
        
        return {
            "total_gb": mem.total / 1024**3,
            "available_gb": mem.available / 1024**3,
            "used_gb": mem.used / 1024**3,
            "usage_percent": mem.percent,
            "swap_total_gb": swap.total / 1024**3,
            "swap_used_gb": swap.used / 1024**3,
            "swap_usage_percent": swap.percent
        }
    
    def get_gpu_info(self) -> dict:
        """Returns GPU usage info (if available)."""
        if not torch.cuda.is_available():
            return {"available": False}
        
        gpu_name = torch.cuda.get_device_name(self.device_idx)
        gpu_compute = torch.cuda.get_device_capability(self.device_idx)
        
        return {
            "available": True,
            "name": gpu_name,
            "compute_capability": f"{gpu_compute[0]}.{gpu_compute[1]}",
            "device_index": self.device_idx
        }
    
    def get_vram_info(self) -> dict:
        """Returns VRAM usage info."""
        if not torch.cuda.is_available():
            return {"available": False}
        
        total = torch.cuda.get_device_properties(self.device_idx).total_memory / 1024**3
        allocated = torch.cuda.memory_allocated(self.device_idx) / 1024**3
        reserved = torch.cuda.memory_reserved(self.device_idx) / 1024**3
        free = total - allocated
        
        return {
            "available": True,
            "total_gb": total,
            "allocated_gb": allocated,
            "reserved_gb": reserved,
            "free_gb": free,
            "usage_percent": (allocated / total * 100) if total > 0 else 0
        }
    
    def get_peak_vram(self) -> float:
        """Returns peak VRAM allocation in GB."""
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.max_memory_allocated(self.device_idx) / 1024**3
    
    def snapshot(self) -> dict:
        """Take a snapshot of current system state."""
        self._last_snapshot = {
            "cpu": self.get_cpu_info(),
            "ram": self.get_ram_info(),
            "gpu": self.get_gpu_info(),
            "vram": self.get_vram_info(),
            "timestamp": time.time()
        }
        return self._last_snapshot
    
    def print_status(self):
        """Print current system status."""
        snap = self.snapshot()
        
        print("\n" + "=" * 60)
        print("  SYSTEM STATUS")
        print("=" * 60)
        
        cpu = snap["cpu"]
        print(f"  CPU: {cpu['usage_percent']:.1f}% | "
              f"{cpu['cores_logical']} cores | "
              f"{cpu['freq_mhz']:.0f} MHz" if cpu['freq_mhz'] else f"  CPU: {cpu['usage_percent']:.1f}% | {cpu['cores_logical']} cores")
        
        ram = snap["ram"]
        print(f"  RAM: {ram['used_gb']:.1f}/{ram['total_gb']:.1f} GB "
              f"({ram['usage_percent']:.1f}%) | "
              f"Swap: {ram['swap_used_gb']:.1f}/{ram['swap_total_gb']:.1f} GB")
        
        gpu = snap["gpu"]
        if gpu["available"]:
            print(f"  GPU: {gpu['name']}")
        
        vram = snap["vram"]
        if vram["available"]:
            print(f"  VRAM: {vram['allocated_gb']:.1f}/{vram['total_gb']:.1f} GB "
                  f"used ({vram['usage_percent']:.1f}%) | "
                  f"{vram['free_gb']:.1f} GB free")
        
        print("=" * 60)
    
    def start_timing(self):
        """Start timing for execution monitoring."""
        self._start_time = time.time()
    
    def stop_timing(self) -> float:
        """Stop timing and return elapsed seconds."""
        if self._start_time is None:
            return 0.0
        elapsed = time.time() - self._start_time
        self._start_time = None
        return elapsed
    
    def reset_peak_vram(self):
        """Reset peak VRAM statistics."""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device_idx)
    
    def format_time(self, seconds: float) -> str:
        """Format seconds to readable string."""
        if seconds < 60:
            return f"{seconds:.2f}s"
        elif seconds < 3600:
            mins = int(seconds // 60)
            secs = seconds % 60
            return f"{mins}m {secs:.1f}s"
        else:
            hours = int(seconds // 3600)
            mins = int((seconds % 3600) // 60)
            return f"{hours}h {mins}m"


def create_monitor(device: str = "cuda:0") -> SystemMonitor:
    """Factory function to create a monitor instance."""
    return SystemMonitor(device)
