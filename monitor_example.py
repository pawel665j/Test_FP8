#!/usr/bin/env python3
"""
Пример использования SystemMonitor для мониторинга системы.
"""
from monitor import SystemMonitor
import time


def example_basic_monitoring():
    """Базовый пример мониторинга."""
    print("=" * 60)
    print("  БАЗОВЫЙ МОНИТОРИНГ")
    print("=" * 60)
    
    monitor = SystemMonitor("cuda:0")
    
    # Мгновенный снимок
    print("\n[1] Текущий статус системы:")
    monitor.print_status()
    
    # Индивидуальные данные
    print("\n[2] Детальная информация:")
    
    cpu = monitor.get_cpu_info()
    print(f"  CPU Usage: {cpu['usage_percent']:.1f}%")
    print(f"  CPU Freq: {cpu['freq_mhz']:.0f} MHz")
    print(f"  CPU Cores: {cpu['cores_logical']}")
    
    ram = monitor.get_ram_info()
    print(f"  RAM Used: {ram['used_gb']:.1f}/{ram['total_gb']:.1f} GB")
    print(f"  RAM Free: {ram['available_gb']:.1f} GB")
    print(f"  Swap Used: {ram['swap_used_gb']:.1f}/{ram['swap_total_gb']:.1f} GB")
    
    gpu = monitor.get_gpu_info()
    if gpu["available"]:
        print(f"  GPU Name: {gpu['name']}")
        print(f"  GPU Compute: {gpu['compute_capability']}")
    
    vram = monitor.get_vram_info()
    if vram["available"]:
        print(f"  VRAM Used: {vram['allocated_gb']:.1f}/{vram['total_gb']:.1f} GB")
        print(f"  VRAM Free: {vram['free_gb']:.1f} GB")
        print(f"  VRAM Usage: {vram['usage_percent']:.1f}%")


def example_timing():
    """Пример измерения времени."""
    print("\n" + "=" * 60)
    print("  ИЗМЕРЕНИЕ ВРЕМЕНИ")
    print("=" * 60)
    
    monitor = SystemMonitor("cuda:0")
    
    print("\n[1] Начало таймера...")
    monitor.start_timing()
    
    print("[2] Имитация работы (2.5 сек)...")
    time.sleep(2.5)
    
    elapsed = monitor.stop_timing()
    print(f"[3] Завершено за: {elapsed:.2f}с")
    print(f"    Форматировано: {monitor.format_time(elapsed)}")
    
    # Другой пример с таймером
    print("\n[4] Другой пример:")
    monitor.start_timing()
    time.sleep(0.5)
    
    elapsed = monitor.stop_timing()
    print(f"    Затрачено: {monitor.format_time(elapsed)}")


def example_peak_vram():
    """Пример отслеживания пикового VRAM."""
    print("\n" + "=" * 60)
    print("  ОТСЛЕЖИВАНИЕ ПИКОВОГО VRAM")
    print("=" * 60)
    
    monitor = SystemMonitor("cuda:0")
    
    print("\n[1] Сброс статистики peak VRAM...")
    monitor.reset_peak_vram()
    
    print("[2] Текущий VRAM:")
    vram = monitor.get_vram_info()
    print(f"    {vram['allocated_gb']:.2f}/{vram['total_gb']:.2f} GB")
    
    print("[3] Peak VRAM (сброс):")
    print(f"    {monitor.get_peak_vram():.2f} GB")
    
    print("[4] Пиковый VRAM после сброса всегда 0.0")


def example_cpu_ram_only():
    """Пример мониторинга без GPU."""
    print("\n" + "=" * 60)
    print("  МОНИТОРИНГ ТОЛЬКО CPU И RAM")
    print("=" * 60)
    
    monitor = SystemMonitor("cpu")
    
    print("\n[1] CPU-only monitor:")
    cpu = monitor.get_cpu_info()
    print(f"  CPU: {cpu['usage_percent']:.1f}%")
    
    ram = monitor.get_ram_info()
    print(f"  RAM: {ram['used_gb']:.1f}/{ram['total_gb']:.1f} GB")
    
    print("\n[2] GPU information (disabled):")
    gpu = monitor.get_gpu_info()
    print(f"  Available: {gpu.get('available', False)}")


if __name__ == "__main__":
    example_basic_monitoring()
    example_timing()
    example_peak_vram()
    example_cpu_ram_only()
    
    print("\n" + "=" * 60)
    print("  ГОТОВО")
    print("=" * 60)
