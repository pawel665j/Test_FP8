#!/usr/bin/env python3
"""
🧈 ХРЕНЬ НА ПОСТНОМ МАСЛЕ 🧈
Система цветов и форматирования консоли.
"""

import sys
import os

# ANSI цвета
class Colors:
    """Палитра цветов для консоли."""
    
    # Базовые
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    UNDERLINE = "\033[4m"
    BLINK = "\033[5m"
    
    # Основные цвета
    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    
    # Яркие цвета
    BRIGHT_BLACK = "\033[90m"
    BRIGHT_RED = "\033[91m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_YELLOW = "\033[93m"
    BRIGHT_BLUE = "\033[94m"
    BRIGHT_MAGENTA = "\033[95m"
    BRIGHT_CYAN = "\033[96m"
    BRIGHT_WHITE = "\033[97m"
    
    # Фон
    BG_BLACK = "\033[40m"
    BG_RED = "\033[41m"
    BG_GREEN = "\033[42m"
    BG_YELLOW = "\033[43m"
    BG_BLUE = "\033[44m"
    BG_MAGENTA = "\033[45m"
    BG_CYAN = "\033[46m"
    BG_WHITE = "\033[47m"
    
    # Яркий фон
    BG_BRIGHT_BLACK = "\033[100m"
    BG_BRIGHT_RED = "\033[101m"
    BG_BRIGHT_GREEN = "\033[102m"
    BG_BRIGHT_YELLOW = "\033[103m"
    BG_BRIGHT_BLUE = "\033[104m"
    BG_BRIGHT_MAGENTA = "\033[105m"
    BG_BRIGHT_CYAN = "\033[106m"
    BG_BRIGHT_WHITE = "\033[107m"


def _supports_color():
    """Проверяет поддержку цветов в терминале."""
    # Простая и надёжная проверка
    if not hasattr(sys.stdout, 'isatty'):
        return False
    if not sys.stdout.isatty():
        return False
    # Windows 10+ поддерживает ANSI по умолчанию
    return True


def _dw(s: str) -> int:
    """Display width: emoji/Wide/Fullwidth = 2, ASCII = 1."""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _row(text: str, width: int = 79) -> str:
    """Одна строка рамки: ║ text ║ с выравниванием по центру."""
    pad = width - 2 - _dw(text)
    left = pad // 2
    return "║" + " " * left + text + " " * (pad - left) + "║"


# Глобальный флаг поддержки цветов
COLOR_ENABLED = _supports_color()

if not COLOR_ENABLED:
    # Динамически: любые новые константы Colors автоматически пустые
    Colors = type("DisabledColors", (), {k: "" for k in vars(Colors) if k.isupper()})


def cprint(text: str, color: str = "", bold: bool = False, bg: str = "", end: str = "\n"):
    """Раскрашенный print."""
    prefix = ""
    if bold:
        prefix += Colors.BOLD
    if color:
        prefix += color
    if bg:
        prefix += bg
    suffix = Colors.RESET
    print(f"{prefix}{text}{suffix}", end=end)


def banner(text: str, width: int = 60):
    """Красивый баннер с текстом по центру."""
    border = Colors.CYAN + "━" * width + Colors.RESET
    tw = _dw(text)
    padding = (width - tw - 2) // 2
    if padding < 1:
        padding = 1
    line = Colors.CYAN + "┃" + Colors.RESET + " " * padding + Colors.BOLD + text + Colors.RESET + " " * (width - padding - tw - 2) + Colors.CYAN + "┃" + Colors.RESET
    print()
    print(border)
    print(line)
    print(border)
    print()


def project_logo():
    """Логотип проекта 'Хрень на постном масле'."""
    W = 79
    rows_text = [
        "🧈 ХРЕНЬ НА ПОСТНОМ МАСЛЕ 🧈",
        "FLUX 2 + KREA2 TURBO — 2x GPU 16GB FP8",
        "Blackwell (sm_120) | FP8 GEMM | No Forge",
    ]
    print(f"\n{Colors.BG_YELLOW}{Colors.BLACK}{Colors.BOLD}")
    print("╔" + "═" * (W - 2) + "╗")
    for s in rows_text:
        print(_row(s, W))
    print("╚" + "═" * (W - 2) + "╝" + Colors.RESET)


def section(title: str, icon: str = "▸"):
    """Заголовок секции."""
    print(f"\n{Colors.BOLD}{Colors.CYAN}{icon} {title} {Colors.CYAN}{'─' * (50 - len(title) - 2)}{Colors.RESET}")


def success(msg: str):
    """Успешное сообщение."""
    cprint(f"  ✓ {msg}", Colors.GREEN, bold=True)


def error(msg: str):
    """Ошибка."""
    cprint(f"  ✗ {msg}", Colors.RED, bold=True)


def warning(msg: str):
    """Предупреждение."""
    cprint(f"  ⚠ {msg}", Colors.YELLOW, bold=True)


def info(msg: str):
    """Информация."""
    cprint(f"  → {msg}", Colors.BLUE)


def debug(msg: str):
    """Отладочная информация."""
    cprint(f"  [DEBUG] {msg}", Colors.DIM + Colors.BRIGHT_BLACK)


def stage(name: str, num: int, total: int = 0):
    """Текущий этап."""
    if total > 0:
        label = f"STAGE {num}/{total}"
    else:
        label = f"STAGE {num}"
    cprint(f"\n{Colors.BOLD}{Colors.MAGENTA}◈ {label}: {name}{Colors.RESET}", end="")


def progress_bar(current: int, total: int, width: int = 30, label: str = ""):
    """Прогресс-бар."""
    percent = current / total if total > 0 else 0
    filled = int(width * percent)
    bar = Colors.GREEN + "█" * filled + Colors.RESET + Colors.DIM + "░" * (width - filled) + Colors.RESET
    if label:
        cprint(f"  {label}", end="")
    cprint(f" [{bar}] {current}/{total} ({percent:.0%})", end="\n")


def timing(label: str, seconds: float, color: str = Colors.CYAN):
    """Время выполнения."""
    cprint(f"  ⏱ {label}: {seconds:.2f}s", color)


def vram_info(allocated: float, total: float, peak: float = 0):
    """Информация о VRAM."""
    percent = (allocated / total * 100) if total > 0 else 0
    color = Colors.GREEN if percent < 70 else Colors.YELLOW if percent < 90 else Colors.RED
    cprint(f"  🎮 VRAM: {allocated:.2f}/{total:.2f} GB ({percent:.0f}%){f' | Peak: {peak:.2f}' if peak > 0 else ''}", color)


def cpu_info(usage: float):
    """Информация о CPU."""
    color = Colors.GREEN if usage < 70 else Colors.YELLOW if usage < 90 else Colors.RED
    cprint(f"  💻 CPU: {usage:.1f}%", color)


def ram_info(used: float, total: float):
    """Информация о RAM."""
    percent = (used / total * 100) if total > 0 else 0
    color = Colors.GREEN if percent < 70 else Colors.YELLOW if percent < 90 else Colors.RED
    cprint(f"  🧠 RAM: {used:.1f}/{total:.1f} GB ({percent:.0f}%)", color)


def file_saved(path: str):
    """Сохранённый файл."""
    cprint(f"  💾 Saved: {path}", Colors.BRIGHT_GREEN)


def model_loaded(name: str, device: str):
    """Загруженная модель."""
    cprint(f"  📦 Model: {name} → {device}", Colors.BRIGHT_YELLOW)


def separator(char: str = "─", length: int = 60):
    """Разделитель."""
    cprint(char * length, Colors.DIM + Colors.BRIGHT_BLACK)
