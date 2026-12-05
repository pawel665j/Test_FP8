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


# Глобальный флаг поддержки цветов
COLOR_ENABLED = _supports_color()

if not COLOR_ENABLED:
    # Если цвета не поддерживаются — все цвета пустые строки
    class DisabledColors:
        RESET = ""
        BOLD = ""
        DIM = ""
        UNDERLINE = ""
        BLACK = ""
        RED = ""
        GREEN = ""
        YELLOW = ""
        BLUE = ""
        MAGENTA = ""
        CYAN = ""
        WHITE = ""
        BRIGHT_BLACK = ""
        BRIGHT_RED = ""
        BRIGHT_GREEN = ""
        BRIGHT_YELLOW = ""
        BRIGHT_BLUE = ""
        BRIGHT_MAGENTA = ""
        BRIGHT_CYAN = ""
        BRIGHT_WHITE = ""
        BG_BLACK = ""
        BG_RED = ""
        BG_GREEN = ""
        BG_YELLOW = ""
        BG_BLUE = ""
        BG_MAGENTA = ""
        BG_CYAN = ""
        BG_WHITE = ""
    
    Colors = DisabledColors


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
    padding = (width - len(text) - 2) // 2
    if padding < 1:
        padding = 1
    line = Colors.CYAN + "┃" + Colors.RESET + " " * padding + Colors.BOLD + text + Colors.RESET + " " * (width - padding - len(text) - 2) + Colors.CYAN + "┃" + Colors.RESET
    print()
    print(border)
    print(line)
    print(border)
    print()


def project_logo():
    """Логотип проекта 'Хрень на постном масле'."""
    logo = f"""
{Colors.BG_YELLOW}{Colors.BLACK}{Colors.BOLD}
{'╔' + '╗'.ljust(79, '═') + '╣'}
{'║' + '  🧈 ХРЕНЬ НА ПОСТНОМ МАСЛЕ 🧈  '.center(79) + '║'}
{'║' + '  FLUX 2 + KREA2 TURBO — 2x GPU 16GB FP8  '.center(79) + '║'}
{'║' + '  Blackwell (sm_120) | FP8 GEMM | No Forge  '.center(79) + '║'}
{'╚' + '╝'.ljust(79, '═') + '╣'}
{Colors.RESET}"""
    print(logo)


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
