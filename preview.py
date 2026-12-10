"""
preview.py — авто-предпросмотр сохранённых изображений.

Два режима в одном файле:
  1. import: Previewer — запускает окно-процесс и шлёт ему пути (не блокирует).
  2. python preview.py --viewer: окно tkinter, читает пути из stdin.

Зависимости: stdlib (tkinter) + Pillow. Генерацию не трогает.
Управление: мышь — ресайз, ←/→ — история, Esc — закрыть.
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

from PIL import Image, ImageTk


class Previewer:
    """Шлёт пути картинок в отдельный процесс-окно. Никогда не роняет генерацию."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._proc = None
        if enabled:
            try:
                import tkinter  # noqa: F401
            except ImportError:
                print("[preview] tkinter недоступен — предпросмотр выключен")
                self.enabled = False

    def _spawn(self):
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self._proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--viewer"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", creationflags=flags)

    def show(self, path):
        if not self.enabled:
            return
        try:
            if self._proc is None or self._proc.poll() is not None:
                self._spawn()  # окно закрыли — на следующей картинке откроется заново
            self._proc.stdin.write(f"{Path(path).resolve()}\n")
            self._proc.stdin.flush()
        except (OSError, ValueError) as e:
            print(f"[preview] окно недоступно: {e}")
            self._proc = None


def _read_prompt(path: Path) -> str:
    """Промпт из метаданных (PNG parameters / EXIF UserComment), иначе имя файла."""
    try:
        info = Image.open(path).info or {}
        if "parameters" in info:
            return str(info["parameters"]).split("\n", 1)[0]
        if "exif" in info:
            import piexif, piexif.helper
            uc = piexif.load(info["exif"])["Exif"].get(piexif.ExifIFD.UserComment)
            if uc:
                return piexif.helper.UserComment.load(uc).split("\n", 1)[0]
    except Exception:
        pass
    return path.name


def _viewer():
    import tkinter as tk

    root = tk.Tk()
    root.title("Test_FP8 — preview")
    root.minsize(240, 160)

    # Правая половина экрана, консоль слева.
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    win_w, win_h = sw // 2, sh - 48  # 48px оставляем панели задач
    root.geometry(f"{win_w}x{win_h}+{sw - win_w}+0")

    label = tk.Label(root, bg="#1e1e1e")
    label.pack(fill="both", expand=True)

    history = []  # только пути, не пиксели — RAM почти не растёт
    state = {"i": 0, "img": None, "photo": None}

    def render(_=None):
        img = state["img"]
        if img is None:
            return
        w, h = max(label.winfo_width(), 1), max(label.winfo_height(), 1)
        s = min(w / img.width, h / img.height)  # вписать целиком, без обрезки
        size = (max(int(img.width * s), 1), max(int(img.height * s), 1))
        state["photo"] = ImageTk.PhotoImage(img.resize(size, Image.LANCZOS))
        label.configure(image=state["photo"])

    def load(p: Path):
        img = Image.open(p)
        img.load()
        state["img"] = img.convert("RGB")
        root.title(f"[{state['i'] + 1}/{len(history)}] {_read_prompt(p)[:120]}")
        render()

    def show_path(p: Path):
        history.append(p)
        state["i"] = len(history) - 1
        try:
            load(p)
        except Exception:
            pass

    def step(d: int):
        if not history:
            return
        state["i"] = (state["i"] + d) % len(history)
        try:
            load(history[state["i"]])
        except Exception:
            pass

    # Чтение stdin — в фоновом потоке, чтобы не блокировать mainloop
    q = queue.Queue()

    def reader():
        for line in sys.stdin:
            line = line.strip()
            if line:
                q.put(line)

    threading.Thread(target=reader, daemon=True).start()

    def poll():
        try:
            while True:
                show_path(Path(q.get_nowait()))
        except queue.Empty:
            pass
        root.after(150, poll)

    label.bind("<Configure>", render)          # ресайз мышкой → перерисовка
    root.bind("<Left>", lambda e: step(-1))
    root.bind("<Right>", lambda e: step(1))
    root.bind("<Escape>", lambda e: root.destroy())
    root.after(150, poll)
    root.mainloop()


if __name__ == "__main__":
    if "--viewer" in sys.argv:
        _viewer()
