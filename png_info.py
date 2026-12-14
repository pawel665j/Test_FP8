#!/usr/bin/env python3
r"""
png_info.py — чтение метаданных генерации из изображений (консольный аналог PNG INFO в UI).
Форматы: PNG-чанк "parameters" (A1111/Forge), JPEG/WEBP EXIF UserComment, JPEG comment.
Запуск:
  .venv\Scripts\python.exe png_info.py "S:\test\output\142530_123456.png"
  .venv\Scripts\python.exe png_info.py --json img1.png img2.webp
  .venv\Scripts\python.exe png_info.py          # интерактив: путь или drag-drop файла в окно
Откат = удалить файл. Ничего не пишет.
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path
from PIL import Image

try:
    import piexif
    import piexif.helper
except ImportError:
    piexif = None


def extract_meta(path):
    im = Image.open(path)
    im.load()
    if "parameters" in im.info:
        return str(im.info["parameters"]), "parameters"
    exif = im.info.get("exif")
    if exif and piexif is not None:
        try:
            uc = piexif.load(exif).get("Exif", {}).get(piexif.ExifIFD.UserComment)
            if uc:
                return piexif.helper.UserComment.load(uc), "EXIF UserComment"
        except Exception:
            pass
    c = im.info.get("comment")
    if c:
        return (c.decode("utf-8", "replace") if isinstance(c, bytes) else str(c)), "comment"
    txt = {k: v for k, v in im.info.items() if isinstance(v, str) and k != "exif"}
    if txt:
        return json.dumps(txt, ensure_ascii=False, indent=2), "text chunks"
    return "", ""


def parse_a1111(text):
    m = None
    for m in re.finditer(r"^Steps: .+$", text, re.M):   # последняя строка параметров
        pass
    if m is None:
        return None
    head = text[:m.start()].rstrip("\n")
    nm = None
    for nm in re.finditer(r"^Negative prompt:\s?", head, re.M):
        pass
    if nm is not None:
        prompt, neg = head[:nm.start()].rstrip("\n"), head[nm.end():]
    else:
        prompt, neg = head, ""
    out = {"prompt": prompt, "negative_prompt": neg}
    for k, v in re.findall(r"([A-Za-z][A-Za-z ]*?):\s*([^,]+?)(?:,\s|$)", m.group(0)):
        out[k.strip()] = v.strip()
    return out


def show(path, as_json=False):
    p = Path(path)
    if not p.is_file():
        print(f"[!] Нет файла: {p}")
        return
    raw, src = extract_meta(p)
    parsed = parse_a1111(raw) if raw else None
    if as_json:
        print(json.dumps({"file": str(p), "source": src, "raw": raw, "parsed": parsed},
                         ensure_ascii=False, indent=2))
        return
    print("=" * 70)
    print(f"{p.name}   [{src or 'нет метаданных'}]")
    print("=" * 70)
    if not raw:
        print("  Метаданных нет.")
        return
    if parsed:
        print(f"  Prompt   : {parsed['prompt']}")
        print(f"  Negative : {parsed['negative_prompt'] or '(пусто)'}")
        for k in ("Steps", "Sampler", "CFG scale", "Seed", "Size", "Model"):
            if k in parsed:
                print(f"  {k:<9}: {parsed[k]}")
    else:
        print(raw)


def main():
    args = sys.argv[1:]
    as_json = "--json" in args
    files = [a for a in args if a != "--json"]
    if files:
        for f in files:
            show(f, as_json)
        return
    print("png_info — перетащи файл в это окно или введи путь (пустая строка = выход)")
    while True:
        try:
            s = input("  > ").strip().strip('"')
        except (EOFError, KeyboardInterrupt):
            break
        if not s:
            break
        show(s, as_json)


if __name__ == "__main__":
    main()
