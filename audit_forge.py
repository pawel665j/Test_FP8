#!/usr/bin/env python3
"""audit_forge.py — ни один модуль тракта генерации не тянет Forge."""
import ast, sys
from pathlib import Path

FORGE_ROOTS = ("backend", "modules", "comfy", "comfy_extras", "ldm_patched")
GENERATION_PATH = {
    "main_menu", "main_utils", "app_config", "run", "model_cache",
    "flux2_generator", "krea_generator", "convert_fp8_checkpoint",
    "config_loader", "config_defaults", "normalize_configs",
    "model_detector", "model_probe", "model_keys", "model_test",
    "saves", "colors", "monitor", "blackwell_optimizer", "image_viewer",
}


def hits(path):
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    out = []
    for n in ast.walk(tree):
        mods = ([a.name for a in n.names] if isinstance(n, ast.Import)
                else [n.module] if isinstance(n, ast.ImportFrom) and n.module else [])
        out += [(n.lineno, m) for m in mods if m.split(".")[0] in FORGE_ROOTS]
    return out


def main():
    root, bad = Path(__file__).parent, False
    for p in sorted(root.glob("*.py")):
        h = hits(p)
        if not h:
            continue
        on_path = p.stem in GENERATION_PATH
        print(f"[{'FAIL' if on_path else 'warn'}] {p.name}: " +
              ", ".join(f"L{ln}:{m}" for ln, m in h))
        bad |= on_path
    print("\nтракт генерации:", "ЗАГРЯЗНЁН" if bad else "ЧИСТ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
