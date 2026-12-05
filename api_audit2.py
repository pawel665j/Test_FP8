#!/usr/bin/env python3
"""api_audit2.py — полный аудит API model_probe/model_keys/model_detector.

Проверяет:
- rglob по всем поддиректориям (backend/, diffusion_engine/, sampling/, prompt/, cnets/, pixeldit/)
- import X as Y + Y.func() (не только from X import name)
- Все три модуля: model_detector, model_probe, model_keys
"""
import ast
import pathlib
import importlib

ROOT = pathlib.Path("S:/test")
SKIP = {".venv", "__pycache__", ".idea", ".gigaide", ".gigacode", "output", "models", "configs"}
TARGETS = {"model_detector", "model_probe", "model_keys"}

need = {}

for p in ROOT.rglob("*.py"):
    # Пропускаем скрытые/системные папки
    if SKIP & set(p.parts):
        continue
    rel = str(p.relative_to(ROOT))
    try:
        tree = ast.parse(p.read_text(encoding="utf-8"))
    except SyntaxError as e:
        print(f"SYNTAX {rel}: {e}")
        continue
    
    # Собираем алиасы: import model_detector as md
    alias = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name in TARGETS:
                    alias[a.asname or a.name] = a.name
    
    # from model_detector import probe_file
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module in TARGETS:
            for a in n.names:
                need.setdefault((n.module, a.name), set()).add(rel)
    
    # md.remap_vae_keys(...)
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in alias:
            need.setdefault((alias[n.value.id], n.attr), set()).add(rel)

# Проверяем каждый target модуль
total_missing = 0
for mod in sorted(TARGETS):
    try:
        # Добавляем S:/test в sys.path
        import sys
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        have = set(dir(importlib.import_module(mod)))
    except Exception as e:
        print(f"{mod}: IMPORT FAIL {e}")
        continue
    
    total = [k for k in need if k[0] == mod]
    miss = sorted(k[1] for k in total if k[1] not in have)
    
    print(f"\n{mod}: нужно {len(total)} | нет {len(miss)}")
    if miss:
        total_missing += len(miss)
        for name in miss:
            users = sorted(need[(mod, name)])
            print(f"  MISSING {name:<34} <- {', '.join(users)}")

print(f"\n{'='*60}")
print(f"ВСЕГО: {sum(1 for k in need if k[0] in TARGETS)} нужно | {total_missing} отсутствует")
if total_missing == 0:
    print("OK: все импорты на месте")
else:
    print(f"Нужно починить {total_missing} отсутствующих функций")
