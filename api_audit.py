#!/usr/bin/env python3
"""api_audit.py — проверяет какие функции model_detector нужны другим файлам."""
import ast, pathlib, sys

sys.path.insert(0, "S:/test")
import model_detector

need = {}
for p in pathlib.Path("S:/test").glob("*.py"):
    if p.name == "model_detector.py":
        continue
    try:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module == "model_detector":
                for a in n.names:
                    need.setdefault(a.name, set()).add(p.name)
    except Exception:
        pass

have = set(dir(model_detector))
missing = {k: v for k, v in need.items() if k not in have}
for name, users in sorted(missing.items()):
    print(f"MISSING {name:<40} <- {', '.join(sorted(users))}")
print(f"\nвсего нужно: {len(need)} | отсутствует: {len(missing)}")
