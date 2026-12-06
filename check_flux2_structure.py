"""Проверка структуры экспортированной FLUX.2-папки."""
from pathlib import Path
import json

root = Path("S:/test/models/FLUX.2-klein-9B")

# Проверяем структуру
print("=== Структура папки ===")
total_size = 0
for f in sorted(root.rglob("*")):
    if f.is_file():
        rel = f.relative_to(root).as_posix()
        size = f.stat().st_size
        total_size += size
        if size > 1e6:
            print(f"  {rel:60s} {size/1e6:6.2f} MB")
        else:
            print(f"  {rel:60s} {size:8d} B")
print(f"\n  Итого: {total_size/1e9:.2f} GB")

# Проверяем index.json
print("\n=== Transformer shards ===")
idx = root / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
if idx.exists():
    data = json.loads(idx.read_text())
    shards = set(data["weight_map"].values())
    for s in sorted(shards):
        exists = (root / "transformer" / s).is_file()
        status = "OK" if exists else "MISSING"
        print(f"  {s:50s} {status}")

print("\n=== Text encoder shards ===")
idx = root / "text_encoder" / "model.safetensors.index.json"
if idx.exists():
    data = json.loads(idx.read_text())
    shards = set(data["weight_map"].values())
    for s in sorted(shards):
        exists = (root / "text_encoder" / s).is_file()
        status = "OK" if exists else "MISSING"
        print(f"  {s:50s} {status}")

print("\n=== model_index.json ===")
mi = root / "model_index.json"
if mi.exists():
    data = json.loads(mi.read_text())
    print(f"  _class_name: {data.get('_class_name', 'N/A')}")
    print(f"  _diffusers_version: {data.get('_diffusers_version', 'N/A')}")
    print(f"  subfolders: {list(data.keys())}")
