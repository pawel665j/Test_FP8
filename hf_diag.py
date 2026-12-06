"""Диагностика HF-кэша: сколько реальных копий и всё ли докачалось."""
import json
import os
from pathlib import Path

HUB = Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache" / "huggingface" / "hub")
GB = 1024 ** 3

for repo in sorted(HUB.glob("models--*")):
    snaps = repo / "snapshots"
    if not snaps.is_dir():
        print(f"{repo.name}: snapshots отсутствует")
        continue
    blobs = sum(f.stat().st_size for f in (repo / "blobs").glob("*") if f.is_file())
    files = [f for f in snaps.rglob("*") if f.is_file()]
    links = sum(f.is_symlink() for f in files)
    real = sum(f.stat().st_size for f in files if not f.is_symlink())
    print(f"\n{repo.name}")
    print(f"  blobs:     {blobs / GB:6.2f} GB")
    print(f"  snapshots: {real / GB:6.2f} GB  (ссылок {links} из {len(files)})")
    print(f"  на диске:  {(blobs + real) / GB:6.2f} GB")
    ref = repo / "refs" / "main"
    sha = ref.read_text("utf-8").strip() if ref.is_file() else "?"
    snap = snaps / sha
    print(f"  revision:  {sha} (exists={snap.is_dir()})")
    for idx in snap.rglob("*.index.json"):
        shards = set(json.loads(idx.read_text("utf-8"))["weight_map"].values())
        missing = [s for s in sorted(shards) if not (idx.parent / s).is_file()]
        print(f"  {idx.parent.name}: шардов {len(shards)}, нет: {missing or 'всё на месте'}")
