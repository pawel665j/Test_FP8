"""Экспорт snapshot'ов HF-кэша в проектные папки. Источник только читается.

python export_hf_cache.py --out S:/test/models
python export_hf_cache.py --out S:/test/models --verify-hash
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

GB = 1024 ** 3


def default_cache() -> Path:
    if env := os.environ.get("HF_HUB_CACHE"):
        return Path(env)
    base = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    return base / "hub"


def pick_snapshot(repo_dir: Path) -> Path | None:
    snaps = repo_dir / "snapshots"
    if not snaps.is_dir():
        return None
    ref = repo_dir / "refs" / "main"
    if ref.is_file():
        wanted = snaps / ref.read_text("utf-8").strip()
        if wanted.is_dir():
            return wanted
    dirs = [p for p in snaps.iterdir() if p.is_dir()]
    return max(dirs, key=lambda p: sum(f.is_file() for f in p.rglob("*")), default=None)


def sha256(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def export(cache: Path, out: Path, verify_hash: bool) -> int:
    bad: list[str] = []
    for repo_dir in sorted(cache.glob("models--*")):
        snap = pick_snapshot(repo_dir)
        if snap is None:
            print(f"[skip] {repo_dir.name}: нет snapshots")
            continue
        repo_id = repo_dir.name.removeprefix("models--").replace("--", "/")
        target = out / repo_id.split("/")[-1]
        target.mkdir(parents=True, exist_ok=True)
        copied = reused = total = 0
        files: list[dict] = []

        for src in sorted(p for p in snap.rglob("*") if p.is_file()):
            real = src.resolve()          # ссылка -> blobs/<sha256>
            size = real.stat().st_size
            rel = src.relative_to(snap).as_posix()
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_file() and dst.stat().st_size == size:
                reused += 1
            else:
                tmp = dst.with_name(dst.name + ".part")
                shutil.copy2(real, tmp)
                os.replace(tmp, dst)      # атомарно, обрывов не остаётся
                copied += 1
            entry = {"path": rel, "size": size}
            if verify_hash and re.fullmatch(r"[0-9a-f]{64}", real.name):
                entry["sha256_ok"] = sha256(dst) == real.name
                if not entry["sha256_ok"]:
                    bad.append(f"{repo_id}:{rel}")
            files.append(entry)
            total += size

        (target / "_export_manifest.json").write_text(
            json.dumps({"repo": repo_id, "revision": snap.name, "files": files},
                       indent=2, ensure_ascii=False), "utf-8")
        print(f"{repo_id}: {total / GB:.2f} GB | новых {copied}, было {reused} -> {target}")

    for item in bad:
        print(f"[FAIL sha256] {item}")
    return 1 if bad else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=default_cache())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-hash", action="store_true")
    args = parser.parse_args()
    raise SystemExit(export(args.cache, args.out, args.verify_hash))
