r"""
keydiff.py — сравнить диалекты ключей: рабочий файл против падающего.
Проект не меняет, GPU не трогает, читает только заголовки safetensors.
"""
from __future__ import annotations

import json
import struct
import sys
from collections import Counter
from pathlib import Path

import torch
from diffusers import Krea2Transformer2DModel
from collections import Counter

CKPT = Path("S:/test/models/checkpoints")
FILES = {
    "ok": CKPT / "krea2_turbo_fp8_scaled.safetensors",
    "bad": CKPT / "CyberRealistic_Krea2_V3.0_fp8_e4m3.safetensors",
}
REPO = "S:/test/models/Krea-2-Turbo-Diffusers"
PREFIXES = ("model.diffusion_model.", "diffusion_model.", "model.")
OUT = Path("S:/test/reports/keydiff.json")


def header(path: Path) -> dict:
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return {k: v for k, v in json.loads(f.read(n)).items() if k != "__metadata__"}


def strip_prefix(key: str) -> str:
    for p in PREFIXES:
        if key.startswith(p):
            return key[len(p):]
    return key


def main() -> None:
    sys.path.insert(0, "S:/test")
    from krea_generator import rename_krea2_raw_to_diffusers as rename

    cfg = Krea2Transformer2DModel.load_config(REPO, subfolder="transformer")
    with torch.device("meta"):
        net = Krea2Transformer2DModel.from_config(cfg)
    exp = {k: tuple(v.shape) for k, v in net.state_dict().items()}
    print(f"expected(diffusers)={len(exp)}  первые: {list(exp)[:6]}")

    report = {"expected": len(exp), "files": {}}
    for tag, path in FILES.items():
        h = header(path)
        raw = list(h)
        bare = [strip_prefix(k) for k in raw]
        km = rename({k: k for k in raw})
        km_strip = rename({k: k for k in bare})

        hit = sum(k in km for k in exp)
        hit_strip = sum(k in km_strip for k in exp)
        hit_bare = sum(k in exp for k in bare)
        missing = [k for k in exp if k not in km]

        print(f"\n── {tag}: {path.name}  тензоров={len(raw)}")
        print(f"  префиксы: {Counter('.'.join(k.split('.')[:2]) for k in raw).most_common(5)}")
        print(f"  rename как есть    : {hit}/{len(exp)}")
        print(f"  rename после strip : {hit_strip}/{len(exp)}")
        print(f"  strip без rename   : {hit_bare}/{len(exp)}")

        cand = {}
        for key in missing[:6]:
            want = exp[key]
            stem = key.split(".")[0]
            by_name = [k for k in raw if stem in k][:5]
            by_shape = [k for k, v in h.items() if tuple(v["shape"]) == want][:5]
            cand[key] = {"shape": list(want), "by_name": by_name, "by_shape": by_shape}
            print(f"  ? {key} {want}\n      имя  : {by_name}\n      форма: {by_shape}")

        report["files"][tag] = {
            "tensors": len(raw), "rename": hit, "rename_stripped": hit_strip,
            "bare_in_exp": hit_bare, "missing": missing[:40], "candidates": cand,
            "u8": [k for k, v in h.items() if v["dtype"] == "U8"][:5],
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    fp8 = [k for k, v in h.items()
            if v["dtype"].startswith("F8") and k.endswith(".weight")]
    print(f"  fp8 по группам: {dict(Counter(strip_prefix(k).split('.')[0] for k in fp8))}")


if __name__ == "__main__":
    main()