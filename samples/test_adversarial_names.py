#!/usr/bin/env python3
"""test_adversarial_names.py — детектор не должен верить имени-ловушке."""
import os
import tempfile
from pathlib import Path

from model_detector import detect_model_type, _DETECT_CACHE

CKPT = Path(r"S:\test\models\checkpoints")
SRC = {"krea2": "krea2_turbo_fp8_scaled.safetensors", "flux2": "flux-2-klein-9b-fp8.safetensors"}
TRAPS = {"krea2": ["flux-2-klein-base-9b.safetensors", "base_raw_distilled.safetensors"],
         "flux2": ["krea2_turbo_fp8_scaled.safetensors", "Animosity_Krea2_V9.9.safetensors"]}

bad = 0
with tempfile.TemporaryDirectory(dir=CKPT.parent) as td:
    for fam, names in TRAPS.items():
        for name in names:
            alias = Path(td) / name
            os.link(CKPT / SRC[fam], alias)
            _DETECT_CACHE.clear()
            got = detect_model_type(alias)
            ok = got == fam
            bad += not ok
            print(f"{'OK ' if ok else 'FAIL'} trap={name:42} got={got}")
            alias.unlink()
print("PASS" if bad == 0 else f"FAIL: {bad}")
raise SystemExit(0 if bad == 0 else 1)
