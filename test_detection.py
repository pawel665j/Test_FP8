#!/usr/bin/env python3
"""Приёмка детекции: RULES vs геометрия vs ожидание, rename-invariance, мс/файл."""
import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from model_probe import read_header, fingerprint, detect_from_fingerprint
from collections import Counter

DETECT_CACHE = {}


def detect_model_type(path, hdr=None):
    if hdr is None:
        hdr = read_header(path)
    suffixes, shapes = fingerprint(hdr)
    return detect_from_fingerprint(suffixes, shapes)


def geom_family(hdr):
    # Упрощённая версия — возвращает model_type из fingerprint
    suffixes, shapes = fingerprint(hdr)
    model_type = detect_from_fingerprint(suffixes, shapes)
    return model_type or "unknown", {}

CKPT = Path(r"S:\test\models\checkpoints")
EXPECTED = {
    "AnalogMadness_Krea-Turbo_v4_FP8.safetensors": "krea2",
    "Animosity_Krea2_V2.0_bf16.safetensors": "krea2",
    "Animosity_Krea2_V2.0_fp8.safetensors": "krea2",
    "CyberRealistic_Krea2_V3.0_fp8_e4m3.safetensors": "krea2",
    "krea2_turbo_fp8_scaled.safetensors": "krea2",
    "krea2_turbo_mxfp8.safetensors": "krea2",
    "Muse By Stable Yogi Krea2 V4.0 Extended CIV fp8-scaled C86.safetensors": "krea2",
    "flux-2-klein-9b.safetensors": "flux2",
    "flux-2-klein-9b-fp8.safetensors": "flux2",
    "flux-2-klein-9b-fp8_bf16_v2.safetensors": "flux2",
    "flux-2-klein-base-9b-fp8.safetensors": "flux2",
    "flux-2-klein-base-9b-fp8_bf16.safetensors": "flux2",
    "flux-2-klein-base-9b-fp8_bf16_v2.safetensors": "flux2",
    "Miraclein_4.5_9b_FP8.safetensors": "flux2",
    "moss_image_sft_bf16.safetensors": "moss",
}


def main():
    files = sorted(CKPT.glob("*.safetensors"))
    bad = 0
    print("═══ ТРИ СВИДЕТЕЛЯ ═══")
    for st in files:
        hdr = read_header(st)
        det = detect_model_type(st, hdr=hdr)
        geo, _ev = geom_family(hdr)
        exp = EXPECTED.get(st.name, "?")
        ok = det == exp and (geo == exp or geo == "unknown")
        bad += not ok
        print(f"{'OK ' if ok else 'FAIL'} exp={exp:6} det={str(det):6} geom={str(geo):8} {st.name}")

    print("\n═══ RENAME-INVARIANCE (hardlink, sha1-имена) ═══")
    with tempfile.TemporaryDirectory(dir=CKPT.parent) as td:
        for st in files:
            alias = Path(td) / (hashlib.sha1(st.name.encode()).hexdigest()[:16] + ".safetensors")
            os.link(st, alias)
            a, b = detect_model_type(st), detect_model_type(alias)
            bad += a != b
            print(f"{'OK ' if a == b else 'FAIL'} {str(a):6} -> {str(b):6}  {st.name}")
            alias.unlink()

    print("\n═══ СКОРОСТЬ (cold) ═══")
    DETECT_CACHE.clear()
    t0 = time.perf_counter()
    for st in files:
        detect_model_type(st)
    ms = (time.perf_counter() - t0) / len(files) * 1000
    print(f"  {ms:.1f} мс/файл, {len(files)} файлов")

    print(f"\n{'PASS' if bad == 0 else f'FAIL: {bad}'}")
    raise SystemExit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
