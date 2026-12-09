r"""facts2.py — форма mod.lin и число fp8 у обоих файлов. GPU не трогает."""
import json
import struct
from pathlib import Path

CKPT = Path("S:/test/models/checkpoints")
FILES = ("krea2_turbo_fp8_scaled.safetensors",
         "CyberRealistic_Krea2_V3.0_fp8_e4m3.safetensors")
W_SCALE = (".weight_scale", ".scale_weight")
A_SCALE = (".input_scale", ".scale_input", ".activation_scale")


def hdr(p: Path) -> dict:
    with p.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return {k: v for k, v in json.loads(f.read(n)).items() if k != "__metadata__"}


for name in FILES:
    h = hdr(CKPT / name)
    mod = [k for k in h if k.endswith(".mod.lin")]
    fp8 = [k for k, v in h.items() if v["dtype"].startswith("F8") and k.endswith(".weight")]
    scaled = sum(any(k[:-7] + s in h for s in W_SCALE) for k in fp8)
    print(f"\n{name}")
    print(f"  mod.lin   : {len(mod)} шт, форма {h[mod[0]]['shape'] if mod else '—'}")
    print(f"  fp8-весов : {len(fp8)}  со скейлом: {scaled}")
    print(f"  тензоров  : {len(h)}  скейлов: {sum(k.endswith(W_SCALE + A_SCALE) for k in h)}")