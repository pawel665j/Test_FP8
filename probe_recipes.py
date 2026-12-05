r"""probe_recipes.py — классификация рецептов квантования по парам weight/scale.
  python probe_recipes.py S:\test\models\text_encoder\mistral_3_small_flux2_fp4_mixed.safetensors
"""
import json, struct, sys
from collections import Counter
from pathlib import Path

def read_header(path: Path) -> dict:
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h

def classify(hdr: dict):
    recipes, examples = Counter(), {}
    for key, t in hdr.items():
        if not key.endswith(".weight"):
            continue
        base = key[:-len("weight")]
        ws, ws2 = hdr.get(base + "weight_scale"), hdr.get(base + "weight_scale_2")
        dt, shape = t["dtype"], t["shape"]
        if dt == "U8" and ws and ws2:
            r = "nvfp4"
            d = {"w": [dt, shape], "scale": [ws["dtype"], ws["shape"]],
                 "scale_2": [ws2["dtype"], ws2["shape"]],
                 "K_from_w_x2": shape[1] * 2, "K_from_scale_x16": ws["shape"][1] * 16}
        elif dt == "F8_E4M3" and ws and not ws2:
            r = "fp8_tensorwise"
            d = {"w": [dt, shape], "scale": [ws["dtype"], ws["shape"]]}
        else:
            r, d = f"plain_{dt}", None
        recipes[r] += 1
        if d and r not in examples:
            examples[r] = {"key": key, **d}
    return recipes, examples

for p in sys.argv[1:]:
    rec, ex = classify(read_header(Path(p)))
    print(Path(p).name, dict(rec))
    print(json.dumps(ex, indent=2))
