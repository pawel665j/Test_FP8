"""model_geometry.py — второй свидетель: counts + формы. Имена модулей не участвуют."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

BLOCK_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\.(\d+)\.(.+)$")
PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.", "model.")
QUANT = ("input_scale", "weight_scale", "scale_weight", "scale_input",
         "activation_scale", "comfy_quant", "comfy_quant_scale")


def _clean(k: str) -> str:
    for p in PREFIXES:
        if k.startswith(p):
            return k[len(p):]
    return k


def geometry(hdr: dict):
    layers, fam_shapes = defaultdict(set), defaultdict(Counter)
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        s = _clean(k)
        if s.endswith(QUANT):
            continue
        m = BLOCK_RE.match(s)
        if m:
            layers[m.group(1)].add(int(m.group(2)))
            fam_shapes[m.group(1)][tuple(v.get("shape", ()))] += 1
    return layers, fam_shapes


def geom_family(hdr: dict):
    layers, fam_shapes = geometry(hdr)
    for fam, shapes in fam_shapes.items():
        if shapes.get((6144, 6144)) and shapes.get((1536, 6144)):
            return "krea2", {"fam": fam, "layers": len(layers[fam]), "gqa": "48:12"}
        if shapes.get((12288, 4096)) and shapes.get((36864, 4096)):
            return "flux2", {"fam": fam, "qkv": "merged"}
        if shapes.get((4096, 4096)) and len(layers.get("transformer_blocks", ())) == 8:
            return "flux2", {"fam": fam, "qkv": "split"}
    return "unknown", {}
