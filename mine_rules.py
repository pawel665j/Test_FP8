#!/usr/bin/env python3
"""mine_rules.py — добыча уникальных маркеров из эталонов. Только заголовки safetensors."""
from __future__ import annotations
import json, re, struct
from pathlib import Path

MODELS = Path(r"S:\test\models")
CKPT = MODELS / "checkpoints"
BLOCK_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\.(\d+)\.(.+)$")
PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.", "model.")
QUANT = ("input_scale", "weight_scale", "scale_weight", "scale_input",
         "activation_scale", "comfy_quant", "comfy_quant_scale")
BOOTSTRAP = {"flux2": "double_stream_modulation_", "krea2": "txtfusion.", "krea2_alt": "last.modulation.", "flux": "img_mod.lin"}


def read_header(p: Path) -> dict:
    with p.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def norm(k: str):
    for pre in PREFIXES:
        if k.startswith(pre):
            k = k[len(pre):]
            break
    if k.endswith(QUANT):
        return None
    m = BLOCK_RE.match(k)
    return f"{m.group(1)}.#.{m.group(3)}" if m else k


def suf_set(hdr: dict) -> set:
    return {s for k in hdr if k != "__metadata__" and (s := norm(k))}


def anchor_sufs(d: Path) -> set:
    tr = d / "transformer"
    out = set()
    for st in sorted(tr.glob("*.safetensors")):
        out |= suf_set(read_header(st))
    if not out:
        idx = tr / "diffusion_pytorch_model.safetensors.index.json"
        if idx.exists():
            wm = json.loads(idx.read_text("utf-8")).get("weight_map", {})
            out = {s for k in wm if (s := norm(k))}
    return out


def has(ss: set, marker: str) -> bool:
    return any(marker in s for s in ss)


def label(name: str):
    n = name.lower()
    if "klein" in n:
        return "flux2"
    if "krea" in n:
        return "krea2"
    if "flux.1" in n or n == "flux":
        return "flux"
    return None


def main():
    anchors = {}   # family -> list of suffix sets (по одному на репо)
    for d in sorted(MODELS.rglob("model_index.json")):
        fam = label(d.parent.name)
        if fam:
            ss = anchor_sufs(d.parent)
            if ss:
                anchors.setdefault(fam, []).append((d.parent.name, ss))
    ckpts = [(st.name, suf_set(read_header(st))) for st in sorted(CKPT.glob("*.safetensors"))]

    proposed = {}
    for fam, members in anchors.items():
        union_f = set().union(*(ss for _, ss in members))
        others = set().union(*(ss for f, mm in anchors.items() if f != fam for _, ss in mm))
        negatives = [ss for _, ss in ckpts if not has(ss, BOOTSTRAP[fam])]
        negatives += [ss for f, mm in anchors.items() if f != fam for _, ss in mm]

        cands = []
        for s in sorted(union_f - others):
            if ".#." in s:
                fam_b, rest = s.split(".#.", 1)
                cand = f"{fam_b}.#.{rest.rsplit('.', 1)[0]}."
            else:
                cand = s.rsplit(".", 1)[0] + "." if "." in s else s
            if all(has(ss, cand) for _, ss in members) and not any(has(n, cand) for n in negatives):
                cands.append((0 if ".#." not in cand else 1, cand))
        cands = [c for _, c in sorted(set(cands))]
        proposed[fam] = cands[:2] if cands else []
        print(f"\n═══ {fam} ═══ эталоны: {[n for n, _ in members]}")
        print(f"  уникальных суффиксов: {len(union_f - others)}")
        print(f"  валидные маркеры: {cands[:8]}")
        print(f"  # RULES: dict(id=\"{fam}\", all={tuple(proposed[fam])}),")

    print("\n═══ РЕГРЕССИЯ: вердикт по маркерам, имя не участвует ═══")
    for name, ss in ckpts:
        hits = [f for f, mk in proposed.items() if mk and all(has(ss, m) for m in mk)]
        print(f"  {hits or ['unknown']:}  {name}")

    (MODELS.parent / "reports" / "mined_rules.json").write_text(
        json.dumps(proposed, ensure_ascii=False, indent=2), "utf-8")


if __name__ == "__main__":
    main()
