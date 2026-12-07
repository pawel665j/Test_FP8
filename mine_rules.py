#!/usr/bin/env python3
"""mine_rules.py — добыча уникальных маркеров из эталонов. Только заголовки safetensors."""
from __future__ import annotations
import json, re, struct, sys
from collections import defaultdict, Counter
from pathlib import Path

from model_detector import detect_model_type

# UTF-8 stdout для Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

MODELS = Path(r"S:\test\models")
CKPT = MODELS / "checkpoints"
BLOCK_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\.(\d+)\.(.+)$")
PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.", "model.")
QUANT = ("input_scale", "weight_scale", "scale_weight", "scale_input",
         "activation_scale", "comfy_quant", "comfy_quant_scale")
BOOTSTRAP = {
    "flux2": "double_stream_modulation_",
    "krea2": ("txtfusion.", "last.modulation."),  # ОБА маркера — один семейство
    "flux": "img_mod.lin",
}


def has_any(ss, markers):
    """Проверяет наличие ХОТЯ БЫ ОДНОГО из маркеров."""
    if isinstance(markers, str):
        markers = (markers,)
    return any(has(ss, m) for m in markers)


def read_header(p: Path) -> dict:
    with p.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def discover_anchors(root: Path) -> dict:
    """Кандидаты по любому признаку diffusers-репо, а не только model_index.json."""
    cands = {}
    for p in root.rglob("model_index.json"):
        cands.setdefault(p.parent, "model_index.json")
    for p in root.rglob("config.json"):
        if p.parent.name == "transformer":
            cands.setdefault(p.parent.parent, "transformer/config.json")
    for p in root.rglob("*.index.json"):
        if p.parent.name == "transformer":
            cands.setdefault(p.parent.parent, "transformer/index.json")
    for p in root.rglob("*.safetensors"):
        if p.parent.name == "transformer":
            cands.setdefault(p.parent.parent, "transformer/*.safetensors")
    return cands


def anchor_sufs(d: Path):
    """Возвращает (суффиксы, причина/источник). Пустой набор всегда с причиной."""
    tr = d / "transformer"
    if not tr.is_dir():
        return set(), "нет transformer/"
    files = sorted(tr.glob("*.safetensors"))
    if files:
        out = set()
        for st in files:
            out |= suf_set(read_header(st))
        return out, f"{len(files)} safetensors"
    idx = sorted(tr.glob("*.index.json"))
    if idx:
        wm = json.loads(idx[0].read_text("utf-8")).get("weight_map", {})
        return {s for k in wm if (s := norm(k))}, f"index {idx[0].name}"
    bins = sorted(tr.glob("*.bin"))
    if bins:
        return set(), f"только .bin ({len(bins)}) — safetensors-заголовков нет"
    return set(), "transformer/ пуст"


def norm(k: str):
    for pre in PREFIXES:
        if k.startswith(pre):
            k = k[len(pre):]
            break
    if k.endswith(QUANT):
        return None
    return re.sub(r"\.\d+\.", ".#.", k)


def suf_set(hdr: dict) -> set:
    return {s for k in hdr if k != "__metadata__" and (s := norm(k))}


def _clean(k: str) -> str:
    for pre in PREFIXES:
        if k.startswith(pre):
            return k[len(pre):]
    return k


def geometry(hdr: dict):
    """Собирает слои и формы для каждого семейства блоков."""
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
    return dict(layers), {k: dict(v) for k, v in fam_shapes.items()}


def geom_family(hdr: dict):
    """Вердикт по формам и counts. Имена модулей не участвуют."""
    layers, fam_shapes = geometry(hdr)
    # Объединяем все формы из всех fam — qkv и mlp могут быть в разных
    all_shapes = Counter()
    for shapes in fam_shapes.values():
        all_shapes.update(shapes)

    for fam, shapes in fam_shapes.items():
        # KREA2: GQA 4:1 → wq [6144,6144] + wk/wv [1536,6144]
        if all_shapes.get((6144, 6144)) and all_shapes.get((1536, 6144)):
            return "krea2", {"fam": fam, "layers": len(layers[fam]),
                             "gqa": "48:12", "hidden": 6144}

    # FLUX2: merged qkv [12288,4096] + mlp linear1 [36864,4096]
    if all_shapes.get((12288, 4096)) and all_shapes.get((36864, 4096)):
        fam = next((f for f, s in fam_shapes.items() if s.get((12288, 4096))), "")
        return "flux2", {"fam": fam, "qkv": "merged", "hidden": 4096}

    # FLUX2 diffusers: split qkv [4096,4096] + 8 transformer_blocks
    if all_shapes.get((4096, 4096)) and len(layers.get("transformer_blocks", ())) == 8:
        return "flux2", {"fam": "transformer_blocks", "qkv": "split", "hidden": 4096}

    return "unknown", {}


def has(ss: set, marker: str) -> bool:
    return any(marker in s for s in ss)


def candidates(s: str):
    """Грануляции: точная, без последнего индекса, без последнего сегмента."""
    sep = ".#."
    if sep in s:
        fb, rest = s.split(sep, 1)
        yield fb + sep + rest.rsplit(".", 1)[0] + "."
        yield fb + sep + rest.split(".", 1)[0] + "."
        yield fb.split(".", 1)[0] + "."
    else:
        yield s
        if "." in s:
            yield s.rsplit(".", 1)[0] + "."
            yield s.split(".", 1)[0] + "."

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
    anchors = {}
    for d, why in sorted(discover_anchors(MODELS).items()):
        fam = label(d.name)
        if not fam:
            continue
        ss, src = anchor_sufs(d)
        if ss:
            anchors.setdefault(fam, []).append((d.name, ss))
            print(f"[anchor] {fam}: {d.name} ({src}, {len(ss)} суффиксов)")
        else:
            print(f"[anchor-REJECT] {d.name}: {src}")

    ckpts = [(st.name, suf_set(read_header(st))) for st in sorted(CKPT.glob("*.safetensors"))]

    # Если эталон недоступен — позитивы берём из native-чекпойнтов по bootstrap-маркеру.
    # provenance помечаем честно: это не эталон, а сами кастомы.
    for fam, boot in BOOTSTRAP.items():
        if fam not in anchors:
            pos = [(n, ss) for n, ss in ckpts if has_any(ss, boot)]
            if pos:
                anchors[fam] = pos
                print(f"[anchor-bootstrap] {fam}: {len(pos)} native-чекпойнтов (эталон недоступен)")

    proposed = {}
    for fam, members in anchors.items():
        union_f = set().union(*(ss for _, ss in members))
        others = set().union(*(ss for f, mm in anchors.items() if f != fam for _, ss in mm))
        negatives = [ss for _, ss in ckpts if not has_any(ss, BOOTSTRAP[fam])]
        negatives += [ss for f, mm in anchors.items() if f != fam for _, ss in mm]

        cands = []
        for s in sorted(union_f - others):
            for cand in candidates(s):
                if all(has(ss, cand) for _, ss in members) and not any(has(n, cand) for n in negatives):
                    cands.append((0 if ".#." not in cand else 1, cand))
        ranked = sorted(set(cands), key=lambda c: (c[0], c[1].count("."), -len(c[1])))
        proposed[fam] = [c for _, c in ranked[:2]]
        print(f"\n═══ {fam} ═══ эталоны: {[n for n, _ in members]}")
        print(f"  уникальных суффиксов: {len(union_f - others)}")
        print(f"  валидные маркеры: {cands[:8]}")
        print(f"  # RULES: dict(id=\"{fam}\", all={tuple(proposed[fam])}),")

    # Геометрия для всех чекпойнтов
    hdrs = {n: read_header(CKPT / n) for n, _ in ckpts}

    print("\n═══ РЕГРЕССИЯ: mined | geom | detector ═══")
    for name, ss in ckpts:
        hits = [f for f, mk in proposed.items() if mk and all(has(ss, m) for m in mk)]
        g, gev = geom_family(hdrs[name])
        mined_s = ','.join(hits) or 'unknown'
        print(f"  mined={mined_s:10s}  geom={g:8s}  detector={detect_model_type(CKPT / name):8s}  {name}")
        if gev:
            print(f"                           geom_details: {gev}")

    (MODELS.parent / "reports" / "mined_rules.json").write_text(
        json.dumps(proposed, ensure_ascii=False, indent=2), "utf-8")


if __name__ == "__main__":
    main()
