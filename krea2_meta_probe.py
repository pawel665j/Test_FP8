r"""
krea2_meta_probe.py v3 — семейство по ФОРМАМ тензоров ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

BLOCK_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\.(\d+)\.(.+)$")
SCALE_TAILS = ("input_scale", "weight_scale", "scale_weight", "scale_input", "activation_scale")


def read_header(path: Path) -> dict:
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def tensors(hdr: dict):
    for k, v in hdr.items():
        if k == "__metadata__" or k.endswith(SCALE_TAILS):
            continue
        yield k, tuple(v.get("shape", ()))


def shape_counter(hdr: dict) -> Counter:
    """Мультимножество форм. Скаляры (fp8-скейлы) не считаются."""
    c = Counter()
    for _k, sh in tensors(hdr):
        if math.prod(sh) <= 1:
            continue
        c[sh] += 1
    return c


def block_families(hdr: dict) -> dict:
    fams = Counter()
    for k, _ in tensors(hdr):
        m = BLOCK_RE.match(k)
        if m:
            fams[m.group(1)] += 1
    return dict(fams)


def plain_keys(hdr: dict) -> list:
    return sorted({k for k, _ in tensors(hdr) if not BLOCK_RE.match(k)})


def shape_sig(c: Counter) -> str:
    payload = "\n".join(f"{list(sh)}x{n}" for sh, n in sorted(c.items()))
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def mcover(a: Counter, b: Counter) -> float:
    return sum((a & b).values()) / max(1, sum(b.values()))


def mjac(a: Counter, b: Counter) -> float:
    return sum((a & b).values()) / max(1, sum((a | b).values()))


def find_ref_dirs(root: Path) -> list:
    found = set()
    for p in root.rglob("model_index.json"):
        found.add(p.parent)
    for p in root.rglob("config.json"):
        if p.parent.name == "transformer":
            found.add(p.parent.parent)
    return sorted(found)


def load_ref(folder: Path):
    tr = folder / "transformer"
    if not tr.is_dir():
        return None
    shapes, keys = Counter(), set()
    for st in sorted(tr.glob("*.safetensors")):
        try:
            hdr = read_header(st)
        except Exception:
            continue
        shapes += shape_counter(hdr)
        keys |= {k for k, _ in tensors(hdr)}
    if not shapes:
        return None
    cfg = {}
    for name in ("transformer/config.json", "model_index.json"):
        p = folder / name
        if p.exists():
            try:
                cfg[name] = json.loads(p.read_text("utf-8"))
            except Exception:
                pass
    return {"name": folder.name, "shapes": shapes, "keys": keys,
            "sig": shape_sig(shapes), "cfg": cfg,
            "families": block_families({"k": {"shape": ()} for k in keys}) if False else None}


def collapse_refs(refs: list) -> dict:
    groups = {}
    for r in refs:
        g = groups.setdefault(r["sig"], {"names": [], "shapes": r["shapes"], "cfg": r["cfg"]})
        g["names"].append(r["name"])
    return groups


def verdict(scores: dict, min_cover: float, min_margin: float):
    if not scores:
        return "UNKNOWN", "нет эталонов"
    ranked = sorted(scores.items(), key=lambda kv: kv[1]["cover"], reverse=True)
    n, s = ranked[0]
    if s["cover"] < min_cover:
        return "UNKNOWN", f"cover={s['cover']:.2f} < {min_cover}"
    if len(ranked) > 1 and s["cover"] - ranked[1][1]["cover"] < min_margin:
        return "AMBIGUOUS", f"{n} ≈ {ranked[1][0]}"
    return n, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--refs", nargs="*", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default="S:/test/reports/krea2_meta")
    ap.add_argument("--min-cover", type=float, default=0.90)
    ap.add_argument("--min-margin", type=float, default=0.05)
    args = ap.parse_args()

    folder, out = Path(args.folder), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ref_dirs = [Path(p) for p in args.refs] if args.refs else (
        find_ref_dirs(Path(args.root)) if args.root else find_ref_dirs(folder.parent))
    refs = [r for d in ref_dirs if (r := load_ref(d))]
    groups = collapse_refs(refs)

    print("═══ ЭТАЛОНЫ (профиль форм) ═══")
    for sig, g in groups.items():
        print(f"  {sig}: {' / '.join(g['names'])}  tensors={sum(g['shapes'].values())}")
        tc = g["cfg"].get("transformer/config.json", {})
        print(f"     class={tc.get('_class_name')} layers={tc.get('num_layers')} "
              f"single={tc.get('num_single_layers')} dim={tc.get('attention_head_dim')}x{tc.get('num_attention_heads')}")

    results, by_sig = [], defaultdict(list)
    print("\n═══ ФАЙЛЫ ═══")
    for st in sorted(folder.glob("*.safetensors")):
        rec = {"file": st.name}
        try:
            hdr = read_header(st)
        except Exception as e:
            rec.update(status="read_error", error=str(e))
            results.append(rec)
            print(f"  [!] {st.name}: {e}")
            continue

        sc = shape_counter(hdr)
        rec["shape_sig"] = shape_sig(sc)
        rec["block_families"] = block_families(hdr)
        rec["plain_keys"] = plain_keys(hdr)[:12]

        scores = {" / ".join(g["names"]): {
            "cover": round(mcover(sc, g["shapes"]), 3),
            "jaccard": round(mjac(sc, g["shapes"]), 3)} for g in groups.values()}
        v, why = verdict(scores, args.min_cover, args.min_margin)
        rec.update(status="ok", verdict=v, reason=why, scores=scores)
        results.append(rec)
        by_sig[rec["shape_sig"]].append(st.name)

        print(f"\n  ── {st.name}  sig={rec['shape_sig']}")
        print(f"     families={rec['block_families']}")
        print(f"     plain={rec['plain_keys']}")
        print(f"     verdict={v} ({why})")
        for n, s in sorted(scores.items(), key=lambda kv: -kv[1]["cover"])[:3]:
            print(f"     vs {n}: {s}")

    print("\n═══ КЛАСТЕРЫ ПО ПРОФИЛЮ ФОРМ ═══")
    for sig, files in sorted(by_sig.items()):
        print(f"  {sig}: {len(files)} файлов")
        for f in files:
            print(f"     {f}")

    (out / "summary.json").write_text(json.dumps(
        {"refs": {s: g["names"] for s, g in groups.items()}, "files": results},
        ensure_ascii=False, indent=2), "utf-8")
    print(f"\n[OK] Отчёт: {out / 'summary.json'}")


if __name__ == "__main__":
    main()