#!/usr/bin/env python3
"""flux2_meta_probe.py — прогон FLUX2 по метаданным и блокам, БЕЗ детекта по имени.
Читает только заголовок safetensors (байты, не веса) + transformer/config.json
из соседних папок-репо. Отчёты: JSON на каждый файл + сводка + diff сигнатур.

Запуск:
  .venv\\Scripts\\python.exe flux2_meta_probe.py S:\\test\\models\\checkpoints
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

BLOCK_RE = re.compile(
    r"^(double_blocks|single_blocks|transformer_blocks|single_transformer_blocks)\.(\d+)\.(.*)$"
)
SCALE_SUFFIXES = ("input_scale", "weight_scale", "scale_weight", "scale_input", "activation_scale")
ELEM_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1,
              "I8": 1, "U8": 1, "I32": 4, "I64": 8, "BOOL": 1}
HINTS = ("base", "distill", "klein", "dev", "schnell", "guidance", "turbo", "raw", "krea")


def read_header(path: Path) -> dict:
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def inventory(hdr: dict) -> dict:
    meta = hdr.get("__metadata__", {}) or {}
    tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
    blocks = defaultdict(set)
    suffix_shapes = {}
    suffix_dtypes = defaultdict(Counter)
    plain, dtypes, gb, scales = [], Counter(), Counter(), Counter()

    for k, v in tensors.items():
        dt = v.get("dtype", "?")
        shape = tuple(v.get("shape", []))
        dtypes[dt] += 1
        numel = 1
        for d in shape:
            numel *= d
        gb[dt] += numel * ELEM_BYTES.get(dt, 2) / 1024**3
        if any(k.endswith(s) for s in SCALE_SUFFIXES):
            scales[k.rsplit(".", 1)[-1]] += 1
            continue
        m = BLOCK_RE.match(k)
        if m:
            fam, idx, rest = m.groups()
            blocks[fam].add(int(idx))
            suf = f"{fam}.#.{rest}"
        else:
            plain.append(k)
            suf = k
        suffix_shapes[suf] = list(shape)
        suffix_dtypes[suf][dt] += 1

    # Сигнатура архитектуры: суффиксы+формы, БЕЗ dtype (fp8 и bf16 одной модели = одна группа)
    sig_src = json.dumps(sorted(suffix_shapes.items()), separators=(",", ":"))
    return {
        "metadata": meta,
        "num_tensors": len(tensors),
        "blocks": {f: {"count": len(ix), "max_index": max(ix)} for f, ix in blocks.items()},
        "plain_keys": sorted(plain),
        "suffix_shapes": suffix_shapes,
        "suffix_dtypes": {s: dict(c) for s, c in suffix_dtypes.items()},
        "dtypes": dict(dtypes),
        "gb_by_dtype": {k: round(v, 3) for k, v in gb.items()},
        "scale_keys": dict(scales),
        "arch_sig": hashlib.sha256(sig_src.encode()).hexdigest()[:12],
    }


def meta_hints(meta: dict) -> dict:
    out = {}
    for k, v in meta.items():
        s = str(v).lower()
        hits = [h for h in HINTS if h in s]
        if hits:
            out[k] = {"hints": hits, "value": str(v)[:300]}
    return out


def diff_inv(a: dict, b: dict) -> dict:
    sa, sb = set(a["suffix_shapes"]), set(b["suffix_shapes"])
    shape_diff = {s: [a["suffix_shapes"][s], b["suffix_shapes"][s]]
                  for s in sa & sb if a["suffix_shapes"][s] != b["suffix_shapes"][s]}
    ma, mb = a["metadata"], b["metadata"]
    meta_diff = {k: [str(ma.get(k))[:200], str(mb.get(k))[:200]]
                 for k in set(ma) | set(mb) if ma.get(k) != mb.get(k)}
    return {"only_a": sorted(sa - sb), "only_b": sorted(sb - sa),
            "shape_diff": shape_diff, "meta_diff": meta_diff}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="S:/test/reports/flux2_meta")
    args = ap.parse_args()
    folder, out = Path(args.folder), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    invs = {}
    for st in sorted(folder.glob("*.safetensors")):
        try:
            inv = inventory(read_header(st))
        except Exception as e:
            print(f"[!] {st.name}: {e}")
            continue
        # Фильтр ПО БЛОКАМ, не по имени: есть double/single blocks → в отчёт
        if not any(f in inv["blocks"] for f in ("double_blocks", "single_blocks")):
            continue
        inv["file"] = st.name
        inv["meta_hints"] = meta_hints(inv["metadata"])
        invs[st.name] = inv
        (out / (st.stem + ".meta.json")).write_text(
            json.dumps(inv, ensure_ascii=False, indent=2), "utf-8")
        print(f"\n── {st.name}")
        print(f"   tensors={inv['num_tensors']}  blocks={inv['blocks']}  sig={inv['arch_sig']}")
        print(f"   dtypes={inv['dtypes']}  scales={inv['scale_keys']}")
        print(f"   metadata keys: {list(inv['metadata']) or 'ПУСТО'}")
        if inv["meta_hints"]:
            print(f"   hints: {json.dumps(inv['meta_hints'], ensure_ascii=False)}")
        print(f"   plain keys ({len(inv['plain_keys'])}): {inv['plain_keys']}")

    # Группы по архитектурной сигнатуре
    groups = defaultdict(list)
    for name, inv in invs.items():
        groups[inv["arch_sig"]].append(name)
    print("\n═══ ГРУППЫ ПО АРХИТЕКТУРЕ ═══")
    for sig, names in groups.items():
        print(f"  {sig}: {names}")

    # Попарный diff — только непустые различия
    print("\n═══ DIFF (непустые) ═══")
    names = list(invs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = diff_inv(invs[names[i]], invs[names[j]])
            if any(d.values()):
                print(f"\n  {names[i]}  vs  {names[j]}")
                for key, val in d.items():
                    if val:
                        print(f"    {key}: {json.dumps(val, ensure_ascii=False)[:1200]}")

    # Конфиги локальных репо-папок (соседние папки с transformer/config.json)
    print("\n═══ TRANSFORMER CONFIGS (локальные папки) ═══")
    cfgs = {}
    for cfg_path in sorted(folder.parent.glob("*/transformer/config.json")):
        try:
            cfgs[cfg_path.parent.parent.name] = json.loads(cfg_path.read_text("utf-8"))
        except Exception as e:
            print(f"[!] {cfg_path}: {e}")
    for name, cfg in cfgs.items():
        print(f"\n  {name}: {json.dumps(cfg, ensure_ascii=False)}")
    cn = list(cfgs)
    for i in range(len(cn)):
        for j in range(i + 1, len(cn)):
            a, b = cfgs[cn[i]], cfgs[cn[j]]
            diff = {k: [a.get(k), b.get(k)] for k in set(a) | set(b) if a.get(k) != b.get(k)}
            if diff:
                print(f"\n  CONFIG DIFF {cn[i]} vs {cn[j]}: {json.dumps(diff, ensure_ascii=False)}")

    print(f"\n[OK] Отчёты: {out}")


if __name__ == "__main__":
    main()
