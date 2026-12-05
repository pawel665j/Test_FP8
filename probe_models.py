#!/usr/bin/env python3
"""probe_models.py — инвентаризация safetensors + тест возможностей GPU.
  python probe_models.py S:\test\models --out probe_report.json
  python probe_models.py --gpu cuda:0
"""
from __future__ import annotations
import argparse, json, struct
from collections import Counter
from pathlib import Path

SCALE_HINTS = ("scale_weight", "weight_scale", "scaled_fp8", "input_scale", "scale")

def read_header(path: Path) -> dict:
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    return hdr

def probe_file(path: Path) -> dict:
    hdr = read_header(path)
    dtypes, gb, prefixes = Counter(), Counter(), Counter()
    scales, big = [], []
    for key, t in hdr.items():
        nbytes = t["data_offsets"][1] - t["data_offsets"][0]
        dtypes[t["dtype"]] += 1
        gb[t["dtype"]] += nbytes
        prefixes[key.split(".")[0]] += 1
        if any(h in key for h in SCALE_HINTS):
            scales.append(key)
        n = 1
        for s in t["shape"]:
            n *= s
        if n >= 1 << 20:
            big.append((n, key, t["dtype"], t["shape"]))
    big.sort(reverse=True)
    return {
        "name": path.name,
        "path": str(path.parent.name),
        "disk_gb": round(path.stat().st_size / 1024**3, 2),
        "tensors": len(hdr),
        "dtypes": dict(dtypes),
        "gb_by_dtype": {k: round(v / 1024**3, 2) for k, v in gb.items()},
        "prefixes": dict(prefixes.most_common(8)),
        "scale_keys_sample": scales[:10],
        "scale_keys_total": len(scales),
        "largest": [{"key": k, "dtype": d, "shape": s} for _, k, d, s in big[:5]],
    }

def probe_gpu(device: str) -> dict:
    import torch
    cap = torch.cuda.get_device_capability(device)
    M, K, N = 128, 2048, 2048
    a = (torch.randn(M, K, device=device) / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(N, K, device=device) / 8).to(torch.float8_e4m3fn)
    one = torch.ones((), device=device)
    tests = {}
    def run(tag, **kw):
        try:
            torch._scaled_mm(a, b.t(), out_dtype=torch.bfloat16, **kw)
            tests[tag] = "OK"
        except Exception as e:
            tests[tag] = f"{type(e).__name__}: {str(e)[:120]}"
    run("tensorwise", scale_a=one, scale_b=one)
    run("rowwise", scale_a=torch.ones(M, 1, device=device),
                   scale_b=torch.ones(1, N, device=device))
    run("tensorwise_bias", scale_a=one, scale_b=one,
        bias=torch.zeros(N, device=device, dtype=torch.bfloat16))
    return {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
            "cap": f"sm_{cap[0]}{cap[1]}", "scaled_mm": tests}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="*", type=Path, default=[])
    ap.add_argument("--gpu")
    ap.add_argument("--out", type=Path, default=Path("probe_report.json"))
    args = ap.parse_args()
    report = {}
    if args.gpu:
        report["gpu"] = probe_gpu(args.gpu)
        print(json.dumps(report["gpu"], indent=2))
    if args.roots:
        all_files = []
        for root in args.roots:
            all_files.extend(root.rglob("*.safetensors"))
        # deduplicate by resolve()
        seen = set()
        unique = []
        for f in sorted(all_files, key=lambda p: p.resolve()):
            r = f.resolve()
            if r not in seen:
                seen.add(r)
                unique.append(f)
        report["files"] = []
        for p in unique:
            try:
                report["files"].append(probe_file(p))
            except Exception as e:
                print(f"SKIP {p.name} ({p.parent.name}/): {type(e).__name__}: {str(e)[:80]}")
        for r in report["files"]:
            print(f"{r['name']:<52} {r['disk_gb']:>6.2f}GB  {r['dtypes']}")
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {args.out}")

if __name__ == "__main__":
    main()
