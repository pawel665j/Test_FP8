"""validate_quant.py — оракул + дамп архитектуры/масштабов.
  python validate_quant.py --test
  python validate_quant.py --file "S:\...\krea2_turbo_fp8_scaled.safetensors"
"""
import argparse, json, re, struct
from collections import Counter
from pathlib import Path
import torch
from fp8_runtime import FP8Linear, quantize_weight
from quant_runtime import NVFP4Linear, quant_nvfp4

def rel_err(a, b):
    return ((a - b).norm() / b.norm().clamp(min=1e-9)).item()

def test(device="cuda:0"):
    torch.manual_seed(0)
    x = torch.randn(64, 1024, device=device, dtype=torch.bfloat16)
    W = torch.randn(512, 1024, device=device, dtype=torch.bfloat16) * 0.02
    ref = (x @ W.t()).float()
    q, s = quantize_weight(W, "tensor")
    m8 = FP8Linear(q, s, granularity="tensor").to(device)
    print(f"fp8  vs bf16:            {rel_err(m8(x).float(), ref):.4f}   (ожидаем ~0.01-0.03)")
    u8, bs, g = quant_nvfp4(W)
    m4 = NVFP4Linear(u8, bs, g).to(device)
    deq_ref = (x @ m4._dequant(torch.bfloat16).t()).float()
    print(f"nvfp4 native vs dequant: {rel_err(m4(x).float(), deq_ref):.4f}   (ожидаем ~0.000x; больше = раскладка не та)")
    print(f"nvfp4 vs bf16:           {rel_err(deq_ref, ref):.4f}   (ожидаем ~0.05-0.10, это цена 4 бит)")

def dump(path: Path):
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n)); hdr.pop("__metadata__", None)
        base = 8 + n
        pat, shapes, bf16, blocks = Counter(), {}, [], set()
        for k, t in hdr.items():
            p = re.sub(r"\.\d+\.", ".N.", k)
            pat[p] += 1
            shapes.setdefault(p, (t["dtype"], t["shape"]))
            if t["dtype"] == "BF16":
                bf16.append((k, t["shape"]))
            m = re.search(r"blocks\.(\d+)\.", k)
            if m:
                blocks.add(int(m.group(1)))
        print(f"== {path.name} | blocks: {max(blocks) + 1 if blocks else '?'}")
        for p, c in pat.most_common():
            print(f"{c:>4}x {p:<48} {shapes[p]}")
        print("BF16 keys:", bf16)
        shown = 0
        for k, t in hdr.items():
            if k.endswith("weight_scale") and t["shape"] == [] and shown < 3:
                f.seek(base + t["data_offsets"][0])
                print(f"scale value: {k} = {struct.unpack('<f', f.read(4))[0]:.6g}")
                shown += 1

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--file", type=Path)
    a = ap.parse_args()
    if a.test:
        test()
    if a.file:
        dump(a.file)
