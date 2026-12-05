r"""test_dit_smoke.py v2 — context выводится из модели, поэтапный лог.
  python test_dit_smoke.py --file "S:\...\krea2_turbo_fp8_scaled.safetensors"
"""
import argparse
import inspect
import time

import torch
from safetensors.torch import load_file

from krea import SingleStreamDiT
from quant_loader import inject


def log(m):
    print(m, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--txt-len", type=int, default=256)
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()

    log("[1/5] build_model meta...")
    torch.set_default_dtype(torch.bfloat16)
    t0 = time.time()
    with torch.device("meta"):
        model = SingleStreamDiT()
    log(f"      {time.time() - t0:.1f}s")

    log("[2/5] load_file...")
    t0 = time.time()
    sd = load_file(a.file)
    log(f"      {len(sd)} tensors, {time.time() - t0:.1f}s")

    log("[3/5] inject fp8...")
    stats, missing, unexpected, leftover = inject(model, sd, a.device)
    del sd
    log(f"      {stats}")
    log(f"      missing={len(missing)} unexpected={len(unexpected)} leftover={len(leftover)}")

    log("[4/5] eval...")
    model.eval()
    log(f"      VRAM {torch.cuda.memory_allocated(a.device) / 1024**3:.2f} GB")

    proj = model.txtfusion.projector
    in_f = proj.weight.shape[1]
    log(f"[5/5] projector in_features={in_f} (12*2560={12 * 2560})")
    log("== txtfusion.forward ==")
    try:
        log("\n".join(inspect.getsource(type(model.txtfusion).forward).splitlines()[:40]))
    except Exception as e:
        log(f"source n/a: {e}")

    h = w = a.size // 8
    x = torch.randn(1, 16, 1, h, w, device=a.device, dtype=torch.bfloat16)
    t = torch.tensor([0.5], device=a.device)
    mask = torch.ones(1, a.txt_len, device=a.device, dtype=torch.long)

    if in_f == 12:
        # txtfusion.forward: b,l,n,d = x.shape → x.reshape(b*l,n,d)
        # layerwise_blocks: self-attention over n=12 dim
        # projector [1,12]: collapse n → 1
        # refiner_blocks: process fused features
        cands = {
            "[B,L,12,2560]": torch.randn(1, a.txt_len, 12, 2560, device=a.device, dtype=torch.bfloat16),
        }
    elif in_f == 2560:
        cands = {
            "[B,S,2560]": torch.randn(1, a.txt_len, 2560, device=a.device, dtype=torch.bfloat16),
        }
    else:
        cands = {
            f"[B,S,{in_f}]": torch.randn(1, a.txt_len, in_f, device=a.device, dtype=torch.bfloat16),
        }

    ok = None
    for name, ctx in cands.items():
        try:
            with torch.no_grad():
                out = model(x, t, ctx, attention_mask=mask)
            log(f"[OK] context {name} -> {tuple(out.shape)}")
            ok = ctx
            break
        except Exception as e:
            log(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:200]}")
    if ok is None:
        log("формат не подошёл — пришли txtfusion.forward выше")
        return

    torch.cuda.synchronize(a.device)
    torch.cuda.reset_peak_memory_stats(a.device)
    with torch.no_grad():
        for i in range(a.steps):
            t0 = time.time()
            out = model(x, t, ok, attention_mask=mask)
            torch.cuda.synchronize(a.device)
            log(f"step {i}: {(time.time() - t0) * 1000:.0f} ms | "
                f"finite={torch.isfinite(out).all().item()} | norm={out.float().norm().item():.3e}")
    log(f"VRAM peak: {torch.cuda.max_memory_allocated(a.device) / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()