"""test_rowwise_install.py — оракул v2: ловит ТИХИЙ откат в plain."""
import sys, inspect, torch, torch.nn.functional as F
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from krea2_fp8_native import _install, w8a8_report

# provenance — раз и навсегда закрывает класс недоумений
print("module:", inspect.getmodule(_install).__file__)
print("fold в коде:", "fold" in inspect.getsource(_install))

dev, FAST = "cuda:0", {"tensor", "naked", "row"}
EXPECT = {"row": "row", "tensor": "tensor", "naked": "naked", "exotic": "plain"}
torch.manual_seed(0)

def make(N=512, K=256, kind="row"):
    m = torch.nn.Linear(K, N, bias=True).to(dev)
    w = m.weight.data.float()
    if kind == "row":
        s = (w.abs().amax(dim=1, keepdim=True) / 448).clamp_min(1e-12)
        q, scale = (w / s).clamp(-448, 448).to(torch.float8_e4m3fn), s
    elif kind == "tensor":
        s = (w.abs().amax() / 448).clamp_min(1e-12).reshape(())
        q, scale = (w / s).clamp(-448, 448).to(torch.float8_e4m3fn), s
    elif kind == "naked":
        q, scale = w.clamp(-448, 448).to(torch.float8_e4m3fn), None
    else:
        q, scale = w.clamp(-448, 448).to(torch.float8_e4m3fn), torch.ones(N, K, device=dev)
    m.weight = torch.nn.Parameter(q, requires_grad=False)
    m.bias.data = m.bias.data.bfloat16()
    ref_w = q.float() * (scale.float() if scale is not None else 1.0)   # FP32-эталон!
    _install(m, scale, w8a8=True)
    return m, ref_w

x = torch.randn(37, 256, device=dev, dtype=torch.bfloat16)   # M=37, не кратен 16 — и ок
net, bad = torch.nn.Module(), []
for kind in ("row", "tensor", "naked", "exotic"):
    m, ref_w = make(kind=kind)
    setattr(net, kind, m)
    ref = F.linear(x.float(), ref_w, m.bias.float())
    out = m(x)
    err = (out.float() - ref).abs().max().item() / ref.abs().max().item()
    mode, alive = m._k2_mode, bool(m._k2_w8a8)
    fell = getattr(m, "_k2_w8a8_err", None)
    print(f"{kind:7} mode={mode:7} alive={alive} rel_err={err:.4f}" + (f"  ERR={fell}" if fell else ""))
    if mode != EXPECT[kind]:
        bad.append(f"{kind}: mode={mode}, ждали {EXPECT[kind]}")
    if mode in FAST and not alive:
        bad.append(f"{kind}: ТИХИЙ ОТКАТ в plain — {fell}")
    if err > 0.06:
        bad.append(f"{kind}: rel_err={err:.4f} слишком велик")
print(w8a8_report(net))
print("ORACLE OK" if not bad else "ORACLE FAIL:\n  " + "\n  ".join(bad))
sys.exit(1 if bad else 0)
