"""Оракул rowwise-_install: plain-эталон vs scaled_mm. Запуск: python test_rowwise_install.py"""
import torch, torch.nn.functional as F
from krea2_fp8_native import _install, w8a8_report

dev = "cuda:0"
torch.manual_seed(0)

def make(N=512, K=256, kind="row"):
    m = torch.nn.Linear(K, N, bias=True).to(dev)
    w = m.weight.data.float()
    if kind == "row":
        s = (w.abs().amax(dim=1, keepdim=True) / 448).clamp_min(1e-12)
        q = (w / s).clamp(-448, 448).to(torch.float8_e4m3fn)
        scale = s                                  # [N,1]
    elif kind == "tensor":
        s = (w.abs().amax() / 448).clamp_min(1e-12).reshape(())
        q = (w / s).clamp(-448, 448).to(torch.float8_e4m3fn)
        scale = s
    elif kind == "naked":
        q, scale = w.clamp(-448, 448).to(torch.float8_e4m3fn), None
    else:                                          # exotic: полный [N,K]
        q = w.clamp(-448, 448).to(torch.float8_e4m3fn)
        scale = torch.ones(N, K, device=dev)
    m.weight = torch.nn.Parameter(q, requires_grad=False)
    m.bias.data = m.bias.data.bfloat16()
    ref_w = q.to(torch.bfloat16) * (scale.to(torch.bfloat16) if scale is not None else 1)
    _install(m, scale, w8a8=True)
    return m, ref_w

x = torch.randn(37, 256, device=dev, dtype=torch.bfloat16)   # M=37 — не кратен 16, и ок
net = torch.nn.Module()
for kind in ("row", "tensor", "naked", "exotic"):
    m, ref_w = make(kind=kind)
    setattr(net, kind, m)
    ref = F.linear(x, ref_w, m.bias)
    out = m(x)
    err = (out - ref).abs().max().item() / ref.abs().max().item()
    print(f"{kind:7} mode={m._k2_mode:7} rel_err={err:.4f}")
    assert m._k2_mode == ("plain" if kind == "exotic" else kind)
    if kind != "exotic":
        assert err < 0.05, f"{kind}: err слишком велик"   # динамика активаций даёт ~1-3%
print(w8a8_report(net))
print("ORACLE OK")
