"""fp8_runtime.py — scaled FP8 квантование + FP8Linear. Никаких глобальных патчей."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max  # 448.0
SENSITIVE = ("norm", "bias", "embed", "time", "modulation", "adaln",
             "guidance", "pos_embed", "rope", "scale")

def quantize_weight(w: torch.Tensor, granularity: str = "row"):
    """[N,K] -> (fp8 [N,K], scale [1,N] для row | scalar для tensor)."""
    wf = w.float()
    if granularity == "row":
        amax = wf.abs().amax(dim=1, keepdim=True)          # [N,1] — на каждый выходной канал
        scale = (amax / FP8_MAX).clamp(min=1e-12)
        q = (wf / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)
        return q.contiguous(), scale.t().contiguous()      # [1,N] fp32
    scale = (wf.abs().amax() / FP8_MAX).clamp(min=1e-12)
    q = (wf / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return q.contiguous(), scale.reshape(())

class FP8Linear(nn.Module):
    def __init__(self, q, scale, bias=None, granularity="row"):
        super().__init__()
        self.granularity = granularity
        self.register_buffer("weight", q)            # [N,K] row-major -> .t() = col-major
        self.register_buffer("weight_scale", scale)
        self.register_buffer("bias", bias) if bias is not None else setattr(self, "bias", None)

    def _dequant(self, dtype):
        s = self.weight_scale.t() if self.granularity == "row" else self.weight_scale
        return self.weight.to(dtype) * s.to(dtype)

    def forward(self, x):
        N, K = self.weight.shape
        if (not x.is_cuda) or K % 16 or N % 16:
            return F.linear(x, self._dequant(x.dtype), self.bias)
        x2 = x.reshape(-1, K)
        if self.granularity == "row":
            amax = x2.abs().amax(dim=1, keepdim=True).float()   # [M,1]
        else:
            amax = x2.abs().amax().float().reshape(())
        sa = (amax / FP8_MAX).clamp(min=1e-12)
        x8 = (x2 * (1.0 / sa).to(x2.dtype)).clamp(-FP8_MAX, FP8_MAX).to(FP8)
        try:
            out = torch._scaled_mm(
                x8, self.weight.t(), scale_a=sa, scale_b=self.weight_scale,
                bias=None if self.bias is None else self.bias.to(x.dtype),
                out_dtype=x.dtype)
            out = out[0] if isinstance(out, tuple) else out
        except RuntimeError:
            return F.linear(x, self._dequant(x.dtype), self.bias)
        return out.reshape(*x.shape[:-1], N)

def convert_linears(model: nn.Module, *, granularity="row", min_numel=1 << 20) -> dict:
    stats = {"converted": 0, "kept_bf16": 0, "already_fp8": 0}
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if not isinstance(child, nn.Linear) or child.weight.device.type == "meta":
                continue
            full = f"{name}.{cname}" if name else cname
            w = child.weight
            if w.dtype == FP8:
                stats["already_fp8"] += 1
                continue
            if (w.ndim != 2 or w.numel() < min_numel
                    or any(h in full.lower() for h in SENSITIVE)):
                stats["kept_bf16"] += 1
                continue
            q, s = quantize_weight(w.data, granularity)
            bias = None if child.bias is None else child.bias.data.clone()
            setattr(mod, cname, FP8Linear(q, s, bias, granularity).to(w.device))
            stats["converted"] += 1
    return stats