"""quant_runtime.py — NVFP4/FP8 runtime для sm_120. Без глобальных патчей.
FP8Linear берём из fp8_runtime.py прошлого шага (granularity="tensor").
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from fp8_runtime import FP8Linear

FP8 = torch.float8_e4m3fn
FP4 = getattr(torch, "float4_e2m1fn_x2", None)
FP8_MAX, E2M1_MAX, BLOCK = 448.0, 6.0, 16
E2M1_LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
MIDPOINTS = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])

def _pack_e2m1(x: torch.Tensor) -> torch.Tensor:
    """float [..., K] -> uint8 [..., K/2]; lo-ниббл = чётный k (гипотеза, проверяем оракулом)."""
    code = torch.bucketize(x.abs().clamp(max=E2M1_MAX), MIDPOINTS.to(x.device)).to(torch.uint8)
    code |= x.signbit().to(torch.uint8) << 3
    return (code[..., 0::2] | (code[..., 1::2] << 4)).contiguous()

def quant_nvfp4(w: torch.Tensor):
    """[N,K] -> (u8 [N,K/2], block_scale e4m3 [N,K/16], global f32 scalar)."""
    wf = w.float()
    g = (wf.abs().amax() / (FP8_MAX * E2M1_MAX)).clamp(min=1e-12)
    blocks = (wf / g).reshape(w.shape[0], -1, BLOCK)
    bs = (blocks.abs().amax(-1) / E2M1_MAX).clamp(min=1e-3, max=FP8_MAX).to(FP8)
    q = _pack_e2m1((blocks / bs.float().unsqueeze(-1)).reshape(w.shape))
    return q, bs, g.reshape(())

class NVFP4Linear(nn.Module):
    def __init__(self, w_u8, block_scale, global_scale, bias=None, native=True):
        super().__init__()
        self.native = native and FP4 is not None
        self.register_buffer("weight", w_u8)
        self.register_buffer("weight_scale", block_scale)
        self.register_buffer("weight_scale_2", global_scale)
        self.register_buffer("bias", bias) if bias is not None else setattr(self, "bias", None)

    def _dequant(self, dtype):
        w = self.weight
        idx = torch.stack([w & 0x0F, w >> 4], dim=-1).reshape(w.shape[0], -1)
        out = E2M1_LUT.to(w.device)[idx.long()]
        out = out * self.weight_scale.float().repeat_interleave(BLOCK, 1) * self.weight_scale_2
        return out.to(dtype)

    def forward(self, x):
        N, K = self.weight.shape[0], self.weight.shape[1] * 2
        if not self.native or not x.is_cuda or K % (2 * BLOCK):
            return F.linear(x, self._dequant(x.dtype), self.bias)
        x2 = x.reshape(-1, K)
        ga = (x2.abs().amax().float() / (FP8_MAX * E2M1_MAX)).clamp(min=1e-12)
        xb = (x2.float() / ga).reshape(x2.shape[0], -1, BLOCK)
        sa = (xb.abs().amax(-1) / E2M1_MAX).clamp(min=1e-3, max=FP8_MAX).to(FP8)
        xq = _pack_e2m1((xb / sa.float().unsqueeze(-1)).reshape(x2.shape)).view(FP4)
        try:
            out = torch._scaled_mm(xq, self.weight.view(FP4).t(),
                                   scale_a=sa, scale_b=self.weight_scale, out_dtype=x.dtype)
            out = out[0] if isinstance(out, tuple) else out
            out = out.mul_((ga * self.weight_scale_2).to(out.dtype))
        except RuntimeError:
            return F.linear(x, self._dequant(x.dtype), self.bias)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out.reshape(*x.shape[:-1], N)

def build_linear(weight, scale=None, scale_2=None, bias=None, native_fp4=True):
    """Фабрика по рецепту. None = plain BF16, загрузчик оставит nn.Linear как есть."""
    if weight.dtype == torch.uint8 and scale is not None and scale_2 is not None:
        return NVFP4Linear(weight, scale, scale_2, bias, native=native_fp4)
    if weight.dtype == FP8:
        s = scale if scale is not None else torch.ones((), device=weight.device)
        return FP8Linear(weight, s, bias, granularity="tensor")
    return None
