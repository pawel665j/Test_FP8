r"""make_backend_shim.py v2 — нативный backend/ точно по вызовам krea.py.
  python make_backend_shim.py   (перезапишет пакет)
"""
from pathlib import Path

FILES = {
"backend/__init__.py": "",
"backend/args.py": '''
class _DynamicArgs:
    def __init__(self):
        self.ref_latents = []
        self.krea2 = False
    def get(self, k, d=None):
        return getattr(self, k, d)
dynamic_args = _DynamicArgs()
''',
"backend/attention.py": '''
import torch
from torch.nn import functional as F

def attention_function(q, k, v, heads, mask=None, attn_precision=None,
                       skip_reshape=False, skip_output_reshape=False, **kw):
    if not skip_reshape:
        b, s, _ = q.shape
        q = q.view(b, s, heads, -1).transpose(1, 2)
        k = k.view(b, k.shape[1], heads, -1).transpose(1, 2)
        v = v.view(b, v.shape[1], heads, -1).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    if skip_output_reshape:
        return out
    b, h, s, d = out.shape
    return out.transpose(1, 2).reshape(b, s, h * d)

attention_pytorch = attention_function
''',
"backend/memory_management.py": '''
import torch

def cast_to(tensor, dtype=None, device=None):
    return None if tensor is None else tensor.to(device=device, dtype=dtype)

def soft_empty_cache():
    torch.cuda.empty_cache()
''',
"backend/misc/__init__.py": "",
"backend/misc/image_resize.py": '''
def adaptive_resize(*a, **k):
    raise NotImplementedError("shim: edit/reference path (txt2img only)")
''',
"backend/nn/__init__.py": "",
"backend/nn/flux.py": '''
import math
import torch
from torch import nn

def rope(pos, dim, theta):
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...d,d->...d", pos, omega)
    return torch.stack([torch.cos(out), -torch.sin(out),
                        torch.sin(out), torch.cos(out)], dim=-1
                       ).reshape(*pos.shape, dim // 2, 2, 2).float()

class EmbedND(nn.Module):
    def __init__(self, dim, theta, axes_dim):
        super().__init__()
        self.dim, self.theta, self.axes_dim = dim, theta, axes_dim

    def forward(self, ids):
        emb = torch.cat([rope(ids[..., i], self.axes_dim[i], self.theta)
                         for i in range(len(self.axes_dim))], dim=-3)
        return emb.unsqueeze(1)

def timestep_embedding(timesteps, dim, max_period=10000, time_factor=1000.0):
    t = time_factor * timesteps.float()
    half = dim // 2
    freqs = torch.exp(-math.log(max_period)
                      * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb
''',
"backend/nn/krea2_edit.py": '''
try:
    from krea2_edit import (DEFAULT_POSITION, current, fitted_for,
                            ref_position_ids, ref_attn_bias)
except Exception:
    DEFAULT_POSITION = "aligned"
    def current(*a, **k): raise NotImplementedError("txt2img only")
    def fitted_for(*a, **k): return None
    def ref_position_ids(*a, **k): raise NotImplementedError("txt2img only")
    def ref_attn_bias(*a, **k): return None
''',
"backend/operations.py": '''
def repeat_kv_for_gqa(k, v, heads, dim=1):
    n_kv = k.shape[dim]
    if n_kv == heads:
        return k, v
    n_rep = heads // n_kv
    def rep(x):
        shape = list(x.shape)
        e = x.unsqueeze(dim + 1)
        exp = list(e.shape)
        exp[dim + 1] = n_rep
        e = e.expand(exp)
        out = list(shape)
        out[dim] = heads
        return e.reshape(out)
    return rep(k), rep(v)
''',
"backend/quant_ops.py": '''
import torch
from torch.nn import functional as F

def _rope(x, f0, f1):
    x_ = x.float().reshape(*x.shape[:-1], -1, 1, 2)
    out = f0 * x_[..., 0] + f1 * x_[..., 1]
    return out.reshape(*x.shape).type_as(x)

class _CK:
    @staticmethod
    def rms_adaln(x, scale, shift, eps):
        return torch.addcmul(shift, 1 + scale,
                             F.rms_norm(x, (x.shape[-1],), None, eps))

    @staticmethod
    def apply_rope(q, k, freqs):
        f0, f1 = freqs[..., 0], freqs[..., 1]
        return _rope(q, f0, f1), _rope(k, f0, f1)

    @staticmethod
    def rms_rope_(q, k, freqs, qw, kw, eps):
        q = F.rms_norm(q, (q.shape[-1],), qw.to(q.dtype), eps)
        k = F.rms_norm(k, (k.shape[-1],), kw.to(k.dtype), eps)
        f0, f1 = freqs[..., 0], freqs[..., 1]
        return _rope(q, f0, f1), _rope(k, f0, f1)

ck = _CK()
''',
"backend/utils.py": '''
from torch.nn import functional as F

def pad_to_patch_size(x, patch_size, padding_mode="constant", **kw):
    ph, pw = patch_size if isinstance(patch_size, (tuple, list)) else (patch_size, patch_size)
    h, w = x.shape[-2], x.shape[-1]
    return F.pad(x, (0, (pw - w % pw) % pw, 0, (ph - h % ph) % ph), mode=padding_mode)
''',
}

for rel, content in FILES.items():
    p = Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content.lstrip("\n"), encoding="utf-8")
print(f"[OK] backend shim v2: {len(FILES)} files")
