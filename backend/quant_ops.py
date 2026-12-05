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
