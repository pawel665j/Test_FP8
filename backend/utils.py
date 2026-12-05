from torch.nn import functional as F

def pad_to_patch_size(x, patch_size, padding_mode="constant", **kw):
    ph, pw = patch_size if isinstance(patch_size, (tuple, list)) else (patch_size, patch_size)
    h, w = x.shape[-2], x.shape[-1]
    return F.pad(x, (0, (pw - w % pw) % pw, 0, (ph - h % ph) % ph), mode=padding_mode)
