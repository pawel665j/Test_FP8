import torch

def cast_to(tensor, dtype=None, device=None):
    return None if tensor is None else tensor.to(device=device, dtype=dtype)

def soft_empty_cache():
    torch.cuda.empty_cache()
