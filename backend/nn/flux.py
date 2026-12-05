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
