### MM-DiT / MMDiT-X, the diffusion model of Stable Diffusion 3 and 3.5

## source https://github.com/Stability-AI/sd3.5 (mmditx.py, other_impls.py)
## Remi: restored from Forge's backend/nn/mmditx.py (removed upstream in 01411f7a0 with SD3 support),
## adapted to the current loader: Forge operations (nn.* are patched while the model is built), the
## selected attention backend, the detected config (x_block_self_attn_layers from the weights instead
## of a pos_embed_max_size test), patch padding, and ``patches_replace["dit"][("double_block", i)]`` so
## Skip Layer Guidance and other block patches reach the joint blocks.

import math
from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange

from backend import operations
from backend.attention import attention_function
from backend.utils import pad_to_patch_size


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int) -> torch.Tensor:
    """(B, L, H * D) in, (B, L, H * D) out, through the selected attention backend."""
    return attention_function(q, k, v, heads)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class PatchEmbed(nn.Module):
    """2D image to patch embedding (NCHW -> NLC)."""

    def __init__(self, patch_size: int, in_chans: int, embed_dim: int):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size).to(dtype))


class VectorEmbedder(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


def split_qkv(qkv: torch.Tensor, head_dim: int):
    qkv = qkv.reshape(qkv.shape[0], qkv.shape[1], 3, -1, head_dim).movedim(2, 0)
    return qkv[0], qkv[1], qkv[2]


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True, pre_only: bool = False, qk_norm: Optional[str] = None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        if not pre_only:
            self.proj = nn.Linear(dim, dim, bias=True)
        self.pre_only = pre_only

        if qk_norm == "rms":
            self.ln_q = nn.RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=True)
            self.ln_k = nn.RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=True)
        elif qk_norm == "ln":
            self.ln_q = nn.LayerNorm(self.head_dim, eps=1e-6, elementwise_affine=True)
            self.ln_k = nn.LayerNorm(self.head_dim, eps=1e-6, elementwise_affine=True)
        elif qk_norm is None:
            self.ln_q = nn.Identity()
            self.ln_k = nn.Identity()
        else:
            raise ValueError(qk_norm)

    def pre_attention(self, x: torch.Tensor):
        q, k, v = split_qkv(self.qkv(x), self.head_dim)
        q = self.ln_q(q).reshape(q.shape[0], q.shape[1], -1)
        k = self.ln_k(k).reshape(k.shape[0], k.shape[1], -1)
        return q, k, v.reshape(v.shape[0], v.shape[1], -1)

    def post_attention(self, x: torch.Tensor) -> torch.Tensor:
        assert not self.pre_only
        return self.proj(x)


class DismantledBlock(nn.Module):
    """A DiT block with gated adaptive layer norm (adaLN) conditioning; ``x_block_self_attn``
    adds MMDiT-X's second, image-only self-attention (SD 3.5 Medium's first 13 blocks)."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0, qkv_bias: bool = True, pre_only: bool = False, qk_norm: Optional[str] = None, x_block_self_attn: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = SelfAttention(hidden_size, num_heads, qkv_bias=qkv_bias, pre_only=pre_only, qk_norm=qk_norm)
        self.x_block_self_attn = x_block_self_attn
        if x_block_self_attn:
            assert not pre_only
            self.attn2 = SelfAttention(hidden_size, num_heads, qkv_bias=qkv_bias, pre_only=False, qk_norm=qk_norm)
        if not pre_only:
            self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
            self.mlp = Mlp(hidden_size, int(hidden_size * mlp_ratio))
        n_mods = 9 if x_block_self_attn else (2 if pre_only else 6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, n_mods * hidden_size, bias=True))
        self.pre_only = pre_only

    def pre_attention(self, x: torch.Tensor, c: torch.Tensor):
        if not self.pre_only:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
            qkv = self.attn.pre_attention(modulate(self.norm1(x), shift_msa, scale_msa))
            return qkv, (x, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        shift_msa, scale_msa = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.attn.pre_attention(modulate(self.norm1(x), shift_msa, scale_msa)), None

    def post_attention(self, attn, x, gate_msa, shift_mlp, scale_mlp, gate_mlp):
        assert not self.pre_only
        x = x + gate_msa.unsqueeze(1) * self.attn.post_attention(attn)
        return x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))

    def pre_attention_x(self, x: torch.Tensor, c: torch.Tensor):
        assert self.x_block_self_attn
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, shift_msa2, scale_msa2, gate_msa2 = self.adaLN_modulation(c).chunk(9, dim=1)
        x_norm = self.norm1(x)
        qkv = self.attn.pre_attention(modulate(x_norm, shift_msa, scale_msa))
        qkv2 = self.attn2.pre_attention(modulate(x_norm, shift_msa2, scale_msa2))
        return qkv, qkv2, (x, gate_msa, shift_mlp, scale_mlp, gate_mlp, gate_msa2)

    def post_attention_x(self, attn, attn2, x, gate_msa, shift_mlp, scale_mlp, gate_mlp, gate_msa2):
        assert not self.pre_only
        x = x + gate_msa.unsqueeze(1) * self.attn.post_attention(attn)
        x = x + gate_msa2.unsqueeze(1) * self.attn2.post_attention(attn2)
        return x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))


def block_mixing(context, x, context_block: DismantledBlock, x_block: DismantledBlock, c):
    context_qkv, context_intermediates = context_block.pre_attention(context, c)

    if x_block.x_block_self_attn:
        x_qkv, x_qkv2, x_intermediates = x_block.pre_attention_x(x, c)
    else:
        x_qkv, x_intermediates = x_block.pre_attention(x, c)

    q, k, v = tuple(torch.cat((context_qkv[i], x_qkv[i]), dim=1) for i in range(3))
    attn = attention(q, k, v, x_block.attn.num_heads)
    context_attn, x_attn = attn[:, : context_qkv[0].shape[1]], attn[:, context_qkv[0].shape[1] :]

    context = None if context_block.pre_only else context_block.post_attention(context_attn, *context_intermediates)

    if x_block.x_block_self_attn:
        attn2 = attention(*x_qkv2, x_block.attn2.num_heads)
        x = x_block.post_attention_x(x_attn, attn2, *x_intermediates)
    else:
        x = x_block.post_attention(x_attn, *x_intermediates)

    return context, x


class JointBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float, qkv_bias: bool, pre_only: bool, qk_norm: Optional[str], x_block_self_attn: bool):
        super().__init__()
        self.context_block = DismantledBlock(hidden_size, num_heads, mlp_ratio, qkv_bias, pre_only=pre_only, qk_norm=qk_norm)
        self.x_block = DismantledBlock(hidden_size, num_heads, mlp_ratio, qkv_bias, pre_only=False, qk_norm=qk_norm, x_block_self_attn=x_block_self_attn)

    def forward(self, context, x, c):
        return block_mixing(context, x, context_block=self.context_block, x_block=self.x_block, c=c)


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class MMDiTX(nn.Module):
    """The SD3 / SD 3.5 diffusion transformer. ``depth`` sets the width (64 per head, ``depth`` heads)."""

    def __init__(
        self,
        patch_size: int = 2,
        in_channels: int = 16,
        out_channels: int = 16,
        depth: int = 24,
        mlp_ratio: float = 4.0,
        adm_in_channels: int = 2048,
        context_in_dim: int = 4096,
        num_patches: Optional[int] = None,
        pos_embed_max_size: Optional[int] = None,
        qk_norm: Optional[str] = None,
        x_block_self_attn_layers: tuple[int, ...] = (),
        qkv_bias: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.patch_size = int(patch_size)
        self.depth = int(depth)
        self.x_block_self_attn_layers = tuple(int(i) for i in x_block_self_attn_layers)

        hidden_size = 64 * self.depth
        self.hidden_size = hidden_size
        self.num_heads = self.depth

        self.x_embedder = PatchEmbed(self.patch_size, self.in_channels, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = VectorEmbedder(int(adm_in_channels), hidden_size)
        self.context_embedder = nn.Linear(int(context_in_dim), hidden_size, bias=True)

        if num_patches is None and pos_embed_max_size is not None:
            num_patches = int(pos_embed_max_size) ** 2
        self.pos_embed_max_size = int(pos_embed_max_size) if pos_embed_max_size is not None else int(round(math.sqrt(num_patches)))
        # a buffer (not ops-managed): stored like the weights around it, never in FP8
        dtype = operations.current_dtype
        if dtype is None:
            dtype = torch.get_default_dtype()
        elif dtype not in (torch.float16, torch.bfloat16, torch.float32):
            dtype = torch.float16
        self.register_buffer("pos_embed", torch.empty(1, int(num_patches), hidden_size, dtype=dtype, device=operations.current_device))

        self.joint_blocks = nn.ModuleList([JointBlock(hidden_size, self.num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, pre_only=i == self.depth - 1, qk_norm=qk_norm, x_block_self_attn=i in self.x_block_self_attn_layers) for i in range(self.depth)])
        self.final_layer = FinalLayer(hidden_size, self.patch_size, self.out_channels)

    def cropped_pos_embed(self, h: int, w: int, device, dtype) -> torch.Tensor:
        """The centre ``h`` x ``w`` (in patches) of the learned ``pos_embed_max_size`` grid."""
        size = self.pos_embed_max_size
        if h > size or w > size:
            raise ValueError(f"SD3: {h * self.patch_size * 8}x{w * self.patch_size * 8} exceeds the model's {size * self.patch_size * 8}px positional grid")
        top, left = (size - h) // 2, (size - w) // 2
        grid = rearrange(self.pos_embed, "1 (h w) c -> 1 h w c", h=size, w=size)
        return rearrange(grid[:, top : top + h, left : left + w, :], "1 h w c -> 1 (h w) c").to(device=device, dtype=dtype)

    def unpatchify(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        c, p = self.out_channels, self.patch_size
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h * p, w * p)

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor, y: Optional[torch.Tensor] = None, control=None, transformer_options: dict = {}, **kwargs) -> torch.Tensor:
        h_orig, w_orig = x.shape[-2:]
        x = pad_to_patch_size(x, (self.patch_size, self.patch_size))
        h, w = x.shape[-2] // self.patch_size, x.shape[-1] // self.patch_size

        x = self.x_embedder(x) + self.cropped_pos_embed(h, w, x.device, x.dtype)
        c = self.t_embedder(timestep, dtype=x.dtype)
        if y is not None:
            c = c + self.y_embedder(y.to(x.dtype))
        context = self.context_embedder(context)

        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        transformer_options["total_blocks"] = len(self.joint_blocks)
        transformer_options["block_type"] = "double"
        for i, block in enumerate(self.joint_blocks):
            transformer_options["block_index"] = i
            if ("double_block", i) in blocks_replace:

                def block_wrap(args, block=block):
                    out = {}
                    out["txt"], out["img"] = block(args["txt"], args["img"], c=args["vec"])
                    return out

                out = blocks_replace[("double_block", i)]({"img": x, "txt": context, "vec": c, "transformer_options": transformer_options}, {"original_block": block_wrap})
                context, x = out["txt"], out["img"]
            else:
                context, x = block(context, x, c=c)

            if control is not None and (control_o := control.get("output")) is not None and i < len(control_o) and control_o[i] is not None:
                x = x + control_o[i]

        x = self.final_layer(x, c)
        return self.unpatchify(x, h, w)[:, :, :h_orig, :w_orig]
