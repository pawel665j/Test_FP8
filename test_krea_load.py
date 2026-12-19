"""Test SingleStreamDiT loading from Krea2 checkpoint."""
import sys
sys.path.insert(0, "S:/test")

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

import torch
import gc
gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

from safetensors.torch import load_file as safe_load_file
from krea import SingleStreamDiT

model_path = r"S:\SD_paint\stable-diffusion-webui-50XX-main\models\Stable-diffusion\Animosity_Krea2_V2.0_fp8.safetensors"

print("Loading state_dict...")
state_dict = safe_load_file(str(model_path))

# Detect architecture
print("Detecting architecture...")
params = {}

# features: first.weight = nn.Linear(channels*patch^2, features) -> (features, channels*patch^2)
if "first.weight" in state_dict:
    params["features"] = state_dict["first.weight"].shape[0]  # out_features = features
    params["channels"] = state_dict["first.weight"].shape[1] // 4  # in_features / patch^2

# layers
block_keys = [k for k in state_dict if k.startswith("blocks.") and k.endswith(".mod.lin")]
layer_nums = set(int(k.split(".")[1]) for k in block_keys)
params["layers"] = len(layer_nums)

# tdim
if "tmlp.0.weight" in state_dict:
    params["tdim"] = state_dict["tmlp.0.weight"].shape[1]

# txtdim
if "txtfusion.layerwise_blocks.0.attn.wq.weight" in state_dict:
    params["txtdim"] = state_dict["txtfusion.layerwise_blocks.0.attn.wq.weight"].shape[1]

# heads, kvheads — GQA ratio = wq/wk dim ratio
if "blocks.0.attn.wq.weight" in state_dict and "blocks.0.attn.wk.weight" in state_dict:
    wq_dim = state_dict["blocks.0.attn.wq.weight"].shape[0]  # headdim * heads
    wk_dim = state_dict["blocks.0.attn.wk.weight"].shape[0]  # headdim * kvheads
    gqa_ratio = wq_dim // wk_dim  # heads / kvheads
    # Standard headdim for Krea2/FLUX = 128
    headdim = 128
    params["heads"] = wq_dim // headdim
    params["kvheads"] = wk_dim // headdim
    params["gqa_ratio"] = gqa_ratio

# multiplier
if "blocks.0.mlp.gate.weight" in state_dict:
    mlp_dim = state_dict["blocks.0.mlp.gate.weight"].shape[0]
    params["multiplier"] = mlp_dim * 3 // (2 * params["features"])

# txtlayers: из projector.weight (num_txt_layers, 1)
if "txtfusion.projector.weight" in state_dict:
    params["txtlayers"] = state_dict["txtfusion.projector.weight"].shape[1]

# txtheads, txtkvheads: из txtfusion attention (no GQA, heads=kvheads=txtdim//headdim)
if "txtfusion.layerwise_blocks.0.attn.wq.weight" in state_dict:
    txt_wq_dim = state_dict["txtfusion.layerwise_blocks.0.attn.wq.weight"].shape[0]  # = txtdim
    params["txtheads"] = txt_wq_dim // 128  # headdim = 128
    params["txtkvheads"] = params["txtheads"]  # no GQA in txtfusion

params["patch"] = 2
params["bias"] = False
params["theta"] = 1e3

print(f"Architecture params: {params}")

# Create and load model
print("\nCreating SingleStreamDiT...")
transformer = SingleStreamDiT(**params)
print(f"Model created on CPU")

print("\nLoading state_dict...")
transformer.load_state_dict(state_dict, strict=False)
print("State dict loaded OK")

# Move to GPU
print("\nMoving to GPU 1...")
transformer = transformer.to("cuda:1", dtype=torch.bfloat16)
print("Model on GPU 1")

# Test forward pass with dummy inputs
print("\nTesting forward pass...")
bs = 1
H, W = 512, 768
patch = 2
h_, w_ = H // patch, W // patch

# Dummy latents (channels=16 from first.weight)
x = torch.randn(bs, 16, H, W, device="cuda:1", dtype=torch.bfloat16)
x = x.unsqueeze(2)  # (bs, 16, 1, H, W) for SingleStreamDiT format

# Dummy timesteps
timesteps = torch.tensor([1], device="cuda:1")

# Dummy context (txtdim=2560)
context = torch.randn(bs, 77, params["txtdim"], device="cuda:1", dtype=torch.bfloat16)

print(f"x shape: {x.shape}")
print(f"timesteps: {timesteps}")
print(f"context shape: {context.shape}")

try:
    with torch.inference_mode():
        output = transformer(x, timesteps, context)
    print(f"Output shape: {output.shape}")
    print("✅ Forward pass SUCCESS")
except Exception as e:
    print(f"❌ Forward pass FAILED: {e}")
    import traceback
    traceback.print_exc()
