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

from safetensors.torch import load_file as safe_load_file
from krea import SingleStreamDiT

model_path = r"S:\SD_paint\stable-diffusion-webui-50XX-main\models\Stable-diffusion\Animosity_Krea2_V2.0_fp8.safetensors"

print("Loading state_dict...")
state_dict = safe_load_file(str(model_path))

# Detect architecture
print("Detecting architecture...")
params = {}

# features
if "first.weight" in state_dict:
    params["features"] = state_dict["first.weight"].shape[1]
    params["channels"] = state_dict["first.weight"].shape[0] // 4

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

# heads, kvheads
if "blocks.0.attn.wq.weight" in state_dict and "blocks.0.attn.wk.weight" in state_dict:
    headdim = params["features"] // state_dict["blocks.0.attn.wq.weight"].shape[0]
    params["heads"] = params["features"] // headdim
    params["kvheads"] = state_dict["blocks.0.attn.wk.weight"].shape[0] // headdim

# multiplier
if "blocks.0.mlp.gate.weight" in state_dict:
    mlp_dim = state_dict["blocks.0.mlp.gate.weight"].shape[0]
    params["multiplier"] = mlp_dim * 3 // (2 * params["features"])

# txtlayers
lw_keys = [k for k in state_dict if "txtfusion.layerwise_blocks" in k]
lw_nums = set(int(k.split(".")[2]) for k in lw_keys if k.split(".")[2].isdigit())
params["txtlayers"] = len(lw_nums)

# txtheads, txtkvheads
params["txtheads"] = params["heads"]
params["txtkvheads"] = params["kvheads"]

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
print("\nMoving to GPU 0...")
transformer = transformer.to("cuda:0", dtype=torch.bfloat16)
print("Model on GPU 0")

# Test forward pass with dummy inputs
print("\nTesting forward pass...")
bs = 1
H, W = 512, 768
patch = 2
h_, w_ = H // patch, W // patch

# Dummy latents (channels=16 from first.weight)
x = torch.randn(bs, 16, H, W, device="cuda:0", dtype=torch.bfloat16)
x = x.unsqueeze(2)  # (bs, 16, 1, H, W) for SingleStreamDiT format

# Dummy timesteps
timesteps = torch.tensor([1], device="cuda:0")

# Dummy context (txtdim=2560)
context = torch.randn(bs, 77, params["txtdim"], device="cuda:0", dtype=torch.bfloat16)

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
