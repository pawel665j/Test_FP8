"""Test Krea2 SingleStreamDiT — FP8 directly to GPU, no CPU dequantization."""
import sys
sys.path.insert(0, "S:/test")

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"

import torch
import gc

# ===== STEP 1: Read safetensors header ONLY (no weight data loaded) =====
print("=" * 60)
print("STEP 1: Read safetensors header (metadata only)")
print("=" * 60)

from safetensors import safe_open
from pathlib import Path

model_path = r"S:\SD_paint\stable-diffusion-webui-50XX-main\models\Stable-diffusion\Animosity_Krea2_V2.0_fp8.safetensors"

# Read header only — no tensor data loaded
with safe_open(str(model_path), framework="pt") as f:
    meta = f.metadata()
    keys = list(f.keys())
    
    # Count dtypes from headers
    dtypes = {}
    for k in keys:
        dtype_str = f.get_slice(k).get_dtype()
        dtypes[dtype_str] = dtypes.get(dtype_str, 0) + 1
    
    # Count by prefix
    prefixes = {}
    for k in keys:
        prefix = k.split(".")[0]
        prefixes[prefix] = prefixes.get(prefix, 0) + 1

print(f"Total keys: {len(keys)}")
print(f"DTYPES: {dtypes}")
print(f"PREFIXES: {dict(sorted(prefixes.items(), key=lambda x: -x[1]))}")

# Detect architecture from shapes (no tensor data loaded!)
print("\nDetecting architecture from tensor shapes...")
params = {}

# features from first.weight.shape[0]
with safe_open(str(model_path), framework="pt") as f:
    first_shape = f.get_slice("first.weight").get_shape()  # (features, channels*patch^2)
    params["features"] = first_shape[0]
    params["channels"] = first_shape[1] // 4  # patch=2, patch^2=4
    
    # layers from block indices
    block_keys = [k for k in f.keys() if k.startswith("blocks.") and k.endswith(".mod.lin")]
    layer_nums = set(int(k.split(".")[1]) for k in block_keys)
    params["layers"] = len(layer_nums)
    
    # tdim
    params["tdim"] = f.get_slice("tmlp.0.weight").get_shape()[1]
    
    # txtdim
    params["txtdim"] = f.get_slice("txtfusion.layerwise_blocks.0.attn.wq.weight").get_shape()[1]
    
    # heads, kvheads from attention weights
    wq_shape = f.get_slice("blocks.0.attn.wq.weight").get_shape()  # (features, features)
    wk_shape = f.get_slice("blocks.0.attn.wk.weight").get_shape()  # (kvheads*headdim, features)
    headdim = params["features"] // 48  # heads=48
    params["heads"] = 48
    params["kvheads"] = wk_shape[0] // headdim
    
    # multiplier
    gate_shape = f.get_slice("blocks.0.mlp.gate.weight").get_shape()
    mlpdim = gate_shape[0]
    params["multiplier"] = mlpdim * 3 // (2 * params["features"])
    
    # txtlayers
    params["txtlayers"] = f.get_slice("txtfusion.projector.weight").get_shape()[1]
    
    # txtheads
    params["txtheads"] = params["txtdim"] // headdim
    params["txtkvheads"] = params["txtheads"]

params["patch"] = 2
params["bias"] = False
params["theta"] = 1e3

print(f"Architecture: {params}")

# ===== STEP 2: Create model on CPU =====
print("\n" + "=" * 60)
print("STEP 2: Create SingleStreamDiT on CPU")
print("=" * 60)

from mmdit import SingleStreamDiT, SingleMMDiTConfig

config = SingleMMDiTConfig(**params)
transformer = SingleStreamDiT(config)
print(f"Model created. Parameters: {sum(p.numel() for p in transformer.parameters()):,}")

# ===== STEP 3: Load FP8 weights DIRECTLY to GPU =====
print("\n" + "=" * 60)
print("STEP 3: Load FP8 weights directly to GPU (no CPU dequantization)")
print("=" * 60)

# Calculate expected VRAM
total_params = sum(p.numel() for p in transformer.parameters())
print(f"Total params: {total_params:,}")
print(f"BF16 size: {total_params * 2 / 1024**3:.1f} GB")
print(f"FP8 size: {total_params / 1024**3:.1f} GB")

# Load state dict key by key, FP8 tensors stay FP8, load directly to GPU
state_dict = {}
fp8_count = 0
bf16_count = 0

with safe_open(str(model_path), framework="pt") as f:
    for key in f.keys():
        tensor = f.get_tensor(key)
        dtype = tensor.dtype
        
        # Determine target device and dtype
        if dtype == torch.float8_e4m3fn:
            # FP8 stays FP8, load to GPU
            target_dtype = torch.float8_e4m3fn
            target_device = "cuda:0"
            fp8_count += 1
        elif dtype == torch.float32:
            # Scale params stay FP32 on GPU
            target_dtype = torch.float32
            target_device = "cuda:0"
        else:
            # BF16 stays BF16 on GPU
            target_dtype = torch.bfloat16
            target_device = "cuda:0"
            bf16_count += 1
        
        # Load directly to target device
        state_dict[key] = tensor.to(device=target_device, dtype=target_dtype)

print(f"Loaded: {fp8_count} FP8 tensors, {bf16_count} BF16/FP32 tensors")
print(f"VRAM after load: {torch.cuda.memory_allocated('cuda:0') / 1024**3:.1f} GB")

# ===== STEP 4: Load into model =====
print("\n" + "=" * 60)
print("STEP 4: load_state_dict")
print("=" * 60)

# Delete raw state_dict to free memory
del state_dict
gc.collect()

# Now load into transformer (weights are already on GPU)
# We need to move transformer to GPU first
transformer = transformer.to("cuda:0", dtype=torch.bfloat16)

# Load FP8 weights — they'll be placed directly into FP8Linear if we had one
# For now, regular nn.Linear will hold FP8 tensors (unusual but works)
transformer.load_state_dict(state_dict, strict=False)
print("State dict loaded OK")
print(f"VRAM after load_state_dict: {torch.cuda.memory_allocated('cuda:0') / 1024**3:.1f} GB")

# ===== STEP 5: Forward pass test =====
print("\n" + "=" * 60)
print("STEP 5: Forward pass test")
print("=" * 60)

bs = 1
H, W = 512, 768
patch = 2
h_, w_ = H // patch, W // patch

# Create dummy inputs on GPU
x = torch.randn(bs, params["channels"], H, W, device="cuda:0", dtype=torch.bfloat16)
x = x.unsqueeze(2)  # (bs, C, 1, H, W)

timesteps = torch.tensor([1], device="cuda:0")

# Context: txtdim=2560, seq_len=77
context = torch.randn(bs, 77, params["txtdim"], device="cuda:0", dtype=torch.bfloat16)

# Mask
mask = torch.ones(bs, 77 + h_ * w_ // 4, dtype=torch.bool, device="cuda:0")

# Positions
pos = torch.zeros(bs, 77 + h_ * w_ // 4, 3, device="cuda:0", dtype=torch.float32)

print(f"x shape: {x.shape}")
print(f"context shape: {context.shape}")
print(f"timesteps: {timesteps}")

try:
    with torch.inference_mode():
        output = transformer(
            img=x,
            context=context,
            t=timesteps,
            pos=pos,
            mask=mask,
        )
    print(f"Output shape: {output.shape}")
    print("✅ Forward pass SUCCESS")
    print(f"Final VRAM: {torch.cuda.memory_allocated('cuda:0') / 1024**3:.1f} GB")
except Exception as e:
    print(f"❌ Forward pass FAILED: {e}")
    import traceback
    traceback.print_exc()
