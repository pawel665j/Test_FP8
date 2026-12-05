from safetensors import safe_open
from pathlib import Path

p = Path(r"S:\SD_paint\stable-diffusion-webui-50XX-main\models\Stable-diffusion\Animosity_Krea2_V2.0_fp8.safetensors")
f = safe_open(str(p), "pt")

# Key shapes for architecture detection
samples = [
    "first.weight",
    "blocks.0.attn.wq.weight",
    "blocks.0.attn.wk.weight",
    "blocks.0.attn.wv.weight",
    "blocks.0.mlp.gate.weight",
    "blocks.0.mod.lin",
    "tmlp.0.weight",
    "tproj.1.weight",
    "txtfusion.layerwise_blocks.0.attn.wq.weight",
    "txtfusion.refiner_blocks.0.attn.wq.weight",
    "txtmlp.1.weight",
    "last.linear.weight",
    "last.norm.scale",
]

print("=== Architecture parameter detection ===\n")

for key in samples:
    if key in f.keys():
        tensor = f.get_tensor(key)
        print(f"{key}: {tuple(tensor.shape)} dtype={tensor.dtype}")
    else:
        print(f"{key}: NOT FOUND")

# Count blocks
blocks = [k for k in f.keys() if k.startswith("blocks.") and k.endswith(".mod.lin")]
if blocks:
    # Get layer numbers
    layer_nums = set()
    for k in blocks:
        layer_num = k.split(".")[1]
        layer_nums.add(layer_num)
    print(f"\nNumber of blocks: {len(layer_nums)} (layers: {sorted([int(x) for x in layer_nums])[-1]+1})")

# Check txtfusion layers
txt_layers = [k for k in f.keys() if "txtfusion.layerwise_blocks" in k]
refiner_layers = [k for k in f.keys() if "txtfusion.refiner_blocks" in k]
print(f"txtfusion layerwise_blocks keys: {len(txt_layers)}")
print(f"txtfusion refiner_blocks keys: {len(refiner_layers)}")
