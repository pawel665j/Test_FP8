"""audit_dit.py — сверка ключей/форм класса и чекпойнта. Meta-device, 0 RAM, 0 VRAM."""
import sys
import torch
from safetensors import safe_open
from krea import SingleStreamDiT

path = sys.argv[1] if len(sys.argv) > 1 else \
    r"S:\SD_paint\stable-diffusion-webui-forge-main\models\Stable-diffusion\krea2_turbo_fp8_scaled.safetensors"

with torch.device("meta"):
    model = SingleStreamDiT()
msd = {k: tuple(v.shape) for k, v in model.state_dict().items()}

ck = {}
with safe_open(path, framework="pt") as f:
    for k in f.keys():
        if k.endswith((".weight_scale", ".weight_scale_2", ".comfy_quant")):
            continue
        ck[k] = tuple(f.get_slice(k).get_shape())

missing = [k for k in msd if k not in ck]
unexpected = [k for k in ck if k not in msd]
mismatch = [(k, msd[k], ck[k]) for k in msd if k in ck and msd[k] != ck[k]]
print(f"model={len(msd)} ckpt={len(ck)} | missing={len(missing)} unexpected={len(unexpected)} mismatch={len(mismatch)}")
for tag, lst in (("MISSING", missing), ("UNEXPECTED", unexpected), ("MISMATCH", mismatch)):
    for x in lst[:15]:
        print(tag, x)
