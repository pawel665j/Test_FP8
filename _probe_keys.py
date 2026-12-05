from safetensors import safe_open
from pathlib import Path

p = Path(r"S:\SD_paint\stable-diffusion-webui-50XX-main\models\Stable-diffusion\Animosity_Krea2_V2.0_fp8.safetensors")
f = safe_open(str(p), "pt")
keys = f.keys()

print(f"Total keys: {len(keys)}")

# Top-level prefixes
prefixes = {}
for k in keys:
    prefix = k.split(".")[0]
    prefixes[prefix] = prefixes.get(prefix, 0) + 1

for name, count in sorted(prefixes.items(), key=lambda x: -x[1]):
    print(f"  {name}: {count}")

print("\nSample keys (first 30):")
for k in list(keys)[:30]:
    print(f"  {k}")
