"""Probe-скрипт: читает заголовок safetensors-файла FLUX.2 Klein без загрузки весов."""
import sys
import collections
from safetensors import safe_open

path = sys.argv[1] if len(sys.argv) > 1 else r"S:\SD_paint\stable-diffusion-webui-50XX-main\models\Stable-diffusion\flux-2-klein-base-9b-fp8.safetensors"

print(f"Reading: {path}")
with safe_open(path, framework="pt") as f:
    keys = list(f.keys())
    print(f"Total keys: {len(keys)}")
    print("\nFirst 25 keys:")
    for k in keys[:25]:
        print(f"  {k}")
    
    print("\nTime/guidance keys:")
    tg = [k for k in keys if "time" in k or "guidance" in k]
    for k in tg[:15]:
        print(f"  {k}")
    
    print(f"\nFused QKV (scale_weight) count: {sum(1 for k in keys if 'scale_weight' in k)}")
    print(f"double_blocks count: {sum(1 for k in keys if k.startswith('double_blocks.'))}")
    print(f"single_blocks count: {sum(1 for k in keys if k.startswith('single_blocks.'))}")
    
    # Detect dtype from slices
    dtypes = collections.Counter()
    for k in keys[:200]:  # sample first 200 keys
        try:
            dtype = str(f.get_slice(k).get_dtype())
            dtypes[dtype] += 1
        except Exception:
            pass
    print(f"\nDtype distribution (sample): {dict(dtypes)}")
    
    # Check for FP8-specific keys
    fp8_keys = [k for k in keys if 'scale_weight' in k or 'F8' in k]
    print(f"\nFP8-related keys found: {len(fp8_keys)}")
    if fp8_keys:
        print("  Sample:", fp8_keys[:5])
    
    # Check for Klein-specific keys
    klein_keys = [k for k in keys if 'double_stream_modulation' in k]
    print(f"\nKlein double_stream_modulation keys: {len(klein_keys)}")
    if klein_keys:
        print("  Sample:", klein_keys[:5])
