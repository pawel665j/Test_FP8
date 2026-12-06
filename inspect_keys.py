from safetensors.torch import load_file

sd = load_file(r'S:\SD_paint\stable-diffusion-webui-50XX-main\models\Stable-diffusion\flux-2-klein-base-9b-fp8.safetensors')
patterns = ['norm', 'ada', 'time', 'context']
for pat in patterns:
    matches = [k for k in sd.keys() if pat in k.lower()]
    print(f'--- Keys containing "{pat}" ({len(matches)}) ---')
    for m in sorted(matches)[:30]:
        print(m)
    if len(matches) > 30:
        print(f'... and {len(matches)-30} more')
    print()
