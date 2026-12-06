from safetensors.torch import load_file

sd = load_file(r'S:\SD_paint\stable-diffusion-webui-50XX-main\models\Stable-diffusion\flux-2-klein-base-9b-fp8.safetensors')
matches = [k for k in sd.keys() if 'norm' in k.lower()]
print(f'--- All {len(matches)} norm keys ---')
for m in sorted(matches):
    print(m)
