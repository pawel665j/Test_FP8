from safetensors.torch import load_file
sd = load_file(r"S:\SD_paint\stable-diffusion-webui-50XX-main\models\Stable-diffusion\flux-2-klein-base-9b-fp8.safetensors")

# Show all single_blocks keys
print("=== SINGLE_BLOCKS KEYS ===")
for k in sorted(sd.keys()):
    if k.startswith("single_blocks."):
        print(k)

print(f"\nTotal single_blocks: {sum(1 for k in sd.keys() if k.startswith('single_blocks.'))}")
print(f"Total double_blocks: {sum(1 for k in sd.keys() if k.startswith('double_blocks.'))}")
print(f"Total keys: {len(sd)}")

# Show non-block keys
print("\n=== NON-BLOCK KEYS ===")
for k in sorted(sd.keys()):
    if not k.startswith("double_blocks.") and not k.startswith("single_blocks."):
        print(k)
