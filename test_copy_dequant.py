import sys
sys.path.insert(0, "S:/test")
import torch
from safetensors.torch import load_file

sd = load_file(r"S:\SD_paint\stable-diffusion-webui-50XX-main\models\Stable-diffusion\flux-2-klein-base-9b-fp8.safetensors")

# Берём реальный FP8 вес + scale
fp8_key = "double_blocks.0.img_mlp.0.weight"
ws_key = "double_blocks.0.img_mlp.0.weight_scale"

w_fp8 = sd[fp8_key]
ws = sd[ws_key]

# Восстанавливаем оригинальный bf16 вес
w_bf16 = w_fp8.float() * ws

print(f"Original BF16 weight: shape={w_bf16.shape} amax={w_bf16.abs().max():.6f} median={w_bf16.abs().median():.6f}")

# Путь 1: naive copy_ (как делает load_state_dict)
buf = torch.empty_like(w_bf16, dtype=torch.float8_e4m3fn)
buf.copy_(w_bf16)
w_naive = buf.float()

# Путь 2: scaled quantization (правильный путь)
scale = w_bf16.abs().max() / 448.0
q = (w_bf16 / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
w_scaled = q.float() * scale

print(f"\n=== Naive copy_ (buf.copy_(bf16)) ===")
zeroed_naive = ((w_naive == 0) & (w_bf16 != 0)).float().mean()
rel_naive = ((w_naive - w_bf16).abs() / w_bf16.abs().clamp_min(1e-8)).median()
print(f"  Zeroed: {zeroed_naive.item()*100:.1f}%")
print(f"  Median rel error: {rel_naive.item():.4f}")
print(f"  Naive amax: {w_naive.abs().max():.4f}")

print(f"\n=== Scaled quantization (q = (w/scale).clamp(-448,448).to(fp8)) ===")
zeroed_scaled = ((w_scaled == 0) & (w_bf16 != 0)).float().mean()
rel_scaled = ((w_scaled - w_bf16).abs() / w_bf16.abs().clamp_min(1e-8)).median()
print(f"  Zeroed: {zeroed_scaled.item()*100:.1f}%")
print(f"  Median rel error: {rel_scaled.item():.4f}")
print(f"  Scaled amax: {w_scaled.abs().max():.6f}")

# Проверяем весь state dict
print(f"\n=== Full state dict analysis ===")
fp8_keys = [k for k in sd if k.endswith(".weight") and sd[k].dtype == torch.float8_e4m3fn]
ws_keys = [k for k in sd if k.endswith(".weight_scale")]

total_naive_zeroed = 0
total_scaled_zeroed = 0
total_naive_rel = 0.0
total_scaled_rel = 0.0
count = 0

for fp8_k in fp8_keys[:20]:  # первые 20
    base = fp8_k[:-len(".weight")]
    ws_k = base + ".weight_scale"
    if ws_k not in sd:
        continue
    
    w_fp8 = sd[fp8_k]
    ws = sd[ws_k]
    w_bf16 = w_fp8.float() * ws
    
    # naive
    buf = torch.empty_like(w_bf16, dtype=torch.float8_e4m3fn)
    buf.copy_(w_bf16)
    zeroed = ((buf.float() == 0) & (w_bf16 != 0)).float().mean()
    total_naive_zeroed += zeroed.item()
    
    # scaled
    scale = w_bf16.abs().max() / 448.0
    q = (w_bf16 / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    w_scaled = q.float() * ws
    zeroed_s = ((w_scaled == 0) & (w_bf16 != 0)).float().mean()
    total_scaled_zeroed += zeroed_s.item()
    
    count += 1

print(f"  Naive avg zeroed: {total_naive_zeroed/count*100:.1f}%")
print(f"  Scaled avg zeroed: {total_scaled_zeroed/count*100:.1f}%")
print(f"  Sampled {count} layers")

print(f"\n=== VERDICT ===")
if total_naive_zeroed/count > 0.1:
    print("  naive copy_ УБИВАЕТ веса — >10% обнулено")
    print("  FP8Linear._load_from_state_dict НЕЛЬЗЯ использовать copy_ напрямую")
else:
    print("  naive copy_ OK — веса не обнуляются")
