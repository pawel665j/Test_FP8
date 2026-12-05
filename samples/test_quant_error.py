import sys
sys.path.insert(0, "S:/test")
import torch
from safetensors.torch import load_file

sd = load_file(r"S:\SD_paint\stable-diffusion-webui-50XX-main\models\Stable-diffusion\flux-2-klein-base-9b-fp8.safetensors")
fp8_key = "double_blocks.0.img_mlp.0.weight"
ws_key = "double_blocks.0.img_mlp.0.weight_scale"
w_fp8 = sd[fp8_key]
ws = sd[ws_key]
w_bf16 = w_fp8.float() * ws

# FP8 квантизация — сравниваем back vs w (НЕ q vs q!)
scale = w_bf16.abs().max() / 448.0
q = (w_bf16 / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
back = q.float() * ws  # back = q.float() * weight_scale (из файла)

# Три ошибки — все на back vs w
err_copy = (q.float() - q.float()).abs().max()  # q vs q = 0 (это копирование)
err_max = (back - w_bf16).abs().max() / w_bf16.abs().max()
err_median = ((back - w_bf16).abs() / w_bf16.abs().clamp_min(1e-8)).median()
err_zeroed = ((back == 0) & (w_bf16 != 0)).float().mean() * 100

print(f"FP8 quantization error (3 paths, back vs w):")
print(f"  copy_ (q vs q): {err_copy:.10f} (должно быть 0)")
print(f"  max rel error: {err_max.item()*100:.2f}%")
print(f"  median rel error: {err_median.item()*100:.2f}%")
print(f"  zeroed weights: {err_zeroed:.1f}%")

# Проверяем 108 FP8 весов
print(f"\nFull model analysis (108 FP8 layers):")
fp8_keys = [k for k in sd if k.endswith(".weight") and sd[k].dtype == torch.float8_e4m3fn]
ws_keys = [k for k in sd if k.endswith(".weight_scale")]
matched = sum(1 for k in fp8_keys if k + ".weight_scale" in sd)
print(f"  FP8 weights: {len(fp8_keys)}")
print(f"  With weight_scale: {matched}")

total_max_err = 0.0
total_med_err = 0.0
total_zeroed = 0.0
count = 0
for fp8_k in fp8_keys:
    base = fp8_k[:-len(".weight")]
    ws_k = base + ".weight_scale"
    if ws_k not in sd:
        continue
    w_fp8 = sd[fp8_k]
    ws = sd[ws_k]
    w_bf16 = w_fp8.float() * ws
    scale = w_bf16.abs().max() / 448.0
    q = (w_bf16 / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    back = q.float() * ws  # back vs w_bf16
    total_max_err += (back - w_bf16).abs().max() / w_bf16.abs().max()
    total_med_err += ((back - w_bf16).abs() / w_bf16.abs().clamp_min(1e-8)).median()
    total_zeroed += ((back == 0) & (w_bf16 != 0)).float().mean()
    count += 1

avg_max = total_max_err / count * 100
avg_med = total_med_err / count * 100
avg_zeroed = total_zeroed / count * 100
print(f"  Avg max rel error: {avg_max:.2f}%")
print(f"  Avg median rel error: {avg_med:.2f}%")
print(f"  Avg zeroed: {avg_zeroed:.1f}%")
print(f"\nThreshold for acceptance:")
print(f"  max error < 5%: {'OK' if avg_max < 5 else 'FAIL'}")
print(f"  median error < 2%: {'OK' if avg_med < 2 else 'WARN'}")
