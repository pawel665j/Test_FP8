#!/usr/bin/env python3
r"""mx_oracle.py — оракул MXFP8 (блок 32, E8M0): проверяем ЧИСЛА, а не «не упало».
Запуск: python mx_oracle.py     Откат = удалить файл.
"""
from __future__ import annotations
import torch

FP8 = torch.float8_e4m3fn
E8M0 = getattr(torch, "float8_e8m0fnu", None)
MAX8, BLK = 448.0, 32


def quant_mx(t):
    """[R,K] -> (fp8[R,K], e8m0-байты[R,K/32], exp[R,K/32,1])"""
    R, K = t.shape
    b = t.float().reshape(R, K // BLK, BLK)
    amax = b.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    e = torch.ceil(torch.log2(amax / MAX8)).clamp(-127.0, 127.0)
    q = (b / torch.exp2(e)).reshape(R, K).to(FP8)
    return q, (e.squeeze(-1) + 127.0).to(torch.uint8), e


def deq_mx(q, e):
    R, K = q.shape
    return (q.float().reshape(R, K // BLK, BLK) * torch.exp2(e)).reshape(R, K)


def main():
    dev = "cuda:0"
    print(torch.__version__, torch.cuda.get_device_name(dev),
          torch.cuda.get_device_capability(dev))
    if E8M0 is None:
        print("нет float8_e8m0fnu — MX недоступен"); return
    torch.manual_seed(0)
    M, K, N = 128, 512, 256
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05
    xq, xs, xe = quant_mx(x)
    wq, ws, we = quant_mx(w)
    ref = deq_mx(xq, xe) @ deq_mx(wq, we).t()          # эталон в fp32
    try:
        out = torch._scaled_mm(xq, wq.t(), scale_a=xs.view(E8M0),
                               scale_b=ws.view(E8M0), out_dtype=torch.bfloat16)
        out = out[0] if isinstance(out, tuple) else out
        err = ((out.float() - ref).norm() / ref.norm().clamp_min(1e-9)).item()
        print(f"MX native vs dequant: {err:.6f}   (ожидаем ~0.000x)")
        print("→ раскладка ВЕРНА" if err < 0.01 else "→ раскладка НЕ та (оси/свиззл)")
    except Exception as ex:
        print(f"{type(ex).__name__}: {ex}")
    print("has _scaled_mm_v2:", hasattr(torch, "_scaled_mm_v2"))


if __name__ == "__main__":
    main()