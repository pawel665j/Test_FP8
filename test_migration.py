import sys
sys.path.insert(0, "S:/test")
import torch
from fp8_runtime import FP8Linear

# Test: cuda:0 to cuda:1 migration
print("Test: cuda:0 -> cuda:1 migration")
w = torch.randn(1024, 2048)
q = w.to(torch.float8_e4m3fn)
ws = torch.tensor(0.001)
m = FP8Linear(q, ws, None)

# Start on cuda:0
m.to("cuda:0")
print(f"  Before: weight={m.weight.dtype} {m.weight.device}")

# Migrate to cuda:1
m.to("cuda:1")
print(f"  After .to(cuda:1): weight={m.weight.dtype} {m.weight.device}")
ok = m.weight.dtype == torch.float8_e4m3fn and m.weight.device.type == "cuda" and m.weight.device.index == 1
print(f"  {'OK' if ok else 'FAIL'}")

# Test: cuda:1 to cuda:0 (back)
m.to("cuda:0")
print(f"  After .to(cuda:0): weight={m.weight.dtype} {m.weight.device}")
ok = m.weight.dtype == torch.float8_e4m3fn and m.weight.device.type == "cuda" and m.weight.device.index == 0
print(f"  {'OK' if ok else 'FAIL'}")

# Test: enable_model_cpu_offload pattern
print("\nTest: .to('cpu') then .to('cuda:0')")
m2 = FP8Linear(q, ws, None)
m2.to("cuda:0")
print(f"  Before: weight={m2.weight.dtype} {m2.weight.device}")
m2.to("cpu")
print(f"  After .to(cpu): weight={m2.weight.dtype} {m2.weight.device}")
ok = m2.weight.dtype == torch.float8_e4m3fn and m2.weight.device.type == "cpu"
print(f"  {'OK' if ok else 'FAIL'}")
m2.to("cuda:0")
print(f"  After .to(cuda:0): weight={m2.weight.dtype} {m2.weight.device}")
ok = m2.weight.dtype == torch.float8_e4m3fn and m2.weight.device.type == "cuda"
print(f"  {'OK' if ok else 'FAIL'}")
