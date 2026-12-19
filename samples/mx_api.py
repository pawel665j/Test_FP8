import inspect
import torch

print(torch.__version__)
for n in ("_scaled_mm", "_scaled_mm_v2", "_scaled_grouped_mm"):
    f = getattr(torch, n, None)
    if f is None:
        continue
    try:
        print(n, inspect.signature(f))
    except (ValueError, TypeError):
        print(n, "(builtin, сигнатура недоступна)")
    doc = (getattr(f, "__doc__", "") or "").strip().splitlines()
    if doc:
        print("   ", doc[0][:160])

f = getattr(torch.nn.functional, "scaled_mm", None)
print("F.scaled_mm:", bool(f))
if f:
    try:
        print("   ", inspect.signature(f))
    except (ValueError, TypeError):
        pass

for mod in (torch, torch._C, torch.nn.functional):
    hits = [n for n in dir(mod)
            if any(k in n.lower() for k in ("scaling", "swizzle", "blockwise", "mxfp", "recipe"))]
    if hits:
        print(mod.__name__, hits)