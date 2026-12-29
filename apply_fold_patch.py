"""apply_fold_patch.py - puts fold mode into krea2_fp8_native.py.
Run:  .venv\Scripts\python.exe apply_fold_patch.py
Revert: .venv\Scripts\python.exe apply_fold_patch.py --revert
"""
from __future__ import annotations
import shutil, sys
from pathlib import Path

TARGET = Path(__file__).resolve().parent / "krea2_fp8_native.py"
BAK = TARGET.with_suffix(".py.bak")

NEW_BLOCK = r'''def _k2_plain(m, x):
    """Plain: dequant weight on the fly. Exotic / CPU / fallback after error."""
    dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    if x.dtype != dt:
        x = x.to(dt)
    wq = m.weight.to(dt)
    sc = m._k2_scale
    if sc is not None:
        wq = wq * sc.to(dt)
    b = m.bias
    return F.linear(x, wq, b.to(dt) if b is not None else None)


def _install(m, scale, w8a8):
    """Mode set ONCE at load time: tensor | naked | fold | plain.
    fold - per-output-channel scale applied AFTER GEMM,
    so rowwise kernel is not needed (sm_120 does not support it)."""
    m.register_buffer("_k2_scale", scale)
    N, K = m.weight.shape
    mode = "plain"
    if w8a8 and m.weight.dtype == torch.float8_e4m3fn and K % 16 == 0 and N % 16 == 0:
        if scale is None:
            mode = "naked"
        elif scale.numel() == 1:
            mode = "tensor"
        elif scale.numel() == N:
            mode = "fold"
    m._k2_mode = mode
    m._k2_w8a8 = mode != "plain"

    if not m._k2_w8a8:
        m.forward = lambda x: _k2_plain(m, x)
        return

    one = torch.ones(1, device=m.weight.device, dtype=torch.float32)
    post = None
    if mode == "tensor":
        sb = scale.reshape(1).float().contiguous()
    elif mode == "fold":
        sb = one
        post = scale.reshape(1, N).float().contiguous()   # [1,N] - works with [N,1] or [1,N]
    else:
        sb = one
    m.register_buffer("_k2_sb", sb)
    m.register_buffer("_k2_post", post)   # None-buffer is legal, .to()/park skips it

    def fwd(x):
        if m._k2_w8a8 and x.is_cuda:
            w = m.weight
            dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
            try:
                x2 = x.reshape(-1, K)
                if not x2.is_contiguous():
                    x2 = x2.contiguous()
                sa = (x2.abs().amax().float() / MAX8).clamp_min(1e-12).reshape(1)
                x8 = (x2 * (1.0 / sa).to(x2.dtype)).clamp(-MAX8, MAX8).to(torch.float8_e4m3fn)
                y = torch._scaled_mm(x8, w.t(), scale_a=sa, scale_b=m._k2_sb, out_dtype=dt)
                if isinstance(y, tuple):
                    y = y[0]
                if m._k2_post is not None:
                    y = y.mul_(m._k2_post.to(dt))   # in-place: no second [M,N]
                y = y.reshape(*x.shape[:-1], N)
                return y if m.bias is None else y + m.bias.to(dt)
            except Exception as e:
                m._k2_w8a8 = False
                m._k2_w8a8_err = f"{type(e).__name__}: {e}"
                if not getattr(m, "_k2_err_logged", False):
                    m._k2_err_logged = True
                    try:
                        print(f"[w8a8 FAIL] {type(e).__name__}: {e}")
                    except Exception:
                        print(f"[w8a8 FAIL] {type(e).__name__}")   # ASCII, won't die on cp1251
        return _k2_plain(m, x)
    m.forward = fwd


'''

NEW_REPORT = r'''def w8a8_report(net):
    mods = [(n, m) for n, m in net.named_modules() if hasattr(m, "_k2_w8a8")]
    errs = [(n, m._k2_w8a8_err) for n, m in mods if getattr(m, "_k2_w8a8_err", None)]
    modes = {}
    for _, m in mods:
        k = getattr(m, "_k2_mode", "?")
        modes[k] = modes.get(k, 0) + 1
    return {"installed": len(mods),
            "alive": sum(bool(getattr(m, "_k2_w8a8", False)) for _, m in mods),
            "fallen": len(errs),
            "first_err": errs[0] if errs else None,
            "modes": modes}
'''


def main():
    if "--revert" in sys.argv:
        if BAK.exists():
            shutil.copy2(BAK, TARGET)
            print("[OK] reverted from", BAK.name)
        else:
            print("[!] no backup found")
        return
    src = TARGET.read_text("utf-8")
    if 'mode = "fold"' in src:
        print("[OK] patch already applied - doing nothing")
        return

    start = src.find("def _k2_plain(")
    if start < 0:
        start = src.find("def _install(")
    end = src.find("def _mv(")
    if start < 0 or end < 0 or end <= start:
        print("[!] could not find _install/_mv boundaries - edit manually")
        sys.exit(1)
    new = src[:start] + NEW_BLOCK + src[end:]

    r = new.find("def w8a8_report(")
    if r >= 0 and "\ndef " not in new[r + 1:]:
        new = new[:r] + NEW_REPORT

    anchor = 'rep["w8a8"] += parent._k2_w8a8'
    if anchor in new and "w8a8_modes" not in new:
        new = new.replace(anchor, anchor
            + '\n                modes = rep.setdefault("w8a8_modes", {})'
            + '\n                modes[parent._k2_mode] = modes.get(parent._k2_mode, 0) + 1', 1)

    try:
        compile(new, str(TARGET), "exec")
    except SyntaxError as e:
        print("[!] SyntaxError - file NOT touched:", e)
        sys.exit(1)
    shutil.copy2(TARGET, BAK)
    TARGET.write_text(new, "utf-8")
    print("[OK] patch applied ->", TARGET)
    print("     backup:", BAK.name, "| revert: --revert")


if __name__ == "__main__":
    main()
