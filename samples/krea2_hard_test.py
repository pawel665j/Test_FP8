r"""
krea2_hard_test.py — ЖЁСТКИЙ тест ДО патча. Только krea2. Проект не изменяет.

T0  факты файла (dtype/скейлы/формы)          T4  численный ущерб каждого пути (SNR)
T1  key-map + сколько fp8-Linear БЕЗ bias     T5  загрузка фикс-логикой + VRAM + bit-exact
T2  реальные возможности sm_120 (_scaled_mm)  T6  окружение и сигнатура forward
T3  GEMM-скорость на РЕАЛЬНЫХ формах Krea2
"""
from __future__ import annotations
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse, ctypes, inspect, json, math, statistics, struct, sys, time, traceback
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

W_SCALE = (".weight_scale", ".scale_weight")
A_SCALE = (".input_scale", ".scale_input", ".activation_scale")
FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
LOW = FP8 + (torch.int8,)
BYTES = {"F64":8,"F32":4,"F16":2,"BF16":2,"I64":8,"I32":4,"I16":2,"I8":1,"U8":1,
         "BOOL":1,"F8_E4M3":1,"F8_E5M2":1,"F4":0.5}
E4M3_MAX = 448.0


def hdr_of(p: Path) -> dict:
    with p.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def snr_db(ref, test):
    ref, test = ref.float(), test.float()
    return (10 * torch.log10(ref.pow(2).sum() /
            (ref - test).pow(2).sum().clamp_min(1e-30))).item()


def bench(fn, iters=8, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def ram_gb():
    class M(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                    ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                    ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                    ("ae", ctypes.c_ulonglong)]
    m = M(); m.l = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.tp / 1024**3, 1), round(m.ap / 1024**3, 1)


# ─────────────────────────── T0 ───────────────────────────
def t0_facts(model: Path):
    h = hdr_of(model)
    t = {k: v for k, v in h.items() if k != "__metadata__"}
    dt, sc_shapes, sc_dt = Counter(), Counter(), Counter()
    scaled = naked = 0
    naked_ex, u8_ex = [], []
    storage = 0
    for k, v in t.items():
        d, sh = v["dtype"], tuple(v["shape"])
        if k.endswith(W_SCALE + A_SCALE):
            sc_shapes[str(list(sh))] += 1; sc_dt[d] += 1
            continue
        dt[d] += 1
        storage += math.prod(sh) * BYTES.get(d, 2)
        if d == "U8" and not k.endswith(".comfy_quant"):
            u8_ex.append(k)
        if d.startswith("F8") and k.endswith(".weight"):
            base = k[:-7]
            if any(base + s in t for s in W_SCALE):
                scaled += 1
            else:
                naked += 1
                if len(naked_ex) < 3: naked_ex.append(k)
    print(f"  dtypes={dict(dt)}")
    print(f"  fp8: scaled={scaled} naked={naked}   scale-dtype={dict(sc_dt)}")
    print(f"  scale-формы={dict(sc_shapes)}  → {'PER-TENSOR' if list(sc_shapes)==['[]'] else 'иное'}")
    print(f"  storage={storage/1024**3:.2f} GiB   U8-неопознанных={len(u8_ex)}")
    if u8_ex: print(f"  [!] U8 примеры: {u8_ex[:3]}")
    if naked: print(f"  [!] без скейла: {naked_ex}")
    assert scaled > 0 or naked > 0 or storage > 0, "пустой файл?"
    return {"dtypes": dict(dt), "scaled": scaled, "naked": naked,
            "scale_shapes": dict(sc_shapes), "scale_dtypes": dict(sc_dt),
            "storage_gib": round(storage / 1024**3, 3), "u8_unknown": len(u8_ex),
            "u8_examples": u8_ex[:5], "naked_examples": naked_ex,
            "tensor_count": len(t)}


# ─────────────────────────── T1 ───────────────────────────
def t1_keymap(model: Path, repo: str):
    from diffusers import Krea2Transformer2DModel
    from krea_generator import rename_krea2_raw_to_diffusers as rename

    cfg = Krea2Transformer2DModel.load_config(repo, subfolder="transformer")
    t_ram = time.perf_counter()
    with torch.device("meta"):
        net = Krea2Transformer2DModel.from_config(cfg)
    init_s = time.perf_counter() - t_ram
    exp = dict(net.state_dict())

    h = hdr_of(model)
    raw = [k for k in h if k != "__metadata__"]
    km = rename({k: k for k in raw})
    matched = [k for k in exp if k in km]
    missing = [k for k in exp if k not in km]
    extra = [k for k in km if k not in exp
             and not k.endswith(W_SCALE + A_SCALE + (".comfy_quant",))]
    # ── формы: numel-aware, тензоры в сравнение не допускаются ──
    def _shp(v):
        if isinstance(v, torch.Tensor):
            return tuple(int(s) for s in v.shape)
        if isinstance(v, dict):
            return tuple(int(s) for s in v["shape"])
        return tuple(int(s) for s in v)

    with safe_open(str(model), framework="pt") as f:
        file_shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}

    shape_bad, reshapes = [], []
    for key in exp:
        old = km.get(key)
        if old is None or old not in file_shapes:
            continue
        want, got = _shp(exp[key]), _shp(file_shapes[old])
        if want == got:
            continue
        if math.prod(want) == math.prod(got):
            reshapes.append((key, want, got))
        else:
            shape_bad.append((key, want, got))
    print(f"  >>> несовпадений ФОРМ: {len(shape_bad)}   reshape(numel ok): {len(reshapes)}")
    if shape_bad:
        print(f"  [!] {shape_bad[:5]}")

    with_bias = without_bias = 0
    mod_types, nonlin = Counter(), []
    fp8_keys = [k for k in matched if k.endswith(".weight")
                and h[km[k]]["dtype"].startswith("F8")]
    for k in fp8_keys:
        parent = net.get_submodule(k.rsplit(".", 1)[0])
        mod_types[type(parent).__name__] += 1
        if getattr(parent, "bias", None) is not None:
            with_bias += 1
        else:
            without_bias += 1
        if not isinstance(parent, torch.nn.Linear):
            nonlin.append((k, type(parent).__name__))

    print(f"  meta-init: {init_s*1000:.0f} ms, expected={len(exp)}")
    print(f"  matched={len(matched)} missing={len(missing)} extra={len(extra)}")
    print(f"  fp8-весов={len(fp8_keys)}  типов модулей={dict(mod_types)}")
    print(f"  >>> fp8-Linear С bias={with_bias}  БЕЗ bias={without_bias}")
    if missing: print(f"  [!] missing: {missing[:6]}")
    if extra:   print(f"  [!] extra: {extra[:6]}")
    if nonlin:  print(f"  [!] fp8 вне Linear: {nonlin[:4]}")

    src = inspect.getsource(Krea2Transformer2DModel.from_single_file)
    native = ("weight_scale" in src) or ("scale_weight" in src)
    print(f"  from_single_file упоминает скейлы: {native}")

    del net
    return {"init_ms": round(init_ms := init_s * 1000, 1), "expected": len(exp),
            "matched": len(matched), "missing": missing[:20], "extra": extra[:20],
            "fp8_total": len(fp8_keys), "fp8_with_bias": with_bias,
            "fp8_without_bias": without_bias, "module_types": dict(mod_types),
            "fp8_non_linear": nonlin[:10], "native_scale_hint": native,
            "shape_mismatch": shape_bad[:20]}


# ─────────────────────────── T2 ───────────────────────────
def t2_gpu(dev):
    p = torch.cuda.get_device_properties(dev)
    print(f"  {p.name}  sm_{p.major}{p.minor}  {p.total_memory/1024**3:.2f} GiB")
    M = K = N = 512
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.1
    b = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.1
    res = {"name": p.name, "sm": f"{p.major}{p.minor}",
           "total_gib": round(p.total_memory / 1024**3, 2)}

    def q(x, per_row):
        s = (x.abs().amax(dim=1, keepdim=True) if per_row
             else x.abs().amax().reshape(1, 1)).float() / E4M3_MAX
        s = s.clamp_min(1e-12)
        return (x.float() / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn), s

    for tag, per_row in (("tensorwise", False), ("rowwise", True)):
        a8, sa = q(a, per_row); b8, sb = q(b, per_row)
        sa = sa.reshape(1) if not per_row else sa
        sb = sb.reshape(1) if not per_row else sb.reshape(1, N)
        for use_bias in (False, True):
            key = f"{tag}{'_bias' if use_bias else ''}"
            try:
                out = torch._scaled_mm(a8, b8.t(), scale_a=sa, scale_b=sb,
                                       bias=torch.randn(N, device=dev, dtype=torch.bfloat16)
                                       if use_bias else None,
                                       out_dtype=torch.bfloat16)
                ok = bool(torch.isfinite(out).all().item())
                res[key] = "OK" if ok else "NaN/Inf"
            except Exception as e:
                res[key] = f"FAIL: {type(e).__name__}: {str(e)[:110]}"
            print(f"  _scaled_mm {key:18s} → {res[key]}")
    return res


# ─────────────────────────── T3 ───────────────────────────
def t3_gemm(model: Path, dev, gpu_caps):
    h = hdr_of(model)
    shapes = Counter()
    for k, v in h.items():
        if k.endswith(".weight") and v["dtype"].startswith("F8") and len(v["shape"]) == 2:
            shapes[tuple(v["shape"])] += 1
    top = sorted(shapes.items(), key=lambda kv: -kv[0][0]*kv[0][1]*kv[1])[:4]
    ok = gpu_caps.get("tensorwise") == "OK"

    def q_naive(x):
        s = (x.abs().amax().float()/E4M3_MAX).clamp_min(1e-12).reshape(1)
        return (x.float()/s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn), s

    def q_lean(x):
        s = (x.abs().amax().float()/E4M3_MAX).clamp_min(1e-12).reshape(1)
        return (x*(1.0/s).to(x.dtype)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn), s

    rows = []
    for (N, K), cnt in top:
        for M in (4096, 16384):
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)*0.5
            w = torch.randn(N, K, device=dev, dtype=torch.bfloat16)*0.02
            s = (w.abs().amax().float()/E4M3_MAX).clamp_min(1e-12)
            w8 = (w.float()/s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
            sb, r = s.reshape(1), {"N": N, "K": K, "count": cnt, "M": M}
            r["bf16"] = bench(lambda: F.linear(x, w))
            r["wo"] = bench(lambda: F.linear(x, w8.to(torch.bfloat16)*s.to(torch.bfloat16)))
            if ok:
                x8, sa = q_lean(x)
                r["q_naive"] = bench(lambda: q_naive(x))
                r["q_lean"] = bench(lambda: q_lean(x))
                r["gemm"] = bench(lambda: torch._scaled_mm(
                    x8, w8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16))
                r["w8a8_naive"] = r["q_naive"] + r["gemm"]
                r["w8a8_lean"] = r["q_lean"] + r["gemm"]
                r["w8a8_shared"] = r["q_lean"]/3.0 + r["gemm"]   # ОЦЕНКА: q/k/v делят вход
            rows.append(r)
            print(f"  [{N}x{K}]x{cnt} M={M:5d} bf16={r['bf16']:.2f} wo={r['wo']:.2f} "
                  f"q_lean={r.get('q_lean',0):.2f} gemm={r.get('gemm',0):.2f} "
                  f"lean={r.get('w8a8_lean',0):.2f}")
            del x, w, w8, x8
            torch.cuda.empty_cache()

    out = {}
    for M in (4096, 16384):
        sel = [r for r in rows if r["M"] == M]
        t = {k: round(sum(r[k]*r["count"] for r in sel if k in r), 1)
             for k in ("bf16", "wo", "w8a8_naive", "w8a8_lean")}
        t["best_per_layer"] = round(sum(min(r.get("w8a8_lean", 1e9), r["bf16"])*r["count"]
                                          for r in sel), 1)
        t["shared_est"] = round(sum(min(r.get("w8a8_shared", 1e9), r["bf16"])*r["count"]
                                      for r in sel), 1)
        out[str(M)] = t
        print(f"  ── M={M}: {t}")
        print(f"     lean {t['bf16']/t['w8a8_lean']:.2f}x | "
              f"best-per-layer {t['bf16']/t['best_per_layer']:.2f}x | "
              f"shared(оценка) {t['bf16']/t['shared_est']:.2f}x")
    return {"rows": rows, "per_M": out, "fp8_linear_total": sum(shapes.values())}


# ─────────────────────────── T4 ───────────────────────────
def t4_damage(model: Path, dev, n=10, max_rows=1024):
    h = hdr_of(model)
    keys = [k for k, v in h.items()
            if k.endswith(".weight") and v["dtype"].startswith("F8") and len(v["shape"]) == 2]
    keys = keys[::max(1, len(keys) // n)][:n]
    agg = {k: [] for k in ("naked_cast", "double_bf16_fp8", "fp8_rowwise", "int8_rowwise")}
    zeroed = []
    with safe_open(str(model), framework="pt") as f:
        for k in keys:
            sc = None
            for t in W_SCALE:
                if k[:-7] + t in h:
                    sc = f.get_tensor(k[:-7] + t).to(dev).float(); break
            w8 = f.get_tensor(k).to(dev)
            ref = w8.float() * (sc if sc is not None else 1.0)
            ref = ref[:max_rows].contiguous()
            if ref.numel() == 0: continue

            naked = ref.to(torch.float8_e4m3fn).float()
            dbl = ref.to(torch.bfloat16).to(torch.float8_e4m3fn).to(torch.bfloat16).float()
            srow = (ref.abs().amax(dim=1, keepdim=True) / E4M3_MAX).clamp_min(1e-12)
            f8r = ((ref / srow).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float() * srow)
            si = (ref.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-12)
            i8 = ((ref / si).round().clamp(-127, 127) * si)

            for name, val in (("naked_cast", naked), ("double_bf16_fp8", dbl),
                              ("fp8_rowwise", f8r), ("int8_rowwise", i8)):
                agg[name].append(snr_db(ref, val))
            zeroed.append(((naked == 0) & (ref != 0)).float().mean().item() * 100)

    out = {k: round(statistics.mean(v), 2) for k, v in agg.items() if v}
    out["naked_zeroed_pct"] = round(statistics.mean(zeroed), 3) if zeroed else 0.0
    out["sampled"] = len(keys)
    print(f"  выборка {len(keys)} тензоров, SNR относительно файла (∞ = без потерь):")
    for k in ("naked_cast", "double_bf16_fp8", "fp8_rowwise", "int8_rowwise"):
        if k in out: print(f"    {k:18s} {out[k]:6.2f} dB")
    print(f"  >>> голое кастование ОБНУЛЯЕТ {out['naked_zeroed_pct']:.3f}% весов")
    return out


# ─────────────────────────── T5 ───────────────────────────
def t5_load(model: Path, repo: str, dev):
    from diffusers import Krea2Transformer2DModel
    from krea_generator import rename_krea2_raw_to_diffusers as rename

    h = hdr_of(model)
    need = sum(math.prod(v["shape"]) * BYTES.get(v["dtype"], 2)
               for k, v in h.items()
               if k != "__metadata__" and not k.endswith(W_SCALE + A_SCALE))
    import gc
    gc.collect(); torch.cuda.empty_cache()
    # прогреть FP8-кернелы ДО замера бюджета
    _a = torch.zeros(64, 64, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    _s = torch.ones(1, device=dev)
    torch._scaled_mm(_a, _a.t(), scale_a=_s, scale_b=_s, out_dtype=torch.bfloat16)
    del _a, _s; torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(dev)
    total = torch.cuda.get_device_properties(dev).total_memory / 1024**3
    mine = torch.cuda.memory_reserved(dev) / 1024**3
    print(f"  нужно {need/1024**3:.2f} GiB | свободно {free/1024**3:.2f} | "
          f"наш кэш {mine:.2f} | чужое {total - free/1024**3 - mine:.2f} GiB")
    assert need/1024**3 + 1.2 < free/1024**3, "реально не влезет"

    cfg = Krea2Transformer2DModel.load_config(repo, subfolder="transformer")
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    with torch.device("meta"):
        net = Krea2Transformer2DModel.from_config(cfg)
    exp = dict(net.state_dict())
    n_scaled = n_naked = n_plain = n_hook = 0
    changed = set()
    reshaped = 0

    with safe_open(str(model), framework="pt") as f:
        raw = list(f.keys())
        km = rename({k: k for k in raw})
        for key in exp:
            old = km.get(key)
            if old is None: continue
            t = f.get_tensor(old)
            want = tuple(exp[key].shape)
            if tuple(t.shape) != want:
                assert t.numel() == math.prod(want), \
                    f"{key}: {tuple(t.shape)} vs {want} — это НЕ reshape, стоп"
                t = t.reshape(want)
                reshaped += 1
            scale = None
            if key.endswith(".weight") and t.dtype in LOW:
                for s in W_SCALE:
                    if old[:-7] + s in raw:
                        sc = f.get_tensor(old[:-7] + s).float()
                        if sc.numel() == 1: scale = sc.reshape(())
                        elif sc.numel() == t.shape[0]: scale = sc.reshape(-1, 1)
                        elif tuple(sc.shape) == tuple(t.shape): scale = sc
                        else: raise AssertionError(f"{key}: форма скейла {tuple(sc.shape)}")
                        break
                n_scaled += scale is not None
                n_naked += scale is None
            else:
                n_plain += 1

            parent = net.get_submodule(key.rsplit(".", 1)[0]) if "." in key else net
            is_low = key.endswith(".weight") and t.dtype in LOW
            keep = is_low and isinstance(parent, torch.nn.Linear)   # ← ФИКС: тип, не bias

            if keep:
                _assign(net, key, t.to(dev))
                parent.register_buffer("_k2_scale", scale.to(dev) if scale is not None else None)
                if type(parent) is torch.nn.Linear:
                    def fwd(x, _m=parent):
                        dt = x.dtype
                        wq = _m.weight.to(dt)
                        if _m._k2_scale is not None:
                            wq = wq * _m._k2_scale.to(dt)
                        b = _m.bias
                        return F.linear(x, wq, b.to(dt) if b is not None else None)
                    parent.forward = fwd
                else:
                    n_hook += 1
                    parent._k2_stack = []
                    def pre(m, args):
                        m._k2_stack.append(m.weight.data)
                        wq = m.weight.data.to(args[0].dtype)
                        if m._k2_scale is not None: wq = wq * m._k2_scale.to(args[0].dtype)
                        m.weight.data = wq
                    def post(m, args, out): m.weight.data = m._k2_stack.pop()
                    parent.register_forward_pre_hook(pre)
                    parent.register_forward_hook(post)
            else:
                if is_low:
                    t = (t.float() * (scale if scale is not None else 1.0)).to(torch.bfloat16)
                    changed.add(key)
                _assign(net, key, t.to(dev))

        # bit-exact: коды в VRAM == коды на диске
        checked = 0
        live = dict(net.state_dict())
        lowk = [k for k in exp if k.endswith(".weight") and k in km
                and k not in changed and h[km[k]]["dtype"].startswith(("F8", "I8"))]
        for key in lowk[::max(1, len(lowk) // 12)][:12]:
            disk = f.get_tensor(km[key])
            assert torch.equal(live[key].detach().cpu().view(torch.uint8),
                               disk.view(torch.uint8)), f"{key}: веса изменены!"
            checked += 1

    load_s = time.perf_counter() - t0
    storage = sum(p.numel() * p.element_size() for p in net.parameters()) / 1024**3
    peak = torch.cuda.max_memory_allocated(dev) / 1024**3
    meta_left = [n for n, p in list(net.named_parameters()) + list(net.named_buffers())
                 if p.device.type == "meta"]
    print(f"  загрузка {load_s:.1f}s  storage={storage:.2f} GiB  peak VRAM={peak:.2f} GiB")
    print(f"  scaled={n_scaled} naked={n_naked} plain={n_plain} hook-fallback={n_hook}")
    print(f"  bit-exact проверено: {checked}   meta-остатки: {len(meta_left)}   reshape: {reshaped}")
    if meta_left: print(f"  [!] {meta_left[:6]}")
    assert not meta_left, "meta-тензоры без данных"

    # смоук: реальный форвард через установленный путь
    smoke = 0
    with torch.inference_mode():
        for name, m in net.named_modules():
            if isinstance(m, torch.nn.Linear) and m.weight.dtype in LOW:
                x = torch.randn(1, 256, m.in_features, device=dev, dtype=torch.bfloat16)
                y = m(x)
                assert torch.isfinite(y).all(), f"{name}: NaN/Inf"
                assert y.dtype == torch.bfloat16, f"{name}: dtype {y.dtype}"
                smoke += 1
                if smoke >= 24: break
    print(f"  форвард-смоук: {smoke} слоёв, все finite, dtype bf16")

    # W8A8 на РЕАЛЬНЫХ весах
    real = []
    with torch.inference_mode():
        for name, m in net.named_modules():
            if type(m) is torch.nn.Linear and m.weight.dtype in FP8 and m._k2_scale is not None:
                M = 4096
                x = torch.randn(1, M, m.in_features, device=dev, dtype=torch.bfloat16)
                ref = F.linear(x, m.weight.to(torch.bfloat16) * m._k2_scale.to(torch.bfloat16))
                sa = (x.abs().amax().float()/E4M3_MAX).clamp_min(1e-12).reshape(1)
                x8 = (x*(1.0/sa).to(x.dtype)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
                got = torch._scaled_mm(x8.view(M, -1), m.weight.t(), scale_a=sa,
                                       scale_b=m._k2_scale.reshape(1),
                                       out_dtype=torch.bfloat16).view(1, M, -1)
                rel = ((got-ref).float().norm()/ref.float().norm()).item()*100
                t_ref = bench(lambda: F.linear(x, m.weight.to(torch.bfloat16)*m._k2_scale.to(torch.bfloat16)))
                t_fp8 = bench(lambda: torch._scaled_mm(x8.view(M,-1), m.weight.t(), scale_a=sa,
                                                       scale_b=m._k2_scale.reshape(1),
                                                       out_dtype=torch.bfloat16))
                real.append({"layer": name, "N": m.out_features,
                             "rel_err_pct": round(rel, 2),
                             "bf16_ms": round(t_ref, 2), "fp8_ms": round(t_fp8, 2)})
                print(f"  {name[-42:]:42s} N={m.out_features:5d} err={rel:5.2f}% "
                      f"bf16={t_ref:.2f} fp8={t_fp8:.2f}")
                if len(real) >= 8: break

    # очистить тензоры W8A8-бенча до park/restore
    del x, ref, got, x8, sa
    del live                      # отпустить старые CUDA-тензоры
    torch.cuda.empty_cache()

    # park/restore: хранилище обязано остаться fp8
    tp = time.perf_counter(); net.to("cpu"); torch.cuda.synchronize()
    park_s = time.perf_counter() - tp
    torch.cuda.empty_cache()  # ОБЯЗАТЕЛЬНО до restore
    tr = time.perf_counter(); net.to(dev); torch.cuda.synchronize()
    rest_s = time.perf_counter() - tr
    dt_after = Counter(str(p.dtype) for p in net.parameters())
    print(f"  park→RAM {park_s:.1f}s, restore→GPU {rest_s:.1f}s, dtypes={dict(dt_after)}")
    assert "torch.float8_e4m3fn" in dt_after, "хранилище апкастнулось!"

    del net
    torch.cuda.empty_cache()
    return {"load_s": round(load_s, 1), "storage_gib": round(storage, 3),
            "peak_vram_gib": round(peak, 3), "scaled": n_scaled, "naked": n_naked,
            "plain": n_plain, "hook_fallback": n_hook, "bitexact": checked,
            "smoke_layers": smoke, "park_s": round(park_s, 2),
            "restore_s": round(rest_s, 2), "dtypes_after": dict(dt_after),
            "reshaped": reshaped, "w8a8_real": real}


def _assign(net, key, tensor):
    parts = key.split(".")
    m = net.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else net
    n = parts[-1]
    if isinstance(getattr(m, n, None), torch.nn.Parameter):
        setattr(m, n, torch.nn.Parameter(tensor, requires_grad=False))
    elif n in m._buffers:
        m.register_buffer(n, tensor)
    else:
        setattr(m, n, torch.nn.Parameter(tensor, requires_grad=False))


# ─────────────────────────── T6 ───────────────────────────
def t6_env(dev):
    import diffusers, transformers
    from diffusers import Krea2Transformer2DModel
    try:
        import torchao; ao = torchao.__version__
    except Exception:
        ao = None
    try:
        import triton; tr = triton.__version__
    except Exception:
        tr = None
    total, avail = ram_gb()
    sig = str(inspect.signature(Krea2Transformer2DModel.forward))
    print(f"  torch={torch.__version__} cuda={torch.version.cuda} "
          f"diffusers={diffusers.__version__} transformers={transformers.__version__}")
    print(f"  torchao={ao}  triton={tr}")
    print(f"  RAM {avail}/{total} GiB свободно")
    print(f"  forward{sig[:300]}")
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "diffusers": diffusers.__version__, "transformers": transformers.__version__,
            "torchao": ao, "triton": tr, "ram_total_gib": total,
            "ram_avail_gib": avail, "forward_signature": sig}


# ─────────────────────────── runner ───────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="S:/test/models/checkpoints/krea2_turbo_fp8_scaled.safetensors")
    ap.add_argument("--repo", default="S:/test/models/Krea-2-Turbo-Diffusers")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="S:/test/reports/krea2_hard_test.json")
    ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args()
    model, dev = Path(a.model), a.device
    assert model.exists(), model
    torch.cuda.init()
    R, fails = {}, []

    gates = [
        ("T0_facts",  lambda: t0_facts(model)),
        ("T6_env",    lambda: t6_env(dev)),
        ("T1_keymap", lambda: t1_keymap(model, a.repo)),
        ("T2_gpu",    lambda: t2_gpu(dev)),
        ("T3_gemm",   lambda: t3_gemm(model, dev, R.get("T2_gpu", {}))),
        ("T4_damage", lambda: t4_damage(model, dev)),
        ("T5_load",   lambda: t5_load(model, a.repo, dev)),
    ]
    for name, fn in gates:
        if name in a.skip:
            print(f"\n═══ {name} SKIP ═══"); continue
        print(f"\n═══ {name} ═══")
        try:
            R[name] = fn()
            print(f"  PASS")
        except Exception as e:
            R[name] = {"FAIL": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
            fails.append(name)
            print(f"  FAIL: {type(e).__name__}: {e}")

    print("\n═══ ВЕРДИКТ (по измеренным числам) ═══")
    d = R.get("T4_damage", {}); g = R.get("T2_gpu", {}); s = R.get("T3_gemm", {})
    k = R.get("T1_keymap", {})
    if k.get("fp8_without_bias", 0) > 0:
        print(f"  ● справка: {k['fp8_without_bias']} fp8-Linear без bias — проверка по типу модуля, не по bias (OK)")
    if d.get("naked_zeroed_pct", 0) > 0.5:
        print(f"  ● голой каст убивает {d['naked_zeroed_pct']}% весов; "
              f"naked={d.get('naked_cast')} dB против rowwise={d.get('fp8_rowwise')} dB")
    tot = s.get("totals_ms", {})
    if tot.get("fp8_w8a8"):
        print(f"  ● W8A8 на этой карте: {tot['bf16']/tot['fp8_w8a8']:.2f}x к BF16 "
              f"({g.get('tensorwise')}, rowwise={g.get('rowwise')})")
    if R.get("T5_load", {}).get("bitexact"):
        print(f"  ● фикс-загрузка бит-в-бит: {R['T5_load']['bitexact']} тензоров, "
              f"storage {R['T5_load']['storage_gib']} GiB")
    print(f"  провалов: {fails or 'нет'}")

    p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(R, ensure_ascii=False, indent=2), "utf-8")
    print(f"\n[OK] {p}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()