r"""Krea2 single-file: хранение как в файле, счёт W8A8 tensorwise.
Ноль реквантизации, ноль файлов на диск, ноль новых пакетов.

QUALITY FIX (возврат к поведению до 0bd3bbe):
  * SENSITIVE-слои (img_in/txt_in/time_embed/time_mod_proj/final_layer/text_fusion)
    деквантятся в BF16 при загрузке и считаются обычным nn.Linear.
    Именно их защищал старый enable_layerwise_casting(skip_modules_pattern=...).
  * Деквант всегда в FP32 с последующим кастом — как старый convert_krea2_fp8_to_bf16.
OPT:
  * Per-channel scaled Linear деквантится ОДИН раз при загрузке (был деквант каждый forward).
  * Per-row скейлы активаций только на sm90 (Hopper). На Ada rowwise _scaled_mm
    не поддерживается и может вешать GPU — гейт по capability, без probe на sm89.
"""
from __future__ import annotations
import json, math, re, struct
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open

FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
LOW = FP8 + (torch.int8,)
W_SCALE = (".weight_scale", ".scale_weight")
A_SCALE = (".input_scale", ".scale_input", ".activation_scale")
BYTES = {"F64":8,"F32":4,"F16":2,"BF16":2,"I64":8,"I32":4,"I16":2,"I8":1,"U8":1,
         "BOOL":1,"F8_E4M3":1,"F8_E5M2":1}
MAX8 = 448.0
_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "model.")

# Слои из старого skip_modules_pattern. norm/scale_shift — не Linear, им патч не грозит.
SENSITIVE = ("img_in.", "txt_in.", "time_embed.", "time_mod_proj.",
             "final_layer.", "text_fusion.")

def _norm(k: str) -> str:
    for p in _PREFIXES:
        if k.startswith(p):
            return k[len(p):]
    return k

def rename_krea2_raw_to_diffusers(sd: dict) -> dict:
    top = {"first.":"img_in.", "tmlp.0.":"time_embed.linear_1.",
           "tmlp.2.":"time_embed.linear_2.", "tproj.1.":"time_mod_proj.",
           "txtmlp.0.":"txt_in.norm.", "txtmlp.1.":"txt_in.linear_1.",
           "txtmlp.3.":"txt_in.linear_2.", "last.linear.":"final_layer.linear.",
           "last.norm.":"final_layer.norm.",
           "last.modulation.lin":"final_layer.scale_shift_table",
           "txtfusion.":"text_fusion."}
    out = {}
    for k, v in sd.items():
        nk = _norm(k)
        for a, b in top.items():
            if nk.startswith(a):
                nk = b + nk[len(a):]; break
        nk = re.sub(r"^blocks\.(\d+)\.", r"transformer_blocks.\1.", nk)
        nk = (nk.replace(".attn.wq.", ".attn.to_q.").replace(".attn.wk.", ".attn.to_k.")
                .replace(".attn.wv.", ".attn.to_v.").replace(".attn.wo.", ".attn.to_out.0.")
                .replace(".attn.gate.", ".attn.to_gate.")
                .replace(".attn.qknorm.qnorm.scale", ".attn.norm_q.weight")
                .replace(".attn.qknorm.knorm.scale", ".attn.norm_k.weight")
                .replace(".mlp.gate.", ".ff.gate.").replace(".mlp.up.", ".ff.up.")
                .replace(".mlp.down.", ".ff.down.")
                .replace(".prenorm.scale", ".norm1.weight")
                .replace(".postnorm.scale", ".norm2.weight")
                .replace(".mod.lin", ".scale_shift_table")
                .replace("txt_in.norm.scale", "txt_in.norm.weight")
                .replace("final_layer.norm.scale", "final_layer.norm.weight"))
        out[nk] = v
    return out

def _header(p: Path) -> dict:
    with p.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))

def _assign(net, key, t):
    parts = key.split(".")
    m = net.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else net
    n = parts[-1]
    if isinstance(getattr(m, n, None), torch.nn.Parameter):
        setattr(m, n, torch.nn.Parameter(t, requires_grad=False))
    elif n in m._buffers:
        m.register_buffer(n, t)
    else:
        setattr(m, n, torch.nn.Parameter(t, requires_grad=False))
    return m

def _probe_rowwise(dev: str) -> bool:
    # Rowwise _scaled_mm — Hopper-only. На sm89/sm120 НЕ пробуем даже раз:
    # на SM89 такой вызов способен подвесить GPU (torch 2.11), а не бросить исключение.
    if torch.cuda.get_device_capability(dev)[0] != 9:
        return False
    try:
        a = torch.randn(64, 64, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        sa = torch.ones(64, 1, device=dev)
        sb = torch.ones(1, 1, device=dev)
        torch._scaled_mm(a, a.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        return True
    except Exception:
        return False

def _install(m, scale, w8a8, rowwise=False):
    m.register_buffer("_k2_scale", scale)
    m._k2_w8a8 = bool(w8a8) and scale is not None and scale.numel() == 1
    m._k2_rows = bool(rowwise)
    def fwd(x):
        w, sc = m.weight, m._k2_scale
        dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        if m._k2_w8a8 and w.dtype == torch.float8_e4m3fn and x.is_cuda:
            try:
                x2 = x.reshape(-1, w.shape[1])
                if not x2.is_contiguous(): x2 = x2.contiguous()
                if m._k2_rows:
                    # per-row: выброс одного токена не плющит весь тензор (только sm90)
                    sa = (x2.abs().amax(dim=1, keepdim=True).float()
                          * (1.01 / MAX8)).clamp_min(1e-12)          # [N,1]
                    x8 = x2.mul(sa.reciprocal().to(dt)).to(torch.float8_e4m3fn)
                    sb = sc.reshape(1, 1)
                else:
                    # tensorwise: aminmax — один проход; 1% запас заменяет clamp
                    mn, mx = x2.aminmax()
                    amax = torch.maximum(mn.abs(), mx.abs()).float()
                    sa = (amax * (1.01 / MAX8)).clamp_min(1e-12).reshape(1)
                    x8 = x2.mul((1.0 / sa).to(dt)).to(torch.float8_e4m3fn)
                    sb = sc.reshape(1)
                y = torch._scaled_mm(x8, w.t(), scale_a=sa, scale_b=sb,
                                     out_dtype=dt).reshape(*x.shape[:-1], w.shape[0])
                return y if m.bias is None else y + m.bias.to(dt)
            except Exception as e:
                m._k2_w8a8 = False
                m._k2_w8a8_err = f"{type(e).__name__}: {e}"
                if not getattr(m, "_k2_err_logged", False):
                    m._k2_err_logged = True
                    print(f"[w8a8 FAIL] {type(e).__name__}: {e}")
        # FIX точности: умножаем в FP32, потом каст — как старый конвертер.
        # Было w.to(dt) * sc.to(dt): скейл округлялся в bf16 → до 0.4% ошибки на слой.
        wq = (w.float() * sc).to(dt) if sc is not None else w.to(dt)
        b = m.bias
        return F.linear(x, wq, b.to(dt) if b is not None else None)
    m.forward = fwd

def _mv(o, d):
    if torch.is_tensor(o): return o.to(d, non_blocking=True)
    if isinstance(o, (list, tuple)): return type(o)(_mv(v, d) for v in o)
    if isinstance(o, dict): return {k: _mv(v, d) for k, v in o.items()}
    return o

def _tag(m):
    p = next(m.parameters(recurse=True), None)
    if p is None: return
    m._k2_device = p.device
    m.register_forward_pre_hook(
        lambda mod, a, k: (_mv(a, mod._k2_device), _mv(k, mod._k2_device)),
        with_kwargs=True)

def restore_devices(net):
    for m in net.modules():
        d = getattr(m, "_k2_device", None)
        if d is not None: m.to(d)

def load_krea2_native(model_path, cfg, dev0="cuda:0", dev1="cuda:1",
                      w8a8=True, blocks_on_gpu1=0, verify=12):
    from diffusers import Krea2Transformer2DModel
    p = Path(model_path)
    hdr = _header(p)
    need = sum(math.prod(v["shape"]) * BYTES.get(v["dtype"], 2)
               for k, v in hdr.items()
               if k != "__metadata__" and not k.endswith(W_SCALE + A_SCALE))
    free, _ = torch.cuda.mem_get_info(dev0)
    if need + 0.3 * 1024**3 > free:
        raise RuntimeError(f"веса {need/1024**3:.2f} GiB > свободных {free/1024**3:.2f}")
    # прогрев FP8-кернелов ДО замера/загрузки
    a = torch.zeros(64, 64, device=dev0, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    s = torch.ones(1, device=dev0)
    torch._scaled_mm(a, a.t(), scale_a=s, scale_b=s, out_dtype=torch.bfloat16)
    del a, s; torch.cuda.empty_cache()
    rows_ok = {d: _probe_rowwise(d) for d in {dev0, dev1}}
    with torch.device("meta"):
        net = Krea2Transformer2DModel.from_config(cfg)
    exp = dict(net.state_dict())
    cut = len(net.transformer_blocks) - max(0, int(blocks_on_gpu1))
    def dev_of(k):
        m = re.match(r"transformer_blocks\.(\d+)\.", k)
        return dev1 if (m and int(m.group(1)) >= cut) else dev0
    rep = {"scaled":0, "naked":0, "plain":0, "reshaped":0, "w8a8":0, "bitexact":0,
           "sensitive":0, "deq":0}
    changed = set()
    with safe_open(str(p), framework="pt") as f:
        raw = list(f.keys())
        km = rename_krea2_raw_to_diffusers({k: k for k in raw})
        missing = [k for k in exp if k not in km]
        if missing:
            raise RuntimeError(f"нет {len(missing)}/{len(exp)} ключей; первые: {missing[:8]}")
        for key in exp:
            old = km[key]
            t = f.get_tensor(old)
            want = tuple(exp[key].shape)
            if tuple(t.shape) != want:
                assert t.numel() == math.prod(want), f"{key}: {t.shape} vs {want}"
                t = t.reshape(want); rep["reshaped"] += 1
            scale = None
            is_low = key.endswith(".weight") and t.dtype in LOW
            if is_low:
                for sfx in W_SCALE:
                    if old[:-7] + sfx in raw:
                        sc = f.get_tensor(old[:-7] + sfx).float()
                        if sc.numel() == 1: scale = sc.reshape(())
                        elif sc.numel() == t.shape[0]: scale = sc.reshape(-1, 1)
                        elif tuple(sc.shape) == tuple(t.shape): scale = sc
                        else: raise RuntimeError(f"{key}: форма скейла {tuple(sc.shape)}")
                        break
                rep["scaled" if scale is not None else "naked"] += 1
            else:
                rep["plain"] += 1
            d = dev_of(key)
            parent = net.get_submodule(key.rsplit(".", 1)[0]) if "." in key else net
            sensitive = key.startswith(SENSITIVE)
            if is_low and type(parent) is torch.nn.Linear and not sensitive:
                if scale is not None and scale.numel() == 1 and w8a8:
                    # быстрый путь: FP8 storage + W8A8 scaled_mm
                    _assign(net, key, t.to(d))
                    _install(parent, scale.to(d), True, rows_ok.get(str(d), False))
                    rep["w8a8"] += 1
                elif scale is not None:
                    # OPT: per-channel (или w8a8=false) — деквант ОДИН раз, FP32-математика.
                    # Раньше per-channel падал в fallback и деквантился КАЖДЫЙ forward.
                    t = (t.float() * scale).to(torch.bfloat16)
                    _assign(net, key, t.to(d))
                    changed.add(key); rep["deq"] += 1
                else:
                    # naked fp8 без скейла — совместимость со старым конвертером
                    _assign(net, key, t.to(d))
                    _install(parent, None, False)
            else:
                if is_low:
                    # FIX: чувствительные слои — BF16 навсегда, обычный nn.Linear.
                    t = (t.float() * (scale if scale is not None else 1.0)).to(torch.bfloat16)
                    changed.add(key)
                    if sensitive: rep["sensitive"] += 1
                _assign(net, key, t.to(d))
        lowk = [k for k in exp if k.endswith(".weight") and k in km and k not in changed
                and hdr[km[k]]["dtype"].startswith(("F8", "I8"))]
        for key in lowk[::max(1, len(lowk) // verify)][:verify]:
            disk = f.get_tensor(km[key])
            live = net.state_dict()[key].detach().cpu()
            assert torch.equal(live.view(torch.uint8), disk.view(torch.uint8)), \
                f"{key}: веса изменены при загрузке"
            rep["bitexact"] += 1
    # нормы/биасы/таблицы в F32 → compute dtype (биасы sensitive-слоёв тоже сюда попадают)
    n_cast = 0
    for m in net.modules():
        for nm, p in list(m.named_parameters(recurse=False)):
            if p.dtype in (torch.float32, torch.float16, torch.float64):
                p.data = p.data.to(torch.bfloat16)
                n_cast += 1
    rep["cast_to_bf16"] = n_cast
    left = [n for n, t in list(net.named_parameters()) + list(net.named_buffers())
            if t.device.type == "meta"]
    assert not left, f"meta без данных: {left[:5]}"
    for blk in net.transformer_blocks: _tag(blk)
    for name, child in net.named_children():
        if name != "transformer_blocks": _tag(child)
    net.eval().requires_grad_(False)
    rep["storage_gib"] = round(sum(q.numel() * q.element_size()
                                   for q in net.parameters()) / 1024**3, 3)
    print(f"[krea2-native] {rep} | блоков на {dev1}: {len(net.transformer_blocks) - cut} | "
          f"rowwise: {rows_ok}")
    return net, rep

def w8a8_report(net):
    mods = [(n, m) for n, m in net.named_modules() if hasattr(m, "_k2_w8a8")]
    errs = [(n, m._k2_w8a8_err) for n, m in mods if getattr(m, "_k2_w8a8_err", None)]
    return {"installed": len(mods),
            "alive": sum(bool(getattr(m, "_k2_w8a8", False)) for _, m in mods),
            "fallen": len(errs),
            "mode": "rowwise" if any(getattr(m, "_k2_rows", False) for _, m in mods)
                    else "tensorwise",
            "first_err": errs[0] if errs else None}