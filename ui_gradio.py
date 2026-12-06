#!/usr/bin/env python3
r"""
ui_gradio.py — ОПЦИОНАЛЬНАЯ web-обёртка. Дополнение, не замена.
Контракт:
  • Единственный файл. Существующие файлы НЕ меняются.
  • Логика (скан с дедупом, папка конфигов, генераторы, probe) ИМПОРТИРУЕТСЯ.
  • Параметры только в памяти; конфиги/история не пишутся. probe — save=False.
  • Откат = удалить этот файл. Консоль (run.bat) не тронута.
Запуск:  .venv\Scripts\python.exe ui_gradio.py   → http://127.0.0.1:7861
Совместимо с gradio 4.40.x. Светлая тема «Butter Foundry».
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import random
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ["NO_PROXY"] = os.environ.get("NO_PROXY", "") + ",localhost,127.0.0.1"
os.environ["no_proxy"] = os.environ["NO_PROXY"]

# ── Шим 1: HfFolder удалён из huggingface_hub >= 1.0, gradio 4.x его ждёт ──────
try:
    import huggingface_hub as _hf
    if not hasattr(_hf, "HfFolder"):
        class _HfFolder:
            @staticmethod
            def get_token():
                try:
                    return _hf.get_token()
                except Exception:
                    return None
            @staticmethod
            def save_token(token):
                _hf.login(token=token)
            @staticmethod
            def delete_token():
                try:
                    _hf.logout()
                except Exception:
                    pass
        _hf.HfFolder = _HfFolder
except Exception:
    pass

try:
    import gradio as gr
except ImportError as e:
    print(f"[UI] Не удалось импортировать gradio: {e}")
    print(r"  Установка: .venv\Scripts\pip install gradio==4.40.0")
    sys.exit(1)

# ── Шим 2: gradio_client 1.2 не понимает булевы JSON-схемы (pydantic 2.14) ─────
try:
    import gradio_client.utils as _gcu
    _orig_js = _gcu._json_schema_to_python_type
    def _js_fixed(schema, defs=None):
        if isinstance(schema, bool):
            return "Any"
        return _orig_js(schema, defs)
    _gcu._json_schema_to_python_type = _js_fixed
except Exception:
    pass

# ── Твоя логика: импортируем, не переписываем ──────────────────────────────────
import torch
import config_loader
from app_config import AppConfig
from flux2_generator import Flux2Generator
from krea_generator import KreaGenerator
from main_menu import scan_models_for_menu            # дедуп живёт ВНУТРИ
from monitor import SystemMonitor
from model_test import (probe_one, probe_batch, gpu_test, _list_safetensors,
                        estimate_bf16_gb, LOADER_MAP)

CONFIGS_DIR = Path(getattr(config_loader, "CONFIGS_DIR", ROOT / "configs"))
HISTORY_FILE = ROOT / ".model_history.json"

DEFAULTS = {
    "flux2": dict(w=832, h=1216, steps=28, cfg=3.5, neg=True),
    "krea2": dict(w=1024, h=1024, steps=8, cfg=0.0, neg=False),
}
PRESETS = {
    "flux2": ["832×1216", "1216×832", "1024×1024", "1024×1536", "1536×1024"],
    "krea2": ["1024×1024", "1024×1536", "1536×1024", "832×1216"],
}
ANSI = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def strip_ansi(s: str) -> str:
    return ANSI.sub("", s)


def tail(s: str, n: int = 42) -> str:
    lines = [ln for ln in strip_ansi(s).replace("\r", "\n").split("\n") if ln.strip()]
    return "\n".join(lines[-n:])


def _default_models_dir() -> str:
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return str(data[0])
    except Exception:
        pass
    return str(ROOT / "models")


def list_models(folder: str, mtype: str):
    try:
        found = scan_models_for_menu(folder)
    except Exception as e:
        return [], f"scan error: {e}"
    names = [it[0].name for it in found if len(it) >= 2 and it[1] == mtype]
    return names, f"{len(names)} моделей ({mtype})"


def list_configs(mtype: str):
    prefix = "flux2" if mtype == "flux2" else "krea"
    if not CONFIGS_DIR.is_dir():
        return []
    return sorted(c.name for c in CONFIGS_DIR.glob(f"*{prefix}*.json")
                  if "_presets" not in c.name)


def load_config_into_ui(cfg_name: str, mtype: str):
    d = DEFAULTS[mtype]
    base = dict(prompt="", negative_prompt="", width=d["w"], height=d["h"],
                num_steps=d["steps"], guidance_scale=d["cfg"], seed=-1)
    if cfg_name:
        try:
            g = json.loads((CONFIGS_DIR / cfg_name).read_text(encoding="utf-8")).get("generation", {})
            base.update({k: g[k] for k in base if k in g})
            if base.get("seed") is None:
                base["seed"] = -1
        except Exception:
            pass
    return (base["prompt"], base["negative_prompt"], base["width"], base["height"],
            base["num_steps"], base["guidance_scale"], base["seed"])


def badge(text, kind="cyan"):
    return f'<span class="ff-badge {kind}">{text}</span>'


def preflight_html(folder: str, model_name: str, mtype: str) -> str:
    if not model_name:
        return '<div class="ff-card ff-tight"><div class="ff-card-t">PRE-FLIGHT</div><div class="ff-dim">Выбери модель — покажу вердикт.</div></div>'
    try:
        found = scan_models_for_menu(folder)
        entry = next((it[2] for it in found if it[0].name == model_name), None)
    except Exception:
        entry = None
    if not entry:
        return '<div class="ff-card ff-tight"><div class="ff-card-t">PRE-FLIGHT</div><div class="ff-dim">Нет данных probe.</div></div>'
    mt = entry.get("model_type", mtype)
    quant = entry.get("quantization") or "no quant"
    disk = entry.get("disk_gb", 0.0)
    bf16 = estimate_bf16_gb(entry)
    fits = bf16 <= 15.9
    verdict = badge("FITS 16 GB", "ok") if fits else badge("NEEDS FP8 / 2 GPU", "warn")
    loader = LOADER_MAP.get(mt, {}).get("loader", "—")
    qkind = "green" if quant == "fp8" else ("violet" if quant in ("nf4", "int8") else "dim")
    return f"""
    <div class="ff-card ff-tight">
      <div class="ff-card-t">PRE-FLIGHT VERDICT</div>
      <div class="ff-name" title="{model_name}">{model_name}</div>
      <div class="ff-badges">{badge(mt, 'cyan')} {badge(quant, qkind)} {badge(f'{disk:.1f} GB', 'dim')} {verdict}</div>
      <div class="ff-kv"><span>BF16 estimate</span><b class="{'ok' if fits else 'warn'}">≈ {bf16:.1f} GB</b></div>
      <details class="ff-det"><summary>Loader</summary><div class="ff-mono">{loader}</div></details>
    </div>"""


def recipe_html(w, h, steps, cfg, seed, batch, mtype) -> str:
    mp = (int(w) * int(h)) / 1e6
    cost = int(steps) * mp * max(int(batch), 1)
    seed_txt = "random" if int(seed) == -1 else str(int(seed))
    accent = "cyan" if mtype == "flux2" else "magenta"
    return f"""
    <div class="ff-card ff-tight">
      <div class="ff-card-t">LIVE RECIPE</div>
      <div class="ff-badges">
        {badge(f'{int(w)}×{int(h)}', accent)} {badge(f'{mp:.2f} MP', 'dim')}
        {badge(f'{int(steps)} steps', 'green')} {badge(f'CFG {float(cfg):g}', 'amber')}
        {badge(f'seed {seed_txt}', 'violet')} {badge(f'×{int(batch)}', 'cyan')}
      </div>
      <div class="ff-kv"><span>Стоимость</span><b>{cost:.1f} MP·steps</b></div>
      <div class="ff-meter"><div class="ff-meter-fill" style="width:{min(100, cost / 1.2):.0f}%"></div></div>
    </div>"""


def vram_html() -> str:
    if not torch.cuda.is_available():
        return '<div class="ff-card ff-tight"><div class="ff-card-t">VRAM</div><div class="ff-dim">CUDA недоступна.</div></div>'
    rows = []
    for i in range(torch.cuda.device_count()):
        m = SystemMonitor(f"cuda:{i}")
        gpu = m.get_gpu_info()
        v = m.get_vram_info()
        pct = v["usage_percent"]
        kind = "ok" if pct < 70 else ("warn" if pct < 90 else "danger")
        rows.append(f"""
        <div class="ff-gpu">
          <div class="ff-gpu-h"><span>GPU {i} · {gpu['name']}</span><b class="{kind}">{v['allocated_gb']:.2f} / {v['total_gb']:.1f} GB</b></div>
          <div class="ff-bar"><div class="ff-bar-fill {kind}" style="width:{min(100, pct):.0f}%"></div></div>
        </div>""")
    return f'<div class="ff-card ff-tight"><div class="ff-card-t">VRAM · BLACKWELL</div><div class="ff-vram-row">{"".join(rows)}</div></div>'


def gallery_paths(out_dir: Path, limit: int = 12):
    if not out_dir.exists():
        return []
    imgs = [p for p in out_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    imgs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(p) for p in imgs[:limit]]


def term_html(text: str, title: str = "CONSOLE") -> str:
    body = tail(text) or "—"
    return f'<div class="ff-card ff-tight"><div class="ff-card-t">{title}</div><pre class="ff-term">{body}</pre></div>'


def generate(mtype, folder, model_name, cfg_name, prompt, neg, w, h, steps, cfg_s, seed, batch):
    if not model_name:
        yield gr.update(), gr.update(), term_html("Выбери модель (🔄).", "ERROR"), vram_html(), gr.update()
        return
    if not cfg_name:
        yield gr.update(), gr.update(), term_html("Нет конфига. Запусти консоль один раз — она создаст configs.", "ERROR"), vram_html(), gr.update()
        return
    model_path = Path(folder) / model_name
    if not model_path.exists():
        yield gr.update(), gr.update(), term_html(f"Файл не найден: {model_path}", "ERROR"), vram_html(), gr.update()
        return

    yield (gr.update(), gr.update(),
           '<div class="ff-card ff-tight"><div class="ff-card-t">GENERATING</div><div class="ff-run"><span class="ff-spin"></span> Загрузка модели и генерация… очередь сериализована (1 за раз).</div></div>',
           vram_html(), gr.update())

    app_config = AppConfig(str(CONFIGS_DIR / cfg_name))
    app_config.raw_config["model"]["models_dir"] = str(model_path.parent)
    app_config.raw_config["model"]["model_filename"] = model_path.name
    sd = None if int(seed) == -1 else int(seed)
    app_config.raw_config["generation"].update(
        prompt=prompt, negative_prompt=neg, width=int(w), height=int(h),
        num_steps=int(steps), guidance_scale=float(cfg_s), seed=sd)

    out_dir = Path(app_config.raw_config.get("output", {}).get("output_dir", ROOT / "output"))
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    t0 = time.time()

    cls = Flux2Generator if mtype == "flux2" else KreaGenerator
    gen = None
    buf = io.StringIO()
    err = None
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            gen = cls(app_config)
            gen.generate(prompt=prompt, negative_prompt=neg, width=int(w), height=int(h),
                         num_steps=int(steps), guidance_scale=float(cfg_s),
                         num_images=int(batch), seed=sd,
                         model_name="FLUX 2" if mtype == "flux2" else "KREA2 TURBO")
    except Exception as e:
        err = f"{e}\n{traceback.format_exc()}"
    finally:
        if gen is not None:
            try:
                gen.unload()
            except Exception:
                pass

    dt = time.time() - t0
    if err:
        yield gr.update(), gr.update(), term_html(buf.getvalue() + "\n" + err, "ERROR"), vram_html(), gr.update()
        return

    new = [p for p in out_dir.rglob("*")
           if p.is_file() and p.stat().st_mtime >= t0
           and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")] if out_dir.exists() else []
    log = buf.getvalue() + f"\n[OK] {len(new)} image(s) за {dt:.1f}s → {out_dir}"
    if not new:
        yield gr.update(), gallery_paths(out_dir), term_html(log, "DONE · но новых файлов нет"), vram_html(), gr.update()
        return
    newest = max(new, key=lambda p: p.stat().st_mtime)
    yield (gr.update(value=str(newest), visible=True), gallery_paths(out_dir),
           term_html(log, f"DONE · {dt:.1f}s"), vram_html(), gr.update(visible=False))


# ── Диагностика ───────────────────────────────────────────────────────────────
def diag_files(folder):
    try:
        files = _list_safetensors(Path(folder))
        return gr.update(choices=[f.name for f in files], value=(files[0].name if files else None)), f"{len(files)} файлов"
    except Exception as e:
        return gr.update(choices=[], value=None), str(e)


def diag_probe(folder, name):
    if not name:
        return term_html("Выбери файл.", "PROBE"), ""
    p = Path(folder) / name
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            entry = probe_one(p)
        verdict = preflight_html(folder, name, entry.get("model_type", ""))
        return term_html(buf.getvalue(), "PROBE"), verdict
    except Exception as e:
        return term_html(f"{e}\n{traceback.format_exc()}", "ERROR"), ""


def diag_gpu():
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            res = gpu_test()
        cards = []
        for dev, r in res.items():
            chips = " ".join(badge(tag, "ok" if val == "OK" else "danger")
                             for tag, val in r.get("scaled_mm", {}).items())
            cards.append(f'<div class="ff-gpu"><div class="ff-gpu-h"><span>{dev} · {r.get("gpu","")}</span><b>{r.get("cap","")}</b></div><div class="ff-badges">{chips}</div></div>')
        html = f'<div class="ff-card ff-tight"><div class="ff-card-t">GPU FP8 · scaled_mm</div>{"".join(cards)}</div>'
        return term_html(buf.getvalue(), "GPU TEST"), html
    except Exception as e:
        return term_html(f"{e}\n{traceback.format_exc()}", "ERROR"), ""


def diag_batch(folder):
    buf = io.StringIO()
    try:
        files = _list_safetensors(Path(folder))
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            report = probe_batch(files, save=False)   # НЕ пишем probe_report.json
        rows = []
        for e in report.get("files", []):
            mt = e.get("model_type", "unknown")
            q = e.get("quantization") or "-"
            rows.append(f'<tr><td>{e.get("name","")}</td><td>{e.get("disk_gb",0):.2f}</td><td>{badge(mt,"cyan")}</td><td>{badge(q,"green" if q=="fp8" else "dim")}</td></tr>')
        html = f'<div class="ff-card ff-tight"><div class="ff-card-t">BATCH · {len(rows)} файлов</div><table class="ff-table"><tr><th>Файл</th><th>GB</th><th>Тип</th><th>Quant</th></tr>{"".join(rows)}</table></div>'
        return term_html(buf.getvalue(), "BATCH"), html
    except Exception as e:
        return term_html(f"{e}\n{traceback.format_exc()}", "ERROR"), ""


CSS = """
:root, .gradio-container, .dark {
  color-scheme: light;
  --bg0:#f3f1ec; --bg1:#eceae3; --surface:#ffffff; --surface2:#faf9f6;
  --line:#e7e2d9; --line2:#d6d0c4;
  --txt:#1c1917; --dim:#57534e; --mute:#78716c;
  --cyan:#0891b2; --blue:#2563eb; --green:#16a34a; --acid:#65a30d;
  --amber:#d97706; --magenta:#c026d3; --violet:#7c3aed; --red:#dc2626;
  --ok:#16a34a; --warn:#d97706; --danger:#dc2626; --info:#0284c7;
  --butter:#f5c542; --cream:#fff7e0;
}
html, body, gradio-app, .gradio-container { background:#f3f1ec !important; }
.gradio-container {
  max-width:1500px !important; margin:0 auto !important; padding-top:10px !important;
  font-family:"Segoe UI", system-ui, -apple-system, sans-serif !important;
  font-size:15px !important; color:#1c1917 !important;
}
.gradio-container .prose, .gradio-container .html-container, .gradio-container .block { color:#1c1917 !important; }
/* ── масляный баннер ── */
.ff-banner { position:relative; overflow:hidden; display:flex; align-items:center; gap:18px;
  padding:16px 22px; border-radius:18px; border:1px solid #f0d9a0;
  background:linear-gradient(120deg,#fff7e0,#fdeeb8 45%,#fff3d6 80%,#fff7e0);
  box-shadow:0 2px 10px rgba(217,119,6,.12), inset 0 1px 0 #fffdf5; }
.ff-banner::after { content:""; position:absolute; top:-60%; left:-30%; width:34%; height:220%;
  background:linear-gradient(100deg,transparent,rgba(255,255,255,.55),transparent);
  transform:rotate(12deg); animation:ff-shine 7s ease-in-out infinite; pointer-events:none; }
@keyframes ff-shine { 0%,55%{left:-40%;} 85%,100%{left:130%;} }
.ff-butter { font-size:44px; line-height:1; filter:drop-shadow(0 3px 6px rgba(217,119,6,.35)); }
.ff-banner-txt { flex:1; min-width:0; }
.ff-title { font-size:25px; font-weight:900; letter-spacing:.01em; color:#1c1917; line-height:1.1; }
.ff-title em { font-style:normal; background:linear-gradient(90deg,#d97706,#65a30d 55%,#0891b2);
  -webkit-background-clip:text; background-clip:text; color:transparent; }
.ff-sub { color:#57534e; font-size:12.5px; margin-top:4px; letter-spacing:.04em; }
.ff-chips { display:flex; gap:6px; flex-wrap:wrap; justify-content:flex-end; }
@media (prefers-reduced-motion: reduce){ .ff-banner::after{animation:none;} .ff-empty-ic{animation:none;} }
/* ── бейджи ── */
.ff-badge { display:inline-block; padding:3px 10px; border-radius:999px; font-size:12px;
  font-weight:700; letter-spacing:.04em; border:1px solid var(--line2); background:var(--surface2); color:#1c1917; }
.ff-badge.cyan{color:#0e7490;border-color:#a5f3fc;background:#ecfeff;}
.ff-badge.green{color:#3f6212;border-color:#d9f99d;background:#f7fee7;}
.ff-badge.amber{color:#92400e;border-color:#fde68a;background:#fffbeb;}
.ff-badge.magenta{color:#a21caf;border-color:#f5d0fe;background:#fdf4ff;}
.ff-badge.violet{color:#6d28d9;border-color:#ddd6fe;background:#f5f3ff;}
.ff-badge.ok{color:#166534;border-color:#bbf7d0;background:#f0fdf4;}
.ff-badge.warn{color:#92400e;border-color:#fde68a;background:#fffbeb;}
.ff-badge.danger{color:#991b1b;border-color:#fecaca;background:#fef2f2;}
.ff-badge.dim{color:#57534e;}
/* ── карточки ── */
.ff-card { background:#ffffff !important; border:1px solid var(--line); border-radius:12px;
  padding:12px 14px; margin:0 0 8px; box-shadow:0 1px 4px rgba(28,25,23,.06); color:#1c1917 !important; }
.ff-card.ff-tight { padding:10px 12px; }
.ff-card-t { font-size:11px; font-weight:800; letter-spacing:.16em; color:#0e7490; margin-bottom:8px; }
.ff-name { font-size:14.5px; font-weight:700; margin-bottom:8px; color:#1c1917;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ff-badges { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:8px; }
.ff-kv { display:flex; justify-content:space-between; gap:12px; padding:4px 0; border-top:1px dashed var(--line); font-size:13.5px; color:#1c1917; }
.ff-kv span { color:#57534e; }
.ff-kv b { color:#1c1917; }
.ff-kv b.ok{color:#166534;} .ff-kv b.warn{color:#92400e;}
.ff-mono { font-family:"Cascadia Code","Consolas",monospace; font-size:12px; color:#44403c; }
.ff-dim { color:#57534e; font-size:13.5px; }
.ff-det summary { cursor:pointer; color:#0e7490; font-size:12.5px; font-weight:700; padding:4px 0; }
.ff-det[open] summary { margin-bottom:4px; }
.ff-meter { height:7px; border-radius:5px; background:var(--bg1); overflow:hidden; margin-top:6px; }
.ff-meter-fill { height:100%; background:linear-gradient(90deg,#0891b2,#65a30d,#d97706); }
.ff-vram-row { display:flex; gap:18px; }
.ff-gpu { flex:1; min-width:0; }
.ff-gpu-h { display:flex; justify-content:space-between; font-size:13px; margin-bottom:5px; color:#1c1917; }
.ff-gpu-h span { color:#57534e; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ff-gpu-h b.ok{color:#166534;} .ff-gpu-h b.warn{color:#92400e;} .ff-gpu-h b.danger{color:#991b1b;}
.ff-bar { height:10px; border-radius:6px; background:var(--bg1); overflow:hidden; border:1px solid var(--line); }
.ff-bar-fill { height:100%; transition:width .5s ease; }
.ff-bar-fill.ok{background:linear-gradient(90deg,#16a34a,#65a30d);}
.ff-bar-fill.warn{background:linear-gradient(90deg,#d97706,#fb923c);}
.ff-bar-fill.danger{background:linear-gradient(90deg,#dc2626,#c026d3);}
.ff-term { font-family:"Cascadia Code","Consolas",monospace; font-size:12px; line-height:1.45;
  color:#292524; background:#faf9f6; border:1px solid var(--line); border-radius:8px;
  padding:8px 10px; max-height:220px; overflow:auto; white-space:pre-wrap; word-break:break-word; margin:0; }
.ff-table { width:100%; border-collapse:collapse; font-size:13px; color:#1c1917; }
.ff-table th { text-align:left; color:#57534e; font-weight:700; padding:5px 8px; border-bottom:1px solid var(--line2); }
.ff-table td { padding:5px 8px; border-bottom:1px solid var(--line); }
.ff-empty { border:2px dashed var(--line2); border-radius:14px; padding:30px 24px; text-align:center; background:#faf9f6; }
.ff-empty-ic { font-size:40px; animation:ff-pulse 2.6s ease-in-out infinite; }
.ff-empty-t { font-size:16px; font-weight:800; margin-top:8px; color:#1c1917; }
.ff-empty-s { color:#57534e; margin-top:4px; font-size:13px; }
@keyframes ff-pulse { 0%,100%{transform:scale(1);opacity:.85;} 50%{transform:scale(1.08);opacity:1;} }
.ff-run { display:flex; align-items:center; gap:12px; color:#1c1917; font-size:14px; }
.ff-spin { width:18px; height:18px; border-radius:50%; border:3px solid var(--line2);
  border-top-color:#0891b2; animation:ff-rot .8s linear infinite; flex:0 0 auto; }
@keyframes ff-rot { to{transform:rotate(360deg);} }
/* ── компактность ── */
.gradio-container .block { padding:8px 10px !important; margin:0 !important; border-radius:10px !important;
  background:#ffffff !important; border:1px solid var(--line) !important; box-shadow:0 1px 3px rgba(28,25,23,.05) !important; }
.gradio-container .column, .gradio-container .row { gap:8px !important; }
.gradio-container .form { gap:0 !important; background:transparent !important; border:none !important; }
.gradio-container label { margin-bottom:2px !important; }
.gradio-container label > span, .gradio-container .block > .label,
.gradio-container span[data-testid="block-info"] {
  background:transparent !important; color:#57534e !important; text-transform:uppercase;
  letter-spacing:.08em; font-size:11px !important; font-weight:700 !important; }
.gradio-container input, .gradio-container textarea, .gradio-container select,
.gradio-container .wrap, .gradio-container .container, .gradio-container .secondary-wrap {
  background:#faf9f6 !important; color:#1c1917 !important;
  border:1px solid var(--line2) !important; border-radius:8px !important; font-size:14px !important; }
.gradio-container input::placeholder, .gradio-container textarea::placeholder { color:#a8a29e !important; }
.gradio-container input:focus, .gradio-container textarea:focus {
  border-color:#0891b2 !important; box-shadow:0 0 0 3px rgba(8,145,178,.15) !important; outline:none !important; }
.gradio-container input[type=range] { -webkit-appearance:none; appearance:none; background:transparent !important; border:none !important; box-shadow:none !important; }
.gradio-container input[type=range]::-webkit-slider-runnable-track { height:6px; border-radius:4px; background:linear-gradient(90deg,#0891b2,#65a30d); }
.gradio-container input[type=range]::-webkit-slider-thumb { -webkit-appearance:none; width:16px; height:16px; border-radius:50%;
  background:#fff; border:2px solid #0891b2; margin-top:-5px; box-shadow:0 1px 4px rgba(8,145,178,.35); cursor:pointer; }
.gradio-container button { border-radius:10px !important; font-weight:700 !important; transition:all .15s ease; }
.gradio-container button.primary, .gradio-container button[variant="primary"] {
  background:linear-gradient(135deg,#0891b2,#65a30d) !important; color:#fff !important;
  border:none !important; font-weight:800 !important; font-size:15px !important;
  box-shadow:0 4px 12px rgba(8,145,178,.28) !important; }
.gradio-container button.secondary { background:#ffffff !important; color:#1c1917 !important; border:1px solid var(--line2) !important; }
.gradio-container button:hover { filter:brightness(1.06); transform:translateY(-1px); }
.gradio-container .tab-nav { border-bottom:1px solid var(--line) !important; gap:4px; margin-bottom:6px !important; }
.gradio-container .tab-nav button, .gradio-container button[role="tab"] {
  background:transparent !important; color:#57534e !important; opacity:1 !important;
  border:none !important; border-bottom:2px solid transparent !important; font-weight:700 !important;
  font-size:14px !important; padding:9px 16px !important; }
.gradio-container .tab-nav button.selected, .gradio-container button[role="tab"][aria-selected="true"] {
  color:#0e7490 !important; border-bottom-color:#0891b2 !important; }
.gradio-container .gallery, .gradio-container .image-container, .gradio-container .image-frame {
  background:#faf9f6 !important; border:1px solid var(--line) !important; border-radius:10px !important; }
.gradio-container .accordion { border:1px solid var(--line) !important; border-radius:10px !important; background:#ffffff !important; }
.gradio-container .accordion > .label-wrap, .gradio-container .accordion .label-wrap { color:#1c1917 !important; font-weight:700; }
/* ── скроллбары в палитре ── */
.gradio-container ::-webkit-scrollbar { width:9px; height:9px; }
.gradio-container ::-webkit-scrollbar-track { background:#eceae3; }
.gradio-container ::-webkit-scrollbar-thumb { background:#d6d0c4; border-radius:6px; border:2px solid #eceae3; }
.gradio-container ::-webkit-scrollbar-thumb:hover { background:#0891b2; }
.gradio-container footer { display:none !important; }
"""


def build_gen_tab(demo, mtype, label):
    d = DEFAULTS[mtype]
    with gr.Tab(label):
        with gr.Row():
            with gr.Column(scale=5):
                with gr.Row():
                    folder = gr.Textbox(value=_default_models_dir(), label="Папка моделей", scale=5)
                    refresh = gr.Button("🔄", scale=1, min_width=52)
                model = gr.Dropdown([], label="Модель")
                with gr.Row():
                    cfgs = list_configs(mtype)
                    cfg = gr.Dropdown(cfgs, label="Конфиг", value=(cfgs or [None])[0], scale=3)
                    status = gr.Textbox(label="Статус", interactive=False, lines=1, scale=2)
                prompt = gr.Textbox(label="Prompt", lines=3)
                neg = gr.Textbox(label="Negative prompt", lines=1, visible=d["neg"])
                preset = gr.Radio(PRESETS[mtype], value=PRESETS[mtype][0], label="Пресет")
                with gr.Row():
                    w = gr.Slider(512, 2048, d["w"], step=64, label="Width")
                    h = gr.Slider(512, 2048, d["h"], step=64, label="Height")
                with gr.Row():
                    steps = gr.Slider(1, 100, d["steps"], step=1, label="Steps")
                    cfg_s = gr.Slider(0, 20, d["cfg"], step=0.1, label="CFG")
                with gr.Row():
                    seed = gr.Number(value=-1, label="Seed (-1 = random)", precision=0, scale=3)
                    dice = gr.Button("🎲", scale=1, min_width=52)
                    batch = gr.Slider(1, 4, 1, step=1, label="Batch", scale=2)
                with gr.Row():
                    btn = gr.Button("🚀 Generate", variant="primary", size="lg", scale=3)
                    reset = gr.Button("↺ Сброс", scale=1)
            with gr.Column(scale=7):
                with gr.Row():
                    preflight = gr.HTML(preflight_html(_default_models_dir(), "", mtype))
                    recipe = gr.HTML(recipe_html(d["w"], d["h"], d["steps"], d["cfg"], -1, 1, mtype))
                empty = gr.HTML(
                    '<div class="ff-empty"><div class="ff-empty-ic">🧈</div>'
                    '<div class="ff-empty-t">Готов к генерации</div>'
                    '<div class="ff-empty-s">Выбери модель и жми Generate</div></div>')
                image = gr.Image(label="Результат", type="filepath", height=430,
                                 show_download_button=True, visible=False)
                with gr.Row():
                    with gr.Accordion("📜 Лог", open=False):
                        log = gr.HTML(term_html("Ожидание первой генерации.", "CONSOLE"))
                    with gr.Accordion("🖼 Галерея", open=False):
                        gallery = gr.Gallery(label="Последние", columns=4, height=150, object_fit="cover")

        def do_refresh(f):
            names, msg = list_models(f, mtype)
            first = names[0] if names else ""
            return gr.update(choices=names, value=first or None), msg, preflight_html(f, first, mtype)

        def do_preset(p, ww, hh, s, c, sd, b):
            try:
                nw, nh = (int(x) for x in p.split("×"))
            except Exception:
                nw, nh = int(ww), int(hh)
            return nw, nh, recipe_html(nw, nh, s, c, sd, b, mtype)

        def do_dice(ww, hh, s, c, b):
            sd = random.randint(0, 2**32 - 1)
            return sd, recipe_html(ww, hh, s, c, sd, b, mtype)

        def do_reset(c):
            p, n, ww, hh, s, cf, sd = load_config_into_ui(c, mtype)
            return p, n, ww, hh, s, cf, sd, 1, recipe_html(ww, hh, s, cf, sd, 1, mtype)

        refresh.click(do_refresh, [folder], [model, status, preflight])
        folder.submit(do_refresh, [folder], [model, status, preflight])
        model.change(lambda f, m: preflight_html(f, m, mtype), [folder, model], [preflight])
        cfg.change(lambda c: load_config_into_ui(c, mtype), [cfg], [prompt, neg, w, h, steps, cfg_s, seed])
        preset.change(do_preset, [preset, w, h, steps, cfg_s, seed, batch], [w, h, recipe])
        dice.click(do_dice, [w, h, steps, cfg_s, batch], [seed, recipe])
        reset.click(do_reset, [cfg], [prompt, neg, w, h, steps, cfg_s, seed, batch, recipe])
        for comp in (w, h, steps, cfg_s, seed, batch):
            comp.change(lambda ww, hh, s, c, sd, b: recipe_html(ww, hh, s, c, sd, b, mtype),
                        [w, h, steps, cfg_s, seed, batch], [recipe])
        btn.click(generate, [folder, model, cfg, prompt, neg, w, h, steps, cfg_s, seed, batch],
                  [image, gallery, log, vram_out, empty], concurrency_limit=1)
        demo.load(do_refresh, [folder], [model, status, preflight])
        demo.load(lambda c: load_config_into_ui(c, mtype), [cfg], [prompt, neg, w, h, steps, cfg_s, seed])


def build_diag_tab(demo):
    with gr.Tab("🔬 Диагностика"):
        with gr.Row():
            with gr.Column(scale=5):
                dfolder = gr.Textbox(value=_default_models_dir(), label="Папка моделей")
                with gr.Row():
                    dfile = gr.Dropdown([], label="Файл .safetensors", scale=5)
                    drefresh = gr.Button("🔄", scale=1, min_width=52)
                dstatus = gr.Textbox(label="Статус", interactive=False, lines=1)
                b_probe = gr.Button("🔬 Probe файла", variant="primary")
                b_gpu = gr.Button("🎮 GPU FP8 тест")
                b_batch = gr.Button("📚 Batch probe (без записи)")
            with gr.Column(scale=7):
                d_verdict = gr.HTML("")
                d_term = gr.HTML(term_html("Выбери файл и запусти probe.", "PROBE"))
        drefresh.click(diag_files, [dfolder], [dfile, dstatus])
        dfolder.submit(diag_files, [dfolder], [dfile, dstatus])
        b_probe.click(diag_probe, [dfolder, dfile], [d_term, d_verdict])
        b_gpu.click(diag_gpu, None, [d_term, d_verdict])
        b_batch.click(diag_batch, [dfolder], [d_term, d_verdict])
        demo.load(diag_files, [dfolder], [dfile, dstatus])


_gpu_chips = ""
try:
    for i in range(torch.cuda.device_count()):
        pr = torch.cuda.get_device_properties(i)
        _gpu_chips += f'<span class="ff-badge green">GPU{i} · {pr.name} · {pr.total_memory/1024**3:.0f}GB</span>'
except Exception:
    _gpu_chips = '<span class="ff-badge dim">GPU n/a</span>'

# Светлая тема: переменные gradio (включая _dark) приведены к светлой палитре,
# чтобы вторичный текст не был светло-серым на белом.
theme = gr.themes.Base(primary_hue="cyan", neutral_hue="stone").set(
    body_background_fill="#f3f1ec", body_background_fill_dark="#f3f1ec",
    body_text_color="#1c1917", body_text_color_dark="#1c1917",
    body_text_color_subdued="#57534e", body_text_color_subdued_dark="#57534e",
    block_background_fill="#ffffff", block_background_fill_dark="#ffffff",
    block_border_color="#e7e2d9", block_border_color_dark="#e7e2d9",
    block_label_background_fill="#ffffff", block_label_background_fill_dark="#ffffff",
    block_label_text_color="#57534e", block_label_text_color_dark="#57534e",
    block_title_text_color="#44403c", block_title_text_color_dark="#44403c",
    border_color_primary="#e7e2d9", border_color_primary_dark="#e7e2d9",
    border_color_accent="#0891b2", border_color_accent_dark="#0891b2",
    input_background_fill="#faf9f6", input_background_fill_dark="#faf9f6",
    input_border_color="#d6d0c4", input_border_color_dark="#d6d0c4",
    input_placeholder_color="#a8a29e", input_placeholder_color_dark="#a8a29e",
    button_primary_background_fill="linear-gradient(135deg,#0891b2,#65a30d)",
    button_primary_background_fill_dark="linear-gradient(135deg,#0891b2,#65a30d)",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    button_secondary_background_fill="#ffffff", button_secondary_background_fill_dark="#ffffff",
    button_secondary_text_color="#1c1917", button_secondary_text_color_dark="#1c1917",
    button_secondary_border_color="#d6d0c4", button_secondary_border_color_dark="#d6d0c4",
    body_text_size="md", input_text_size="md", block_padding="8px 10px",
    layout_gap="8px", form_gap_width="0px")

with gr.Blocks(theme=theme, css=CSS, title="FP8 Foundry") as demo:
    gr.HTML(f"""
      <div class="ff-banner">
        <div class="ff-butter">🧈</div>
        <div class="ff-banner-txt">
          <div class="ff-title">ХРЕНЬ НА <em>ПОСТНОМ МАСЛЕ</em></div>
          <div class="ff-sub">FP8 FOUNDRY · FLUX 2 + KREA2 TURBO · Blackwell sm_120 · CUDA 13.2 · консоль не тронута</div>
        </div>
        <div class="ff-chips">{_gpu_chips}<span class="ff-badge cyan">FP8 GEMM</span><span class="ff-badge magenta">2× GPU</span></div>
      </div>""")
    with gr.Row():
        vram_out = gr.HTML(vram_html())
        vram_btn = gr.Button("↻ VRAM", scale=0, min_width=88)
    vram_btn.click(vram_html, None, [vram_out])
    build_gen_tab(demo, "flux2", "⚡ FLUX 2")
    build_gen_tab(demo, "krea2", "🚀 Krea2 Turbo")
    build_diag_tab(demo)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=7861, inbrowser=True, show_error=True)