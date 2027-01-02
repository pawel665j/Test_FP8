#!/usr/bin/env python3
r"""
ui_simple.py — ПРОСТОЙ web-UI. Один новый файл, дополнение.
Контракт:
• Существующие файлы НЕ меняются. Логика (скан, история, генераторы, конфиги) ИМПОРТИРУЕТСЯ.
• Параметры только в памяти: конфиги/история/session не пишутся.
• Откат = удалить этот файл. Консоль (run.bat) не тронута.
Запуск:  .venv\Scripts\python.exe ui_simple.py   → http://127.0.0.1:7862
Совместимо с gradio 4.40.x.
"""
from __future__ import annotations
import contextlib
import html
import io
import os
import random
import re
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ["NO_PROXY"] = os.environ.get("NO_PROXY", "") + ",localhost,127.0.0.1"
os.environ["no_proxy"] = os.environ["NO_PROXY"]

# ═══════════════════════════════════════════════════════════════
# ВАЖНО: Строго ДО импорта torch и любых библиотек, его тянущих!
# ═══════════════════════════════════════════════════════════════
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"

# ── Папка из консоли: python ui_simple.py --folder S:/test/models ──────────────
FOLDER_OVERRIDE = None
for _i, _a in enumerate(sys.argv):
    if _a == "--folder" and _i + 1 < len(sys.argv):
        FOLDER_OVERRIDE = sys.argv[_i + 1]

# ── Шим 1: HfFolder удалён из huggingface_hub>=1.0, gradio 4.x его ждёт ────────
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

# ── Логика проекта: импортируем, не переписываем ──────────────────────────────
import torch
from app_config import AppConfig
from flux2_generator import Flux2Generator
from krea_generator import KreaGenerator
from main_menu import scan_models_for_menu, load_history
from png_info import extract_meta as _png_extract_meta, parse_a1111 as _parse_a1111

# Tkinter-окно превью в web-UI не нужно — гасим через публичный API
try:
    import saves as _saves
    _saves.set_preview_enabled(False)
except Exception:
    pass

from config_defaults import MAX_MP, PRESETS, variant, default_max_seq
from config_loader import load_config
from ui_core import (fit_size, find_cfg, generation_fields_from_config, mp_text, over_mp,
                     normalize_generation_params, prepare_generation)
from token_counter import counter_html
NEG_VISIBLE = {"flux2": True, "krea2": False}
W8A8_VISIBLE = {"flux2": False, "krea2": True}   # W8A8 только krea2; flux2 этот ключ не читает

# ── Технические режимы: шаги/CFG живут отдельно для каждого ──────────────────
# krea2_raw добавлен локально: config_defaults.variant склеивает raw и turbo
# в один ключ "krea2", а генератор их различает (raw = 28/4.5, turbo = 8/0.0).
TECH_PRESETS = {**PRESETS, "krea2_raw": dict(num_steps=28, guidance_scale=4.5)}


def variant_key(mtype: str, name: str, explicit: str | None = None) -> str:
    """Ключ режима: flux2_base / flux2_distilled / krea2 / krea2_raw."""
    if mtype == "krea2" and explicit in ("raw", "base"):
        return "krea2_raw"
    return variant(mtype, name or "", explicit)
ANSI = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def strip_ansi(s: str) -> str:
    return ANSI.sub("", s)


def tail(s: str, n: int = 40) -> str:
    lines = [ln for ln in strip_ansi(s).replace("\r", "\n").split("\n") if ln.strip()]
    return "\n".join(lines[-n:])


# ── Модели / конфиги ──────────────────────────────────────────────────────────
def list_models(folder: str, mtype: str):
    try:
        found = scan_models_for_menu(folder, verbose=False)   # дедуп внутри
    except Exception as e:
        return [], f"scan error: {e}"
    names = [it[0].name for it in found if it[1] == mtype]
    return names, f"{len(names)} моделей · {mtype}"


# ── HTML-карточки ─────────────────────────────────────────────────────────────
def _card(title, body):
    return f'<div class="s-card"><div class="s-t">{title}</div>{body}</div>'


def kv(k, v):
    return f'<div class="s-kv"><span>{k}</span><b>{html.escape(str(v))}</b></div>'


def progress_html(pct=0, label="Готово к запуску", sub="", kind="idle"):
    return (f'<div class="s-card"><div class="s-t">ПРОГРЕСС</div>'
            f'<div class="s-bar"><div class="s-fill {kind}" style="width:{min(100, pct):.0f}%"></div></div>'
            f'<div class="s-row"><span>{html.escape(label)}</span><b>{min(100, pct):.0f}%</b></div>'
            f'<div class="s-dim">{html.escape(sub)}</div></div>')


def _vram_line():
    try:
        parts = []
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            a = torch.cuda.memory_allocated(i) / 2**30
            r = torch.cuda.memory_reserved(i) / 2**30
            parts.append(f"GPU{i} {(total - free) / 2**30:.1f}/{total / 2**30:.0f} "
                         f"(alloc {a:.1f} / res {r:.1f})")
        return " · ".join(parts)
    except Exception:
        return ""


def info_html(model_name, mtype, w, h, steps, cfg_s, seeds, dt, cfg_name,
              prompt, neg, paths, log, note=""):
    rows = "".join([
        kv("Модель", model_name), kv("Тип", mtype),
        kv("Размер", f"{w}×{h} ({w * h / 1e6:.2f} Мп)"),
        kv("Steps / CFG", f"{int(steps)} / {float(cfg_s):g}"),
        kv("Seed", ", ".join(str(s) for s in seeds) or "—"),
        kv("Кадров", len(paths)), kv("Время", f"{dt:.1f} s"), kv("Конфиг", cfg_name),
    ])
    note_h = f'<div class="s-note">{html.escape(note)}</div>' if note else ""
    files = "".join(f'<div class="s-mono">{html.escape(p)}</div>' for p in paths)
    neg_h = (f'<div class="s-t2">NEGATIVE</div><div class="s-pre">{html.escape(neg)}</div>'
             if neg else "")
    return _card("ИНФО О ГЕНЕРАЦИИ",
                 note_h + rows
                 + f'<div class="s-t2">PROMPT</div><div class="s-pre">{html.escape(prompt)}</div>'
                 + neg_h + f'<div class="s-t2">ФАЙЛЫ</div>{files}')


def _err(msg, log=""):
    body = f'<div class="s-dim">{html.escape(msg)}</div>'
    if log:
        body += f'<pre class="s-log">{html.escape(tail(log))}</pre>'
    return (progress_html(0, "Ошибка", "", "err"),
            gr.update(), gr.update(), _card("ERROR", body),
            gr.update(), gr.update(), gr.update(), gr.update(), _log_html(log))


# ── Кэш генератора (1 слот, как консоль: повтор без перезагрузки) ─────────────
_GEN = {"key": None, "gen": None}


def _drop_gen():
    # 1. Извлекаем и удаляем ссылку на генератор из глобального кэша
    g = _GEN.pop("gen", None)
    if g is not None:
        try:
            # Явно чистим кэш эмбедов (они на GPU) ДО вызова unload
            if hasattr(g, "_embed_cache"):
                g._embed_cache.clear()
            # Штатный unload генератора (обнуляет _pipe и т.д.)
            g.unload()
        except Exception as e:
            print(f"[!] unload error: {e}")
        # Принудительно удаляем сам объект, чтобы снять все скрытые ссылки на VAE
        del g

    _GEN["key"] = None

    # 2. Агрессивная сборка мусора и синхронизация CUDA перед очисткой кэша аллокатора
    import gc
    import torch
    gc.collect()
    torch.cuda.synchronize()  # Ждём завершения всех операций на GPU
    torch.cuda.empty_cache()  # Теперь безопасно отдаём память обратно системе


def _release_transient():
    """После генерации: снять feat_cache VAE (живые тензоры) + резерв аллокатора.
    Веса DiT/VAE остаются в кэше — повтор без перезагрузки."""
    g = _GEN.get("gen")
    pipe = getattr(g, "_pipe", None) if g is not None else None
    vae = getattr(pipe, "vae", None) if pipe is not None else None
    if vae is not None and hasattr(vae, "clear_cache"):
        try:
            vae.clear_cache()          # Qwen-Image VAE держит feat_cache между декодами
        except Exception:
            pass
    torch.cuda.empty_cache()           # отдать зарезервированные, но свободные блоки


def _get_gen(key, cls, app_config):
    if _GEN["key"] != key:
        _drop_gen()
        _GEN["gen"] = cls(app_config)
        _GEN["key"] = key
    return _GEN["gen"]


class _Tee(io.StringIO):
    """Копит лог и вытаскивает % из tqdm-полос (stderr)."""
    def __init__(self, st):
        super().__init__()
        self.st = st

    def write(self, s):
        super().write(s)
        try:
            for m in re.finditer(r"(\d{1,3})%\|", s):
                self.st["pct"] = float(min(100, int(m.group(1))))
            t = strip_ansi(s).strip()
            if t:
                self.st["last"] = t.splitlines()[-1][:100]
        except Exception:
            pass


# ── Генерация ─────────────────────────────────────────────────────────────────
def generate(mtype, folder, model_name, prompt, neg, w, h, steps, cfg_s, seed, num_images, w8a8, max_seq, cfg_override=None):
    cfg_finder = None
    if cfg_override:
        base_cfg = find_cfg(model_name, mtype)
        cand = (Path(base_cfg).parent / cfg_override) if base_cfg else None
        if cand is not None and cand.is_file():
            def cfg_finder(_name, _mt, _cand=cand):
                return _cand
    req, err = prepare_generation(model_name, prompt, folder, mtype, cfg_finder=cfg_finder)
    if err:
        yield _err(err); return
    model_path, cfg_path = req["model_path"], req["cfg_path"]
    try:
        norm = normalize_generation_params(mtype, w, h, seed, num_images)
    except ValueError as e:
        yield _err(str(e)); return
    w, h, sd, n, note = norm["w"], norm["h"], norm["sd"], norm["n"], norm["note"]

    ms = max(256, min(2240, int(max_seq)))   # страховка от API-вызовов мимо слайдера
    note = (note + " · " if note else "") + f"max_seq={ms}"

    app_config = AppConfig(str(cfg_path), model_path=str(model_path))
    app_config.raw_config["generation"].update(
        prompt=prompt, negative_prompt=neg or "", width=w, height=h,
        num_steps=int(steps), guidance_scale=float(cfg_s), num_images=n, seed=sd,
        max_sequence_length=ms)

    # W8A8 применяется при СБОРКЕ пайплайна → нужен и в конфиге, и в ключе кэша.
    # Для flux2 — None: он этот ключ не читает и не должен из-за него перезагружаться.
    w8a8_eff = bool(w8a8) if mtype == "krea2" else None
    if w8a8_eff is not None:
        app_config.raw_config.setdefault("model", {})["w8a8"] = w8a8_eff

    cls = Flux2Generator if mtype == "flux2" else KreaGenerator
    # max_seq НАМЕРЕННО не в ключе: смена лимита не требует перезагрузки весов.
    key = (mtype, str(model_path), str(cfg_path), w8a8_eff)
    st = dict(done=False, err=None, paths=[], seeds=[], pct=0.0, last="")
    buf = _Tee(st)

    def work():
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                gen = _get_gen(key, cls, app_config)
                # Горячий параметр: оба генератора читают self._max_seq при каждом
                # encode_prompt. Новый инстанс уже получил ms из raw_config выше;
                # закэшированный — правим на месте, без reload.
                gen._max_seq = ms
                st["paths"] = gen.generate(
                    prompt=prompt, negative_prompt=neg or "", width=w, height=h,
                    num_steps=int(steps), guidance_scale=float(cfg_s),
                    num_images=n, seed=sd, model_name=model_path.stem) or []
                st["seeds"] = [int(s) for s in (getattr(gen, "last_seeds", []) or [])]
        except Exception as e:
            st["err"] = f"{e}\n{traceback.format_exc()}"
            # _drop_gen() НЕ здесь: e.__traceback__ держит pipe/VAE → память не уйдёт.
            # Вызовем после th.join(), когда traceback мёртв.
        finally:
            st["done"] = True

    t0 = time.time()
    yield (progress_html(0, "Запуск…", note, "run"),
           gr.update(), gr.update(), gr.update(), gr.update(),
           gr.update(value=w), gr.update(value=h), mp_html(w, h, mtype),
           _log_html("старт"))
    th = threading.Thread(target=work, daemon=True)
    th.start()
    while not st["done"]:
        time.sleep(0.5)
        el = time.time() - t0
        if "loading" in st["last"].lower():
            label = "Загрузка весов…"
        elif st["pct"] > 0:
            label = "Денойзинг…"
        else:
            label = "Подготовка…"
        sub = f"{el:.0f}s · {_vram_line()}"
        if st["last"]:
            sub += f" · {st['last']}"
        yield (progress_html(st["pct"], label, sub, "run"),) + (gr.update(),) * 7 + (_log_html(tail(buf.getvalue(), 12)),)
    th.join()
    dt = time.time() - t0
    log = buf.getvalue()

    if st["err"]:
        _drop_gen()                    # traceback уже освобождён → unload реально чистит
        yield _err("Генерация упала — подробности в логе.", log + "\n" + st["err"]); return
    paths = [p for p in st["paths"] if Path(p).is_file()]
    seeds = st["seeds"] or [sd]
    if not paths:
        yield _err("generate() вернул пустой список (лимит размера / нет кадров).", log); return

    _release_transient()               # feat_cache VAE + резерв → VRAM в простое = только веса
    info = info_html(model_name, mtype, w, h, steps, cfg_s, seeds, dt, cfg_path.name,
                     prompt, neg or "", paths, log, note)
    yield (progress_html(100, "Готово", f"{dt:.1f}s · {len(paths)} кадр(ов) · {_vram_line()}", "ok"),
           gr.update(value=paths[0]),
           gr.update(value=paths, visible=len(paths) > 1),
           info, seeds[0], gr.update(), gr.update(), gr.update(), _log_html(log))


# ── PNG info: читаем формат saves.py (чанк "parameters", A1111/Forge) ─────────
# Парсер один — в png_info.py (раньше здесь была его копия).
def read_png(path):
    if not path:
        return "", None
    try:
        raw, _ = _png_extract_meta(path)
        if not raw:
            return "Метаданных нет (parameters / EXIF / comment).", None
        return raw, _parse_a1111(raw)
    except Exception as e:
        return f"Ошибка чтения: {e}", None


def apply_png(p, mtype):
    u = gr.update
    if not p:
        return u(), u(), u(), u(), u(), u(), u(), u()
    w = h = mpv = u()
    m = re.fullmatch(r"(\d+)\s*[x×]\s*(\d+)", p.get("Size", "") or "")
    if m:
        ww, hh = fit_size(int(m.group(1)), int(m.group(2)), mtype)
        w, h, mpv = ww, hh, mp_html(ww, hh, mtype)
    steps = cfg = seed = u()
    try:
        if "Steps" in p:
            steps = max(1, min(100, int(p["Steps"])))
    except Exception:
        pass
    try:
        if "CFG scale" in p:
            cfg = max(0.0, min(20.0, float(p["CFG scale"])))
    except Exception:
        pass
    try:
        if "Seed" in p:
            seed = int(p["Seed"])
    except Exception:
        pass
    return p.get("prompt", ""), p.get("negative_prompt", ""), w, h, steps, cfg, seed, mpv


# ── UI ────────────────────────────────────────────────────────────────────────
CSS = """
.gradio-container{max-width:100%!important;width:100%!important;margin:0 auto!important;
  padding:6px 12px!important;background:#f1f0ea!important;
  font-family:"Segoe UI",system-ui,-apple-system,sans-serif!important}
.gradio-container .block{padding:6px 8px!important;margin:0!important;border-radius:9px!important}
.gradio-container .column,.gradio-container .row{gap:8px!important}
.gradio-container .form{gap:0!important;background:transparent!important;border:none!important}
.gradio-container footer{display:none!important}
.gradio-container button.primary{background:#17827f!important;color:#fff!important;border:none!important;font-weight:800!important}
.gradio-container button.primary:hover{background:#106b69!important}
.gradio-container .s-top{align-items:center!important;background:#fffefb;border:1px solid #e0dbd0;border-radius:9px;padding:5px 8px!important}
.gradio-container .s-top .block,.gradio-container .s-top .form{background:transparent!important;border:none!important;box-shadow:none!important;padding:0 2px!important}
.gradio-container .s-top label>span{font-size:10px!important;color:#777065!important}
.gradio-container .s-mini{min-width:38px!important;min-height:32px!important;padding:4px 8px!important;font-size:12px!important}
.s-logo{font-weight:800;font-size:12px;letter-spacing:.05em;color:#17827f;padding:6px 4px;white-space:nowrap}
.s-lbl{font-size:10px;font-weight:800;letter-spacing:.07em;text-transform:uppercase;color:#777065;padding:2px 2px 0}
.gradio-container .s-status textarea{min-height:28px!important;height:28px!important;padding:4px 8px!important;
  font-size:11.5px!important;color:#777065!important;background:#f7f5ef!important;border:1px solid #e8e3d9!important;
  border-radius:7px!important;resize:none!important;box-shadow:none!important}
.gradio-container .s-mp textarea{font-size:11px!important;color:#17827f!important;background:#f7f5ef!important;
  border:1px solid #e0dbd0!important;min-height:28px!important;height:28px!important;padding:3px 6px!important;resize:none!important}
.gradio-container .s-go{min-height:42px!important;font-size:15px!important}
.gradio-container .s-presets{gap:5px!important}
.gradio-container .s-presets button{background:#ffffff!important;border:1px solid #dcd6ca!important;box-shadow:none!important;min-height:42px!important;padding:4px 6px!important;line-height:1.3!important;white-space:pre-line!important;text-align:left!important;font-weight:500!important;font-size:9px!important;color:#777065!important;border-radius:6px!important}
.gradio-container .s-presets button *{white-space:pre-line!important}
.gradio-container .s-presets button::first-line{font-size:11.5px!important;font-weight:700!important;color:#272420!important}
.gradio-container .s-presets button.primary{background:#dff0ee!important;border-color:#17827f!important;color:#0e5f5d!important;box-shadow:none!important}
.gradio-container .s-presets button.primary::first-line{color:#0e5f5d!important}
.gradio-container .s-presets button:hover{border-color:#17827f!important;background:#eaf4f3!important}
.s-card{background:#fffefb;border:1px solid #e0dbd0;border-radius:9px;padding:8px 10px;color:#272420;font-size:12px}
.s-card .s-t{font-size:9.5px;font-weight:800;letter-spacing:.08em;color:#777065;margin-bottom:5px;text-transform:uppercase}
.s-bar{height:10px;border-radius:6px;background:#eae5dc;border:1px solid #e0dbd0;overflow:hidden}
.s-fill{height:100%;transition:width .3s ease}
.s-fill.idle{background:#dcd5c8}.s-fill.run{background:#17827f}.s-fill.ok{background:#2e8b57}.s-fill.err{background:#c0392b}
.s-row{display:flex;justify-content:space-between;font-size:12px;margin-top:4px;color:#272420}
.s-dim{color:#777065;font-size:11px;margin-top:2px;word-break:break-word}
.s-kv{display:flex;justify-content:space-between;gap:10px;font-size:11.5px;padding:2px 0;border-top:1px dashed #ebe6dc}
.s-kv span{color:#777065}.s-kv b{color:#272420;text-align:right;word-break:break-all;font-weight:600}
.s-pre{font-size:11px;background:#f7f5ef;border:1px solid #ebe6dc;border-radius:7px;padding:5px 7px;white-space:pre-wrap;max-height:60px;overflow:auto;margin:4px 0 0;color:#272420}
.s-mono{font-family:"Cascadia Code",Consolas,monospace;font-size:10.5px;color:#5e574c;word-break:break-all}
.s-t2{font-size:9.5px;font-weight:800;letter-spacing:.08em;color:#777065;margin:6px 0 2px;text-transform:uppercase}
.s-logbox{background:#f7f5ef;border:1px solid #e8e3d9;border-radius:9px;padding:7px 9px;min-height:72px}
.s-logbox .s-lh{font-size:9.5px;font-weight:800;letter-spacing:.07em;text-transform:uppercase;color:#777065;margin-bottom:3px}
.s-logbox pre{margin:0;font-family:"Cascadia Code",Consolas,monospace;font-size:10.5px;line-height:1.4;color:#5e574c;max-height:70px;overflow:auto;white-space:pre-wrap;word-break:break-word}
.s-png{background:#f7f5ef;border:1px solid #e8e3d9;border-radius:9px;padding:6px 8px}
.s-png .block{background:#fffefb!important}
.gradio-container .s-mpwrap{justify-content:flex-end!important;min-width:150px!important}
.gradio-container .s-mp{background:transparent!important;border:none!important;padding:0!important;min-width:0!important}
.s-mpn{display:inline-block;font-family:"Cascadia Code",Consolas,monospace;font-size:11px;color:#17827f;white-space:nowrap;padding:2px 6px;border:1px solid #dcd6ca;border-radius:6px;background:#f7f5ef;margin-top:24px}
.s-mpn.bad{color:#c0392b;border-color:#e3b5ae;background:#fbeeec}
.s-png .s-lh{font-size:9.5px;font-weight:800;letter-spacing:.07em;text-transform:uppercase;color:#777065;margin-bottom:3px}
.gradio-container{--color-accent:#17827f!important;--color-accent-soft:#dff0ee!important;--slider-color:#17827f!important;
  --button-primary-background-fill:#17827f!important;--button-primary-background-fill-hover:#106b69!important;
  --button-primary-text-color:#ffffff!important;--checkbox-background-color-selected:#17827f!important;
  --checkbox-border-color-selected:#17827f!important;--input-background-fill:#f7f5ef!important;
  --block-background-fill:#fffefb!important;--body-background-fill:#f1f0ea!important;
  --block-border-color:#e0dbd0!important;--border-color-primary:#e0dbd0!important;
  --block-label-text-color:#777065!important;--body-text-color:#272420!important;--body-text-color-subdued:#777065!important;
  --neutral-100:#f7f5ef!important;--neutral-200:#ebe6dc!important;--neutral-300:#dcd6ca!important}
.gradio-container .s-tokbox{width:100%!important;min-width:0!important;padding:0 2px 0 0!important;margin:0!important;border:none!important;background:transparent!important;box-shadow:none!important;font-size:10.5px!important;line-height:1.5!important;color:#777065!important;white-space:nowrap!important;text-align:right!important;overflow:visible!important}
.gradio-container .s-tokbox .html-container,.gradio-container .s-tokbox .prose,.gradio-container .s-tokbox .wrap{margin:0!important;padding:0!important;width:auto!important;min-width:0!important;display:inline-block!important}
.gradio-container .s-tokbox .hide{display:none!important}
.s-tok{display:inline-block;font-size:10.5px;line-height:1.4;color:#777065;white-space:nowrap;font-family:-apple-system,"Segoe UI",sans-serif}
.s-tok b{color:#17827f;font-family:"Cascadia Code",Consolas,monospace;font-weight:700}
.s-tok.bad b{color:#c0392b}
.s-tok.bad{color:#c0392b}
input[type=range]{accent-color:#17827f!important}
input[type=checkbox],input[type=radio]{accent-color:#17827f!important}
.gradio-container a{color:#17827f!important}
"""

ACCENT_HUE = gr.themes.Color(c50="#eaf4f3", c100="#d5eae8", c200="#afd8d4", c300="#84c0bb",
                             c400="#4fa6a0", c500="#17827f", c600="#126d6b", c700="#0e5f5d",
                             c800="#0c4f4e", c900="#093f3e", c950="#062c2b")
theme = gr.themes.Base(primary_hue=ACCENT_HUE, neutral_hue="stone").set(
    body_background_fill="#f1f0ea", body_background_fill_dark="#f1f0ea",
    body_text_color="#272420", body_text_color_dark="#272420",
    body_text_color_subdued="#777065", body_text_color_subdued_dark="#777065",
    block_background_fill="#fffefb", block_background_fill_dark="#fffefb",
    block_border_color="#e0dbd0", block_border_color_dark="#e0dbd0",
    block_label_background_fill="#fffefb", block_label_background_fill_dark="#fffefb",
    block_label_text_color="#777065", block_label_text_color_dark="#777065",
    border_color_primary="#e0dbd0", border_color_primary_dark="#e0dbd0",
    input_background_fill="#f7f5ef", input_background_fill_dark="#f7f5ef",
    input_border_color="#dcd6ca", input_border_color_dark="#dcd6ca",
    button_primary_background_fill="#17827f", button_primary_background_fill_dark="#17827f",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    button_secondary_background_fill="#fffefb", button_secondary_background_fill_dark="#fffefb",
    button_secondary_text_color="#272420", button_secondary_text_color_dark="#272420",
    button_secondary_border_color="#dcd6ca", button_secondary_border_color_dark="#dcd6ca",
    color_accent="#17827f", color_accent_soft="#dff0ee", slider_color="#17827f",
    checkbox_background_color_selected="#17827f", checkbox_border_color_selected="#17827f",
    radio_circle="#17827f", loader_color="#17827f",
    block_padding="8px 10px", layout_gap="8px", form_gap_width="0px")



def mp_html(w, h, mtype=None) -> str:
    w, h = int(w), int(h)
    mp = w * h / 1e6
    if over_mp(w, h):
        return f'<span class="s-mpn bad">⛔ {mp:.2f} Мп · лимит {MAX_MP:.2f}</span>'
    return f'<span class="s-mpn">✓ {mp:.2f} / {MAX_MP:.2f} Мп</span>'


def _log_html(log: str) -> str:
    text = tail(log) if log else "появится после запуска"
    return ('<div class="s-logbox"><div class="s-lh">Лог · смотрим, когда что-то не так</div>'
            f'<pre>{html.escape(text)}</pre></div>')


def configs_for(model_name: str, mtype: str):
    """Список json-конфигов рядом с найденным конфигом модели (первым — найденный)."""
    try:
        if not model_name:
            return []
        c = find_cfg(model_name, mtype)
        if not c:
            return []
        d = Path(c).parent
        stem = Path(model_name).stem
        found = Path(c).name
        names = sorted(p.name for p in d.glob("*.json") if p.name.startswith(stem) and p.name != found)
        return [found] + names
    except Exception:
        return []


with gr.Blocks(theme=theme, css=CSS, title="FP8 Simple") as demo:
    with gr.Row(elem_classes=["s-top"]):
        gr.HTML('<div class="s-logo">FP8 Simple</div>')
        mtype = gr.Radio([("FLUX2", "flux2"), ("KREA2", "krea2")], value="flux2",
                         show_label=False, container=False, scale=0, min_width=130)
        folder = gr.Dropdown([], label="Папка", scale=2, min_width=150, allow_custom_value=True)
        model = gr.Dropdown([], label="Чекпоинт", scale=3, min_width=200)
        cfgsel = gr.Dropdown([], label="Конфиг", scale=2, min_width=170, allow_custom_value=True)
        w8a8 = gr.Checkbox(value=True, label="W8A8", visible=False, scale=0, min_width=70, container=False)
        max_seq = gr.Slider(256, 2240, default_max_seq("flux2"), step=64, label="Max Seq",
                            scale=2, min_width=150)
        refresh = gr.Button("↻", scale=0, min_width=40, elem_classes=["s-mini"])
        cfg_pull = gr.Button("⤓ Из конфига", scale=0, min_width=110, elem_classes=["s-mini"])
    status = gr.Textbox(value="", show_label=False, interactive=False, lines=1, max_lines=1,
                        container=False, elem_classes=["s-status"])

    with gr.Row():
        with gr.Column(scale=1, min_width=390):
            prompt = gr.Textbox(label="Промпт", lines=4, placeholder="Опиши сцену…")
            tok = gr.HTML(counter_html("", "", int(default_max_seq("flux2")), "flux2"), elem_classes=["s-tokbox"])
            neg = gr.Textbox(label="Негативный промпт", lines=2, visible=True)
            gr.HTML('<div class="s-lbl">Размер кадра</div>')
            with gr.Row(elem_classes=["s-presets"]):
                p34 = gr.Button("3:4\n832×1216", size="sm", scale=1, variant="primary", elem_classes=["s-chip"])
                p11 = gr.Button("1:1\n1024×1024", size="sm", scale=1, variant="secondary", elem_classes=["s-chip"])
                p169 = gr.Button("16:9\n1344×768", size="sm", scale=1, variant="secondary", elem_classes=["s-chip"])
                p916 = gr.Button("9:16\n768×1344", size="sm", scale=1, variant="secondary", elem_classes=["s-chip"])
            with gr.Row():
                w = gr.Slider(512, 4096, 832, step=64, label="Ширина (×64)")
                h = gr.Slider(512, 4096, 1216, step=64, label="Высота (×64)")
                with gr.Column(scale=0, min_width=150, elem_classes=["s-mpwrap"]):
                    mp = gr.HTML(mp_html(832, 1216, "flux2"), elem_classes=["s-mp"])
            with gr.Row():
                steps = gr.Slider(1, 100, 28, step=1, label="Steps")
                cfg_s = gr.Slider(0, 20, 3.5, step=0.1, label="CFG")
            with gr.Row():
                num_images = gr.Slider(1, 8, 1, step=1, label="Кадры", scale=2)
                seed = gr.Number(value=-1, label="Seed (−1 = случайный)", precision=0, scale=3)
                dice = gr.Button("🎲", scale=0, min_width=40, elem_classes=["s-mini"])
                reuse = gr.Button("♻️", scale=0, min_width=40, elem_classes=["s-mini"])
            with gr.Row():
                btn = gr.Button("Сгенерировать", variant="primary", size="lg", scale=4, elem_classes=["s-go"])
                unload = gr.Button("Выгрузить", scale=1)
        with gr.Column(scale=1, min_width=390):
            progress = gr.HTML(progress_html())
            image = gr.Image(label="Результат", type="filepath", height=440, show_download_button=True)
            gallery = gr.Gallery(label="Все кадры", visible=False, columns=4, height=100, object_fit="cover")
            with gr.Accordion("Параметры генерации", open=True):
                info = gr.HTML(_card("ИНФО О ГЕНЕРАЦИИ",
                                     '<div class="s-dim">Параметры появятся после первого запуска.</div>'),
                               elem_classes=["s-info"])

    with gr.Row():
        with gr.Column(scale=3, elem_classes=["s-png"]):
            gr.HTML('<div class="s-lh">PNG INFO · редко · подтянуть параметры из файла</div>')
            with gr.Row():
                png_in = gr.Image(label="Изображение", type="filepath",
                                  sources=["upload", "clipboard"], height=150, scale=1)
                with gr.Column(scale=2):
                    png_out = gr.Textbox(label="Метаданные (parameters)", lines=2,
                                         interactive=False, show_copy_button=True)
                    png_apply = gr.Button("⤴ В поля генерации", size="sm")
        with gr.Column(scale=2):
            log_html = gr.HTML(_log_html(""))

    last_seed = gr.State(-1)
    png_state = gr.State(None)
    tech_mem = gr.State({})
    prev_vk = gr.State(None)

    def on_folder(f, mt):
        names, msg = list_models(f, mt)
        first = (names or [None])[0]
        cfgs = configs_for(first, mt)
        return (gr.update(choices=names, value=first), msg,
                gr.update(choices=cfgs, value=(cfgs[0] if cfgs else None)))

    def on_type(mt, f):
        names, msg = list_models(f, mt)
        first = (names or [None])[0]
        cfgs = configs_for(first, mt)
        return (gr.update(choices=names, value=first), msg,
                gr.update(visible=NEG_VISIBLE.get(mt, False)),
                gr.update(visible=W8A8_VISIBLE.get(mt, False)),
                gr.update(choices=cfgs, value=(cfgs[0] if cfgs else None)))

    def on_model(name, mt, cur_steps, cur_cfg, mem, prev, cur_ms):
        u = gr.update
        ms_tag = f"max_seq={int(cur_ms)} (UI)"
        if not name:
            return "—", u(), u(), mem, prev, u()
        c = find_cfg(name, mt)
        explicit = f = None
        err = None
        if c:
            try:
                explicit = (load_config(c).get("model") or {}).get("variant")
                f = generation_fields_from_config(c, mt, name)
            except Exception as e:
                err = str(e)
        vk = variant_key(mt, name, explicit)
        mem = dict(mem or {})
        if prev:
            mem[prev] = (int(cur_steps), float(cur_cfg))
        if vk in mem:
            s_v, g_v = mem[vk]
            src = "память"
        elif f:
            s_v, g_v = f["num_steps"], f["guidance_scale"]
            src = "конфиг"
        else:
            p = TECH_PRESETS[vk]
            s_v, g_v = p["num_steps"], p["guidance_scale"]
            src = "пресет"
        if err:
            st = f"ошибка конфига: {err} · режим {vk} · {ms_tag}"
        elif f:
            st = f"конфиг: {c.name} · режим {vk} · steps/CFG: {src} · {ms_tag}"
        else:
            st = f"⚠ конфига нет — создастся при первой генерации · режим {vk} · steps/CFG: {src} · {ms_tag}"
        cfgs = configs_for(name, mt)
        return st, s_v, g_v, mem, vk, u(choices=cfgs, value=(cfgs[0] if cfgs else None))

    def pull_cfg(name, mt):
        u = gr.update
        if not name:
            return ("—",) + (u(),) * 10
        c = find_cfg(name, mt)
        if not c:
            return ("⚠ конфига нет — создастся при первой генерации",) + (u(),) * 10
        try:
            f = generation_fields_from_config(c, mt, name)
        except Exception as e:
            return (f"ошибка конфига: {e}",) + (u(),) * 10
        seed_val = int(f["seed"]) if f["seed"] is not None else -1
        ms = max(256, min(2240, int(f["max_sequence_length"])))
        return (f"загружено из {c.name}", f["prompt"], f["negative_prompt"], f["num_steps"],
                f["guidance_scale"], f["width"], f["height"], seed_val,
                f["num_images"], mp_html(f["width"], f["height"], mt), ms)

    def update_tokens(p_text, n_text, limit, mt):
        return counter_html(p_text or "", n_text or "", int(limit or 0), mt or "flux2")

    def set_preset(idx, pw, ph, mt):
        vs = [gr.update(variant=("primary" if i == idx else "secondary")) for i in range(4)]
        return (pw, ph, mp_html(pw, ph, mt)) + tuple(vs)

    def init():
        hist = load_history() or [str(ROOT / "models")]
        if FOLDER_OVERRIDE and FOLDER_OVERRIDE not in hist:
            hist.insert(0, FOLDER_OVERRIDE)
        first = FOLDER_OVERRIDE or hist[0]
        names, msg = list_models(first, "flux2")
        m0 = (names or [None])[0]
        cfgs = configs_for(m0, "flux2")
        return (gr.update(choices=hist, value=first),
                gr.update(choices=names, value=m0), msg,
                gr.update(choices=cfgs, value=(cfgs[0] if cfgs else None)))

    refresh.click(on_folder, [folder, mtype], [model, status, cfgsel])
    folder.change(on_folder, [folder, mtype], [model, status, cfgsel])
    mtype.change(on_type, [mtype, folder], [model, status, neg, w8a8, cfgsel])
    model.change(on_model, [model, mtype, steps, cfg_s, tech_mem, prev_vk, max_seq],
                 [status, steps, cfg_s, tech_mem, prev_vk, cfgsel])
    cfg_pull.click(pull_cfg, [model, mtype],
                   [status, prompt, neg, steps, cfg_s, w, h, seed, num_images, mp, max_seq])
    preset_out = [w, h, mp, p34, p11, p169, p916]
    p34.click(lambda mt: set_preset(0, 832, 1216, mt), [mtype], preset_out)
    p11.click(lambda mt: set_preset(1, 1024, 1024, mt), [mtype], preset_out)
    p169.click(lambda mt: set_preset(2, 1344, 768, mt), [mtype], preset_out)
    p916.click(lambda mt: set_preset(3, 768, 1344, mt), [mtype], preset_out)
    w.change(lambda ww, hh, mt: mp_html(ww, hh, mt), [w, h, mtype], [mp])
    h.change(lambda ww, hh, mt: mp_html(ww, hh, mt), [w, h, mtype], [mp])
    dice.click(lambda: -1, None, [seed])
    prompt.change(update_tokens, [prompt, neg, max_seq, mtype], [tok])
    neg.change(update_tokens, [prompt, neg, max_seq, mtype], [tok])
    max_seq.change(update_tokens, [prompt, neg, max_seq, mtype], [tok])
    mtype.change(update_tokens, [prompt, neg, max_seq, mtype], [tok])
    reuse.click(lambda s: int(s) if s is not None and int(s) >= 0 else gr.update(),
                [last_seed], [seed])
    btn.click(generate,
              [mtype, folder, model, prompt, neg, w, h, steps, cfg_s, seed, num_images, w8a8, max_seq, cfgsel],
              [progress, image, gallery, info, last_seed, w, h, mp, log_html],
              concurrency_limit=1, concurrency_id="gpu")
    unload.click(lambda: (_drop_gen(),
                          progress_html(0, "Модель выгружена", "VRAM освобождена", "idle"))[1],
                 None, [progress], concurrency_limit=1, concurrency_id="gpu")
    png_in.change(read_png, [png_in], [png_out, png_state])
    png_apply.click(apply_png, [png_state, mtype],
                    [prompt, neg, w, h, steps, cfg_s, seed, mp])

    def on_w8a8(on, mt):
        if mt != "krea2":
            return gr.update()
        return ("W8A8 ON — нативный FP8 GEMM. Применится при следующей генерации (перезагрузка модели)."
                if on else
                "W8A8 OFF — weight-only: медленно и жадно по VRAM. Следующая генерация перезагрузит модель.")

    w8a8.change(on_w8a8, [w8a8, mtype], [status])

    demo.load(init, None, [folder, model, status, cfgsel])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=7862, inbrowser=True, show_error=True)
