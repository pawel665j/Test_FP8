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
import json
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
from PIL import Image
from config_loader import CONFIGS_DIR, load_config
from app_config import AppConfig
from flux2_generator import Flux2Generator
from krea_generator import KreaGenerator
from main_menu import scan_models_for_menu, load_history

# Tkinter-окно превью в web-UI не нужно — гасим в памяти (файл saves.py не трогаем)
try:
    import saves as _saves
    _saves._PREVIEW.enabled = False
except Exception:
    pass

try:
    import piexif
    import piexif.helper
except ImportError:
    piexif = None

KREA_MAX_MP = float(getattr(KreaGenerator, "MAX_MP", 3.63))   # лимит из krea_generator.py
from config_defaults import PRESETS
NEG_VISIBLE = {"flux2": True, "krea2": False}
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


def find_cfg(model_name: str, mtype: str):
    """Как в консоли: <stem>_config.json → совпадение model_filename → любой по типу."""
    if not CONFIGS_DIR.is_dir():
        return None
    exact = CONFIGS_DIR / f"{Path(model_name).stem}_config.json"
    if exact.is_file():
        return exact
    pat = "flux2" if mtype == "flux2" else "krea"
    fallback = None
    for c in sorted(CONFIGS_DIR.glob("*.json")):
        if "_presets" in c.name:
            continue
        try:
            raw = load_config(c)
        except Exception:
            continue
        if raw.get("model", {}).get("model_filename") == model_name:
            return c
        if fallback is None and pat in c.name.lower():
            fallback = c
    return fallback


# ── Размеры: кратность 64 + лимит как в krea_generator.py ─────────────────────
def fit_size(w, h, mtype):
    # Только сетка ×64 и диапазон слайдеров. Лимит Мп НЕ ужимает — проверяется отдельно.
    w = max(512, min(4096, int(round(int(w) / 64)) * 64))
    h = max(512, min(4096, int(round(int(h) / 64)) * 64))
    return w, h


def over_mp(w, h) -> bool:
    # Бюджет по реальному выделению пайплайна (округление ВВЕРХ до 16), как в krea_generator.
    return (((int(w) + 15) // 16 * 16) * ((int(h) + 15) // 16 * 16)) / 1e6 > KREA_MAX_MP


def mp_text(w, h, mtype):
    mp = int(w) * int(h) / 1e6
    return f"{mp:.2f} Мп / лимит {KREA_MAX_MP:.2f}" + ("  ⛔ превышен — уменьши сам" if over_mp(w, h) else "  ✓")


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
                 + neg_h + f'<div class="s-t2">ФАЙЛЫ</div>{files}'
                 + f'<details class="s-det"><summary>Лог</summary>'
                   f'<pre class="s-log">{html.escape(tail(log))}</pre></details>')


def _err(msg, log=""):
    body = f'<div class="s-dim">{html.escape(msg)}</div>'
    if log:
        body += f'<pre class="s-log">{html.escape(tail(log))}</pre>'
    return (progress_html(0, "Ошибка", "", "err"),
            gr.update(), gr.update(), _card("ERROR", body),
            gr.update(), gr.update(), gr.update(), gr.update())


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
        except Exception:
            pass
        # Принудительно удаляем сам объект, чтобы снять все скрытые ссылки на VAE
        del g

    _GEN["key"] = None

    # 2. Полный сброс кэша загрузчиков (там может застревать VAE/TE от прошлых загрузок)
    try:
        from model_cache import _LOADER_CACHE
        for loader in list(_LOADER_CACHE.values()):
            try:
                loader.unload()
            except Exception:
                pass
        _LOADER_CACHE.clear()
    except Exception:
        pass

    # 3. Агрессивная сборка мусора и синхронизация CUDA перед очисткой кэша аллокатора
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
def generate(mtype, folder, model_name, prompt, neg, w, h, steps, cfg_s, seed, num_images):
    if not model_name:
        yield _err("Выбери модель (🔄)."); return
    model_path = Path(folder) / model_name
    if not model_path.is_file():
        yield _err(f"Файл не найден: {model_path}"); return
    cfg_path = find_cfg(model_name, mtype)
    if cfg_path is None:
        from normalize_configs import auto_create_configs_for_folder
        auto_create_configs_for_folder(folder)      # бутстрап модели, не сессии
        cfg_path = find_cfg(model_name, mtype)
    if cfg_path is None:
        yield _err("Конфиг не создался — смотри консоль: [!] Error processing …"); return
    if not (prompt or "").strip():
        yield _err("Пустой промпт."); return

    w0, h0 = int(w), int(h)
    w, h = fit_size(w0, h0, mtype)
    if over_mp(w, h):
        yield _err(f"Превышен лимит {KREA_MAX_MP:.2f} Мп: {w}×{h} = {w * h / 1e6:.2f} Мп. "
                   f"Уменьши размер сам (например 1920×1856 или 4096×832).")
        return
    notes = []
    if (w, h) != (w0, h0):
        notes.append(f"размер {w0}×{h0} → {w}×{h} (кратно 64)")
    sd = int(seed) if seed is not None and int(seed) >= 0 else random.randint(0, 2**32 - 1)
    if seed is None or int(seed) < 0:
        notes.append(f"seed random → {sd}")
    note = " · ".join(notes)
    n = max(1, int(num_images))

    app_config = AppConfig(str(cfg_path), model_path=str(model_path))
    app_config.raw_config["generation"].update(
        prompt=prompt, negative_prompt=neg or "", width=w, height=h,
        num_steps=int(steps), guidance_scale=float(cfg_s), num_images=n, seed=sd)

    cls = Flux2Generator if mtype == "flux2" else KreaGenerator
    key = (mtype, str(model_path), str(cfg_path))
    st = dict(done=False, err=None, paths=[], seeds=[], pct=0.0, last="")
    buf = _Tee(st)

    def work():
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                gen = _get_gen(key, cls, app_config)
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
           gr.update(value=w), gr.update(value=h), mp_text(w, h, mtype))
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
        yield (progress_html(st["pct"], label, sub, "run"),) + (gr.update(),) * 7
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
           info, seeds[0], gr.update(), gr.update(), gr.update())


# ── PNG info: читаем формат saves.py (чанк "parameters", A1111/Forge) ─────────
def _extract_meta(path):
    im = Image.open(path)
    im.load()
    if "parameters" in im.info:                       # PNG
        return str(im.info["parameters"])
    exif = im.info.get("exif")                        # JPEG/WEBP (piexif UserComment)
    if exif and piexif is not None:
        try:
            d = piexif.load(exif)
            uc = d.get("Exif", {}).get(piexif.ExifIFD.UserComment)
            if uc:
                return piexif.helper.UserComment.load(uc)
        except Exception:
            pass
    c = im.info.get("comment")                        # JPEG fallback без piexif
    if c:
        return c.decode("utf-8", "replace") if isinstance(c, bytes) else str(c)
    txt = {k: v for k, v in im.info.items() if isinstance(v, str) and k != "exif"}
    return json.dumps(txt, ensure_ascii=False, indent=2) if txt else ""


def _parse_a1111(text):
    m = None
    for m in re.finditer(r"^Steps: .+$", text, re.M):  # последняя строка параметров
        pass
    if m is None:
        return None
    head = text[:m.start()].rstrip("\n")
    nm = None
    for nm in re.finditer(r"^Negative prompt:\s?", head, re.M):
        pass
    if nm is not None:
        prompt, neg = head[:nm.start()].rstrip("\n"), head[nm.end():]
    else:
        prompt, neg = head, ""
    out = {"prompt": prompt, "negative_prompt": neg}
    for key, val in re.findall(r"([A-Za-z][A-Za-z ]*?):\s*([^,]+?)(?:,\s|$)", m.group(0)):
        out[key.strip()] = val.strip()
    return out


def read_png(path):
    if not path:
        return "", None
    try:
        raw = _extract_meta(path)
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
        w, h, mpv = ww, hh, mp_text(ww, hh, mtype)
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
  padding:6px 14px!important;
  font-family:"Segoe UI",system-ui,-apple-system,sans-serif!important}
.gradio-container .block{padding:6px 8px!important;margin:0!important;border-radius:10px!important}
.gradio-container .column,.gradio-container .row{gap:8px!important}
.gradio-container .form{gap:0!important;background:transparent!important;border:none!important}
.gradio-container footer{display:none!important}
.gradio-container button.primary{background:linear-gradient(135deg,#0891b2,#65a30d)!important;
  color:#fff!important;border:none!important;font-weight:800!important}
.s-head{font-weight:800;font-size:15px;letter-spacing:.06em;color:#0e7490;padding:2px 2px 6px}
.s-head2{font-weight:800;font-size:12px;letter-spacing:.1em;color:#57534e;
  padding:8px 2px 2px;border-top:1px solid #e7e2d9;margin-top:6px}
.s-card{background:#fff;border:1px solid #e7e2d9;border-radius:10px;padding:10px 12px;color:#1c1917}
.s-t{font-size:11px;font-weight:800;letter-spacing:.14em;color:#0e7490;margin-bottom:6px}
.s-t2{font-size:10.5px;font-weight:800;letter-spacing:.12em;color:#78716c;margin:8px 0 3px}
.s-bar{height:12px;border-radius:6px;background:#eceae3;border:1px solid #e7e2d9;overflow:hidden}
.s-fill{height:100%;transition:width .4s ease}
.s-fill.idle{background:#d6d0c4}
.s-fill.run{background:linear-gradient(90deg,#0891b2,#65a30d)}
.s-fill.ok{background:#16a34a}
.s-fill.err{background:#dc2626}
.s-row{display:flex;justify-content:space-between;font-size:13px;margin-top:5px;color:#1c1917}
.s-dim{color:#78716c;font-size:12px;margin-top:3px;word-break:break-word}
.s-kv{display:flex;justify-content:space-between;gap:10px;font-size:13px;
  padding:3px 0;border-top:1px dashed #eceae3}
.s-kv span{color:#57534e}
.s-kv b{color:#1c1917;text-align:right;word-break:break-all}
.s-pre{font-size:12.5px;background:#faf9f6;border:1px solid #eceae3;border-radius:8px;
  padding:6px 8px;white-space:pre-wrap;word-break:break-word;max-height:80px;overflow:auto;color:#1c1917}
.s-mono{font-family:"Cascadia Code",Consolas,monospace;font-size:11.5px;color:#44403c;word-break:break-all}
.s-note{font-size:12px;color:#92400e;background:#fffbeb;border:1px solid #fde68a;
  border-radius:8px;padding:4px 8px;margin-bottom:6px}
.s-log{font-family:"Cascadia Code",Consolas,monospace;font-size:11.5px;background:#faf9f6;
  border:1px solid #eceae3;border-radius:8px;padding:6px 8px;max-height:140px;overflow:auto;
  white-space:pre-wrap;word-break:break-word;margin:4px 0 0;color:#292524}
.s-det summary{cursor:pointer;color:#0e7490;font-size:12px;font-weight:700;padding:4px 0}
.s-info{max-height:260px;overflow:auto}
.s-status .wrap,.s-status input{min-height:32px!important;font-size:12.5px!important}
"""

theme = gr.themes.Base(primary_hue="cyan", neutral_hue="stone").set(
    body_background_fill="#f6f5f1", body_background_fill_dark="#f6f5f1",
    body_text_color="#1c1917", body_text_color_dark="#1c1917",
    body_text_color_subdued="#57534e", body_text_color_subdued_dark="#57534e",
    block_background_fill="#ffffff", block_background_fill_dark="#ffffff",
    block_border_color="#e7e2d9", block_border_color_dark="#e7e2d9",
    block_label_background_fill="#ffffff", block_label_background_fill_dark="#ffffff",
    block_label_text_color="#57534e", block_label_text_color_dark="#57534e",
    border_color_primary="#e7e2d9", border_color_primary_dark="#e7e2d9",
    input_background_fill="#faf9f6", input_background_fill_dark="#faf9f6",
    input_border_color="#d6d0c4", input_border_color_dark="#d6d0c4",
    button_primary_background_fill="linear-gradient(135deg,#0891b2,#65a30d)",
    button_primary_background_fill_dark="linear-gradient(135deg,#0891b2,#65a30d)",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    button_secondary_background_fill="#ffffff", button_secondary_background_fill_dark="#ffffff",
    button_secondary_text_color="#1c1917", button_secondary_text_color_dark="#1c1917",
    button_secondary_border_color="#d6d0c4", button_secondary_border_color_dark="#d6d0c4",
    block_padding="8px 10px", layout_gap="8px", form_gap_width="0px")

with gr.Blocks(theme=theme, css=CSS, title="FP8 Simple") as demo:
    gr.HTML('<div class="s-head">FP8 SIMPLE · FLUX2 / KREA2 · Blackwell sm_120</div>')
    with gr.Row():
        mtype = gr.Radio([("FLUX2", "flux2"), ("KREA2", "krea2")], value="flux2",
                         label="Модель", container=False, scale=0, min_width=210)
        folder = gr.Dropdown([], label="Папка моделей (.model_history.json)",
                             scale=2, allow_custom_value=True)
        model = gr.Dropdown([], label="Чекпоинт", scale=3)
        refresh = gr.Button("🔄", scale=0, min_width=52)
    status = gr.Textbox(value="", label=None, interactive=False, lines=1,
                        max_lines=1, elem_classes=["s-status"])

    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(label="Промпт", lines=4, placeholder="Опиши сцену…")
            neg = gr.Textbox(label="Негативный промпт", lines=2, visible=True)
            with gr.Row():
                seed = gr.Number(value=-1, label="Seed (-1 = random)", precision=0, scale=4)
                dice = gr.Button("🎲", scale=0, min_width=50)
                reuse = gr.Button("♻️", scale=0, min_width=50)
            with gr.Row():
                steps = gr.Slider(1, 100, 28, step=1, label="Steps")
                num_images = gr.Slider(1, 8, 1, step=1, label="Кадры")
            cfg_s = gr.Slider(0, 20, 3.5, step=0.1, label="CFG")
            with gr.Row():
                w = gr.Slider(512, 4096, 832, step=64, label="Ширина (×64)")
                h = gr.Slider(512, 4096, 1216, step=64, label="Высота (×64)")
                mp = gr.Textbox(value=mp_text(832, 1216, "flux2"), label="Мп",
                                interactive=False, lines=1, max_lines=1, scale=1)
            with gr.Row():
                btn = gr.Button("🚀 Генерация", variant="primary", size="lg", scale=4)
                unload = gr.Button("🧹 Выгрузить", scale=1)
            gr.HTML('<div class="s-head2">PNG INFO — перетащи изображение или вставь (Ctrl+V)</div>')
            with gr.Row():
                png_in = gr.Image(label="Изображение", type="filepath",
                                  sources=["upload", "clipboard"], height=200, scale=1)
                with gr.Column(scale=1):
                    png_out = gr.Textbox(label="Метаданные (parameters)", lines=6,
                                         interactive=False, show_copy_button=True)
                    png_apply = gr.Button("⤴️ В поля генерации", size="sm")
        with gr.Column(scale=1):
            progress = gr.HTML(progress_html())
            image = gr.Image(label="Результат", type="filepath", height=380,
                             show_download_button=True)
            gallery = gr.Gallery(label="Все кадры", visible=False, columns=4,
                                 height=100, object_fit="cover")
            info = gr.HTML(_card("ИНФО О ГЕНЕРАЦИИ",
                                 '<div class="s-dim">Параметры появятся после первого запуска.</div>'),
                           elem_classes=["s-info"])



    last_seed = gr.State(-1)
    png_state = gr.State(None)

    def on_folder(f, mt):
        names, msg = list_models(f, mt)
        return gr.update(choices=names, value=(names or [None])[0]), msg

    def on_type(mt, f):
        p = PRESETS.get(mt, PRESETS["other"])
        names, msg = list_models(f, mt)
        return (gr.update(choices=names, value=(names or [None])[0]), msg,
                p["num_steps"], p["guidance_scale"], gr.update(visible=NEG_VISIBLE.get(mt, False)),
                p["width"], p["height"], mp_text(p["width"], p["height"], mt))

    def on_model(name, mt):
        if not name:
            return "—"
        c = find_cfg(name, mt)
        return f"конфиг: {c.name}" if c else "⚠ конфига нет — запусти консоль (run.bat) один раз"

    def init():
        hist = load_history() or [str(ROOT / "models")]
        if FOLDER_OVERRIDE and FOLDER_OVERRIDE not in hist:
            hist.insert(0, FOLDER_OVERRIDE)
        first = FOLDER_OVERRIDE or hist[0]
        names, msg = list_models(first, "flux2")
        return (gr.update(choices=hist, value=first),
                gr.update(choices=names, value=(names or [None])[0]), msg)

    refresh.click(on_folder, [folder, mtype], [model, status])
    folder.change(on_folder, [folder, mtype], [model, status])
    mtype.change(on_type, [mtype, folder], [model, status, steps, cfg_s, neg, w, h, mp])
    model.change(on_model, [model, mtype], [status])
    w.change(lambda ww, hh, mt: mp_text(ww, hh, mt), [w, h, mtype], [mp])
    h.change(lambda ww, hh, mt: mp_text(ww, hh, mt), [w, h, mtype], [mp])
    dice.click(lambda: random.randint(0, 2**32 - 1), None, [seed])
    reuse.click(lambda s: int(s) if s is not None and int(s) >= 0 else gr.update(),
                [last_seed], [seed])
    btn.click(generate,
              [mtype, folder, model, prompt, neg, w, h, steps, cfg_s, seed, num_images],
              [progress, image, gallery, info, last_seed, w, h, mp],
              concurrency_limit=1, concurrency_id="gpu")
    unload.click(lambda: (_drop_gen(),
                          progress_html(0, "Модель выгружена", "VRAM освобождена", "idle"))[1],
                 None, [progress], concurrency_limit=1, concurrency_id="gpu")
    png_in.change(read_png, [png_in], [png_out, png_state])
    png_apply.click(apply_png, [png_state, mtype],
                    [prompt, neg, w, h, steps, cfg_s, seed, mp])
    demo.load(init, None, [folder, model, status])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=7862, inbrowser=True, show_error=True)