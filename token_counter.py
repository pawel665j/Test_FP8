#!/usr/bin/env python3
r"""token_counter.py — онлайн-счётчик токенов промпта для FP8 Simple (FLUX2 / KREA2).

Отдельный лёгкий модуль: не импортирует torch и не грузит веса — поднимает только
токенизатор (Qwen3 для FLUX2, Qwen3-VL для KREA2) из локальной папки модели.

Использование как модуль:
    from token_counter import count_tokens, counter_html
    n = count_tokens("кот в шляпе", "flux2")
    html = counter_html(prompt, neg, max_seq, mtype)

CLI:
    python token_counter.py "текст промпта" [--mtype flux2|krea2] [--limit 512] [--neg "…"]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
_TOKENIZERS: dict = {}


def _find_tokenizer_dir(mtype: str):
    """Ищет папку с tokenizer.json для FLUX2 или KREA2: локальные модели, затем HF-кэш."""
    mtype = "krea2" if mtype == "krea2" else "flux2"
    pats = ("*FLUX.2*", "*flux.2*", "*FLUX*") if mtype == "flux2" else ("*Krea*", "*krea*")
    bases = [MODELS_DIR, MODELS_DIR.parent, Path.home() / ".cache" / "huggingface" / "hub"]
    for pat in pats:
        for base in bases:
            try:
                if not base.exists():
                    continue
                for d in sorted(base.glob(pat)):
                    t = d / "tokenizer"
                    if (t / "tokenizer.json").is_file():
                        return t
                    snap = d / "snapshots"
                    if snap.is_dir():
                        for s in snap.iterdir():
                            t2 = s / "tokenizer"
                            if (t2 / "tokenizer.json").is_file():
                                return t2
            except Exception:
                pass
    try:
        for p in MODELS_DIR.rglob("tokenizer.json"):
            low = str(p).lower()
            if (mtype == "flux2" and "flux" in low) or (mtype == "krea2" and "krea" in low):
                return p.parent
    except Exception:
        pass
    return None


def get_tokenizer(mtype: str = "flux2"):
    """Ленивая загрузка и кэширование токенизатора (None — если недоступен)."""
    mtype = "krea2" if mtype == "krea2" else "flux2"
    if mtype in _TOKENIZERS:
        return _TOKENIZERS[mtype]
    tok = None
    d = _find_tokenizer_dir(mtype)
    if d is not None:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(d), local_files_only=True, use_fast=True)
        except Exception as e:
            print(f"[token_counter] токенизатор {mtype} не загружен: {e}", file=sys.stderr)
            tok = None
    _TOKENIZERS[mtype] = tok
    return tok


def _estimate(text: str) -> int:
    t = (text or "").strip()
    if not t:
        return 0
    return max(1, int(math.ceil(len(t) / 3.2)))


def count_tokens(text: str, mtype: str = "flux2") -> int:
    """Число токенов текста (как pipe.tokenizer(prompt)['input_ids']); при сбое — оценка."""
    if not text or not text.strip():
        return 0
    tok = get_tokenizer(mtype)
    if tok is None:
        return _estimate(text)
    try:
        return len(tok(text)["input_ids"])
    except Exception:
        return _estimate(text)


def counter_html(prompt: str, neg: str = "", limit: int = 0, mtype: str = "flux2") -> str:
    """Компактный бейдж-счётчик в углу поля промпта: «128 / 512 ток.» (негатив — в подсказке)."""
    p = count_tokens(prompt or "", mtype)
    n = count_tokens(neg or "", mtype)
    lim = int(limit or 0)
    over = lim > 0 and p > lim
    cls = "s-tok bad" if over else "s-tok"
    txt = f'<b>{p}</b>' + (f' / {lim}' if lim else '') + ' ток.' + (' ⛔' if over else '')
    return f'<span class="{cls}" title="Негатив: {n} ток.">{txt}</span>'


def main(argv=None):
    ap = argparse.ArgumentParser(description="Счётчик токенов промпта (FLUX2 / KREA2)")
    ap.add_argument("text", nargs="?", default="", help="текст промпта")
    ap.add_argument("--mtype", default="flux2", choices=["flux2", "krea2"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--neg", default="")
    a = ap.parse_args(argv)
    tok = get_tokenizer(a.mtype)
    print(f"Токенизатор: {'найден' if tok else 'недоступен (оценка)'} · режим {a.mtype}")
    print(f"Промпт: {count_tokens(a.text, a.mtype)} ток." + (f" / лимит {a.limit}" if a.limit else ""))
    if a.neg:
        print(f"Негатив: {count_tokens(a.neg, a.mtype)} ток.")
    print(counter_html(a.text, a.neg, a.limit, a.mtype))


if __name__ == "__main__":
    main()
