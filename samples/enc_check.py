import os, json, glob
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(r"S:\test")
CACHE = Path(r"C:\Users\Павел\.cache\huggingface\hub")
PROMPT = (Path(r"S:\test\prompt.txt").read_text(encoding="utf-8").rstrip("\n")
          if Path(r"S:\test\prompt.txt").exists()
          else os.environ.get("FLUX_PROMPT", ""))

def find_repos(pattern):
    out = []
    for d in CACHE.glob("models--*"):
        if glob.fnmatch.fnmatch(d.name.lower(), pattern.lower()):
            for snap in (d / "snapshots").glob("*"):
                out.append((d.name, snap, snap / "text_encoder", snap / "tokenizer"))
    return out

repos = [("FLUX2-klein-9B -> пункт меню 1", find_repos("*flux*klein*")),
         ("Krea-2-Turbo  -> пункт меню 2", find_repos("*krea*"))]

print("== 1. Где лежит энкодер ==")
for label, hits in repos:
    if not hits:
        print(f"  {label}: НЕ НАЙДЕН в кэше")
        continue
    for dname, snap, te, tk in hits:
        w = list(te.glob("**/*.safetensors")) if te.is_dir() else []
        gb = sum(p.stat().st_size for p in w) / 1e9 if w else 0.0
        print(f"  {label}: snapshot={snap.name}")
        print(f"    text_encoder/: {'ЕСТЬ ' if te.is_dir() else 'нет'}{len(w)} safetensors, {gb:.2f} GB")
        print(f"    tokenizer/: {'есть' if (tk/'tokenizer_config.json').is_file() else 'НЕТ'}")

print("\n== 2. Что за энкодер и его лимит ==")
for label, hits in repos:
    for dname, snap, te, tk in hits:
        cfg = {}
        if (te / "config.json").is_file():
            try: cfg = json.loads((te / "config.json").read_text(encoding="utf-8"))
            except Exception as e: cfg = {"err": str(e)}
        print(f"  {label} @ {snap.name}")
        print("   config:", {k: cfg.get(k, "—") for k in
              ["model_type", "architectures", "hidden_size", "num_hidden_layers",
               "max_position_embeddings", "vocab_size"]})
        if (tk / "tokenizer_config.json").is_file():
            try:
                tok = AutoTokenizer.from_pretrained(str(tk), local_files_only=True)
                print(f"   tokenizer: max={tok.model_max_length} side={tok.truncation_side} "
                      f"pad={tok.pad_token!r}({tok.pad_token_id})")
                if PROMPT:
                    ids = tok.encode(PROMPT)
                    print(f"   prompt: len={len(ids)}")
                    print(f"     head: {tok.decode(ids[:40])!r}")
                    print(f"     tail: {tok.decode(ids[-40:])!r}")
                    for cap in (256, 512):
                        print(f"     lost if cap={cap}: {max(0, len(ids)-cap)}")
            except Exception as e:
                print(f"   tokenizer: ОШИБКА {e}")

print("\n== 3. S:\\test\\models — не завалялся ли там энкодер ==")
tc = list(ROOT.rglob("tokenizer_config.json"))
te = list(ROOT.rglob("text_encoder/config.json"))
print("  tokenizer_config.json:", [str(p.parent) for p in tc] or "нет")
print("  text_encoder/config.json:", [str(p.parent) for p in te] or "нет")

print("\n== 4. Что реально импортировано в этом venv ==")
import transformers, tokenizers, huggingface_hub, torch
print(f"  transformers {transformers.__version__} | tokenizers {tokenizers.__version__} | "
      f"hf_hub {huggingface_hub.__version__} | torch {torch.__version__}")
