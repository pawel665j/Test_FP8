import os, json, glob
from pathlib import Path
from transformers import AutoTokenizer

REPO = Path(r"S:\test\models\FLUX.2-klein-base-9B")
TE = REPO / "text_encoder"
CACHE = Path(r"C:\Users\Павел\.cache\huggingface\hub")
PROMPT = (Path(r"S:\test\prompt.txt").read_text(encoding="utf-8").rstrip("\n")
          if Path(r"S:\test\prompt.txt").exists()
          else os.environ.get("FLUX_PROMPT", ""))

print("== 1. text_encoder (то, что пайплайн реально грузит) ==")
print("  папка существует:", TE.is_dir())
if TE.is_dir():
    ws = list(TE.glob("**/*.safetensors"))
    gb = sum(p.stat().st_size for p in ws) / 1e9 if ws else 0.0
    print(f"  safetensors: {len(ws)} файлов, {gb:.2f} GB (5-6 = NF4-контейнер как в логе; 16 = BF16)")
    cfg = TE / "config.json"
    if cfg.is_file():
        c = json.loads(cfg.read_text(encoding="utf-8"))
        print("  config:", {k: c.get(k, "—") for k in
              ["model_type", "architectures", "hidden_size", "num_hidden_layers",
               "max_position_embeddings", "vocab_size"]})
    else:
        print("  config.json: НЕТ — лаунчер тянет конфиг откуда-то ещё (откуда? grep ниже)")

print("\n== 2. Токенизаторы: локальный vs кэш — режут ли промпт одинаково ==")
tok_paths = {}
if (REPO / "tokenizer").is_dir(): tok_paths["локальный repo"] = REPO / "tokenizer"
if (REPO / "tokenizer_config.json").is_file(): tok_paths["локальный repo (корень)"] = REPO
for d in CACHE.glob("models--*"):
    if "flux" in d.name.lower() and "klein" in d.name.lower():
        for snap in (d / "snapshots").glob("*"):
            if (snap / "tokenizer" / "tokenizer_config.json").is_file():
                tok_paths[f"кэш {d.name}/{snap.name}"] = snap / "tokenizer"

results = {}
for label, p in tok_paths.items():
    try:
        tok = AutoTokenizer.from_pretrained(str(p), local_files_only=True)
        mm = tok.model_max_length
        ts = getattr(tok, "truncation_side", "?")
        if PROMPT:
            ids = tok.encode(PROMPT)
            tail40 = tok.decode(ids[-40:])
            head40 = tok.decode(ids[:40])
            lost256 = max(0, len(ids) - 256)
            results[label] = (mm, ts, len(ids), head40, tail40, lost256)
            print(f"  [{label}] max={mm} side={ts} pad={tok.pad_token!r}")
            print(f"     len={len(ids)} lost@256={lost256}")
            print(f"     head: {head40!r}")
            print(f"     tail: {tail40!r}")
        else:
            print(f"  [{label}] max={mm} side={ts} (промпт не найден — проверь prompt.txt)")
    except Exception as e:
        print(f"  [{label}] ОШИБКА: {e}")

if len(results) >= 2 and PROMPT:
    keys = list(results)
    a, b = results[keys[0]], results[keys[1]]
    same = (a[2] == b[2] and a[4] == b[4])
    print(f"\n  СОВПАДАЮТ ли токенизаторы? {'ДА — что в кэше, что в repo, промпт режется одинаково' if same else 'НЕТ — лаунчер, грузящий tokenizer из другого места, токенизирует промпт ИНАЧЕ, чем мой дамп. Вердикт про 131072 снят, верить только локальному repo в этой строке'}")
    if not same:
        print(f"     кэш: len={a[2]} tail={a[4]!r}")
        print(f"     repo: len={b[2]} tail={b[4]!r}")