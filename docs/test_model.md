# Нитка 4: Тест модели — probe safetensors + вердикт

## Схематично

```
main_menu.py
  │
  ├─ run_model_single() → probe_one(model_path) — pre-flight перед генерацией
  │
  └─ пункт меню "3" → model_test.run_model_test(SESSION_MODEL_DIR)   (model_test.py:402)
      │
      ├─ 1: probe_one(path) → полный отчёт + вердикт                  (model_test.py:299)
      │   ├─ probe_file(path, detect=True) → entry (model_type, quantization, gb_by_dtype)
      │   ├─ read_header(path) → safetensors заголовок
      │   ├─ classify_quant_recipe(hdr) → nvfp4 / fp8_tensorwise / fp8_plain
      │   ├─ detect_model_format(path) → compute dtype (BF16/FP16/FP32)
      │   └─ print_entry(entry, recipes, fmt, model_dir) → вердикт + VRAM + repo check
      │
      ├─ 2: probe_batch(files) → таблица всех файлов + probe_report.json   (model_test.py:341)
      │   ├─ _list_safetensors(root) — рекурсивный rglob("*.safetensors")
      │   ├─ probe_file(f, detect=True) для каждого
      │   └─ _save_report(report) → probe_report.json (в текущей рабочей папке)
      │
      ├─ 3: gpu_test() → FP8 scaled_mm тест                        (model_test.py:368)
      │   └─ probe_gpu(dev) → tensorwise / rowwise / bias + NVFP4/MXFP8 пробы
      │
      └─ 4: full_audit(root) → файлы + GPU → JSON                  (model_test.py:388)
          ├─ probe_batch(files, save=False)
          ├─ gpu_test()
          └─ _save_report(report, "probe_report.json")
```

---

## 1. Вход: меню и командная строка

**Меню:** `main_menu.py` (консольный режим, пункт 3):

```python
from model_test import run_model_test
run_model_test(SESSION_MODEL_DIR)
```

**CLI:**
```powershell
.venv\Scripts\python.exe model_test.py S:/test/models/checkpoints
```
(аргумент — папка с моделями; без аргумента спросит путь).

**Pre-flight:** в `main_menu.py::run_model_single()` перед выбором конфига:
```python
section("PRE-FLIGHT VERDICT", "🔬")
from model_test import probe_one
probe_one(model_path)
```

---

## 2. Меню теста: `model_test.run_model_test()`

**Путь:** `model_test.py:402`

```python
def run_model_test(models_dir=None):
    banner("🔬 ТЕСТ МОДЕЛИ — PROBE SAFETENSORS")
    if models_dir is None:
        models_dir = input("  Путь к папке с моделями: ").strip().strip('"')
    root = Path(models_dir)
    if not root.is_dir():
        error(f"Папка не найдена: {root}")
        return
    while True:
        section("ТЕСТ МОДЕЛИ", "🔬")
        print("  1 - Probe одного файла (полный отчёт + вердикт)")
        print("  2 - Probe всех файлов (таблица + JSON)")
        print("  3 - GPU FP8 тест (scaled_mm)")
        print("  4 - Полный аудит (файлы + GPU) + JSON")
        print("  0 - Назад")
        ch = input("  Выбор: ").strip()
        if ch == "1":
            files = _list_safetensors(root)   # rglob("*safetensors"), 1-based нумерация
            p = _pick_file(files)             # показывает имя, размер GB и model_type
            if p:
                probe_one(p)
        elif ch == "2":
            probe_batch(_list_safetensors(root))
        elif ch == "3":
            gpu_test()
        elif ch == "4":
            full_audit(root)
        elif ch == "0":
            break
```

---

## 3. Probe одного файла: `model_test.probe_one()`

**Путь:** `model_test.py:299`

```python
def probe_one(path: Path):
    t0 = time.perf_counter()
    entry = probe_file(Path(path), detect=True)  # fingerprint + rules
    hdr = read_header(Path(path))
    hdr.pop("__metadata__", None)
    recipes, _ = classify_quant_recipe(hdr)       # nvfp4 / fp8 / plain
    fmt = detect_model_format(Path(path))         # compute dtype
    print_entry(entry, recipes, fmt, Path(path).parent)
    timing("probe", time.perf_counter() - t0)
    return entry
```

**Вход:** `path` (Path к `.safetensors`).
**Выход:** `entry` (dict: name, path, disk_gb, tensors, dtypes, gb_by_dtype, prefixes, scale_keys_*, largest, model_type, quantization, quant_passport, evidence).

---

## 4. Вердикт: `model_test.print_entry()`

**Путь:** `model_test.py:241`

```python
def print_entry(entry: dict, recipes: Counter, fmt: tuple, model_dir=None):
    section(f"PROBE: {entry['name']}", "🔬")
    # Архитектура: model_type + evidence.source (rules / legacy_keys / ...)
    # Квантизация по dtype + рецепты из classify_quant_recipe
    # DTYPE, GB по dtype, scale-ключи, top-3 крупнейших тензора
    # Compute dtype из detect_model_format
    separator()
    v = LOADER_MAP.get(mt)
    if v:
        cprint(f"  ▶ Загрузчик: {v['loader']}", Colors.BRIGHT_CYAN)
        cprint(f"  ▶ Пайплайн:  {v['pipeline']}", Colors.BRIGHT_CYAN)
        cprint(f"  ▶ Text Enc:  {v['te']}", Colors.BRIGHT_CYAN)
        if v["note"]:
            warning(v["note"])
    else:
        info("Загрузчик: нет рецепта для этой архитектуры — сверьтесь с diffusers.")

    bf16 = estimate_bf16_gb(entry)
    if bf16 > 15.9:
        warning(f"≈ {bf16:.1f} GB в BF16 > 15.9 GB → НЕ влезет в одну 16GB карту.")
        if quant == "fp8":
            info("Решение: enable_layerwise_casting(storage=fp8, compute=bf16) ... или разнести transformer/TE по 2 GPU.")
    else:
        success(f"≈ {bf16:.1f} GB в BF16 — влезает в 16 GB.")

    # Repo Check: локальная папка приоритетнее HF-кэша
    repos = _repo_for(entry.get("name", ""), mt) if mt == "flux2" else (
        [HF_REPO_MAP[mt]] if mt in HF_REPO_MAP else [])
    for repo in repos:
        if print_repo_status(repo, model_dir):
            break
```

### Вердикт-карта: `LOADER_MAP`

**Путь:** `model_test.py:81`

| Ключ | loader | pipeline | te | note |
|------|--------|----------|----|------|
| `flux2` | `Blackwell: flux2_fp8_native.load_transformer_fp8() (FP8 native scaled_mm); fallback: convert FP8→BF16 + from_config + load_state_dict(assign=True) + enable_layerwise_casting(fp8, bf16)` | `Flux2KleinPipeline` | `Qwen3-8B (NF4)` | `НЕ FluxTransformer2DModel — это класс FLUX.1, упадёт KeyError 'time_in.in_layer.bias'.` |
| `flux` | `FluxTransformer2DModel.from_single_file` | `FluxPipeline` | `CLIP-L + T5-XXL` | FLUX.1 dev/schnell |
| `krea2` | `Krea2Transformer2DModel + load_krea2_native() (single-file, W8A8 / plain)` | `Krea2Pipeline` | `Qwen3-VL-4B (BF16)` | `Сигнатура: txtfusion. + last.modulation. (RULES); VAE/TE — GPU1, transformer — GPU0.` |
| `sdxl` | `StableDiffusionXLPipeline.from_single_file` | `SDXL` | `CLIP-L + CLIP-G` | — |
| `sd15` | `StableDiffusionPipeline.from_single_file` | `SD 1.5` | `CLIP-L` | — |
| `sd3` | `StableDiffusion3Pipeline` | `SD3` | `CLIP-L/G + T5` | — |
| `qwen_image` | `QwenImagePipeline` | `Qwen-Image` | `Qwen2.5-VL` | — |
| `flux3` | `experimental` | `—` | `—` | FLUX.3 — поддержка свежая |

> `LOADER_MAP` — справочные строки для вывода вердикта в `print_entry()`; на выбор загрузчика и генерацию они не влияют. Актуальные значения:
> - FLUX.2 на Blackwell — `flux2_fp8_native.load_transformer_fp8()` (FP8 native `_scaled_mm`), fallback — `enable_layerwise_casting(fp8, bf16)`;
> - Krea2 — `Krea2Transformer2DModel` + `load_krea2_native()` (W8A8/plain), правило `RULES`: `txtfusion.` + `last.modulation.` (см. `search.md`).

---

## 5. Классификация квантизации: `classify_quant_recipe()`

**Путь:** `model_test.py:153`

```python
def classify_quant_recipe(hdr: dict):
    """nvfp4 (U8 + weight_scale + weight_scale_2) / fp8_tensorwise (F8 + scale) /
    fp8_plain (F8 без scale) / plain_<dtype>. Возвращает (Counter, examples)."""
    recipes, examples = Counter(), {}
    for key, t in hdr.items():
        if not isinstance(t, dict) or not key.endswith(".weight"):
            continue
        base = key[:-len("weight")]
        ws, ws2 = hdr.get(base + "weight_scale"), hdr.get(base + "weight_scale_2")
        dt = t.get("dtype")
        if dt == "U8" and ws and ws2:
            r = "nvfp4"
        elif dt == "F8_E4M3" and ws and not ws2:
            r = "fp8_tensorwise"
        elif dt in ("F8_E4M3", "F8_E5M2"):
            r = "fp8_plain"
        else:
            r = f"plain_{dt}"
        recipes[r] += 1
        examples.setdefault(r, key)
    return recipes, examples
```

---

## 6. VRAM estimate: `estimate_bf16_gb()`

**Путь:** `model_test.py:176`

```python
def estimate_bf16_gb(entry: dict) -> float:
    """Оценка VRAM весов в BF16 по dtype-разбивке.

    gb_by_dtype: {"F8_E4M3": 12.24, "BF16": 0.1} → params = sum(gb / bytes_per_elem) * 2
    """
    BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1,
             "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8}
    total_params_gb = 0.0
    for dt, gb in entry.get("gb_by_dtype", {}).items():
        bpe = BYTES.get(dt, 2)
        params_gb = gb / bpe
        if dt == "U8" and entry.get("quant_recipe", {}).get("nvfp4"):
            params_gb *= 2  # nvfp4: U8 упакован
        total_params_gb += params_gb
    return total_params_gb * 2  # BF16 = 2 байта на параметр
```

---

## 7. Проверка репозитория и HF-кэша

### Локальная папка приоритетнее кэша

**Путь:** `model_test.py:31-77`

```python
_LOCAL_NEED_CFG = ("model_index.json", "transformer/config.json", "text_encoder/config.json",
                   "vae/config.json", "tokenizer/tokenizer_config.json",
                   "scheduler/scheduler_config.json")
_LOCAL_NEED_WEIGHTS = ("vae", "text_encoder")   # transformer берётся из single-file

def _local_repo(models_dir: Path, repo_id: str):
    """Тот же порядок поиска, что в генераторе."""
    name = repo_id.split("/")[-1]
    for cand in (models_dir.parent / name, models_dir / name):
        if (cand / "model_index.json").exists() or (cand / "transformer" / "config.json").exists():
            return cand
    return None

def print_repo_status(repo_id: str, models_dir=None) -> bool:
    """True = компоненты найдены. Локальная папка приоритетнее hub-кэша."""
    if models_dir is not None:
        local = _local_repo(Path(models_dir), repo_id)
        if local is not None:
            miss = _repo_missing(local)     # конфиги + *.safetensors в vae/ и text_encoder/
            if miss: warning(...); return False
            success(f"✅ Локальная папка: {local} — offline готов"); return True
    cache = check_hf_cache(repo_id)
    ...
```

- `_repo_for(name, mt)`: для `flux2` возвращает список из двух репо — в зависимости от `"base"` в имени файла (`FLUX.2-klein-base-9B` / `FLUX.2-klein-9B`), проверяет первый готовый; для остальных — `[HF_REPO_MAP[mt]]`.
- `HF_REPO_MAP` (`model_test.py:143`): `flux2` → `black-forest-labs/FLUX.2-klein-9B`, `flux` → `black-forest-labs/FLUX.1-dev`, `sdxl` → `stabilityai/stable-diffusion-xl-base-1.0`, `sd15` → `runwayml/stable-diffusion-v1-5`, `sd3` → `stabilityai/stable-diffusion-3.5-large`. Для `krea2` записи нет → repo-check для krea2 не выполняется.

### HF cache check: `check_hf_cache()`

**Путь:** `model_test.py:195`

```python
def check_hf_cache(repo_id: str) -> dict:
    """Есть ли в кэше HF конфиги репо (для offline from_pretrained). Без сети."""
    from huggingface_hub import try_to_load_from_cache
    need = [
        "model_index.json",
        "transformer/config.json",
        "text_encoder/config.json",
        "vae/config.json",
        "tokenizer/tokenizer_config.json",
        "scheduler/scheduler_config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "text_encoder/model.safetensors.index.json",
    ]
    return {f: isinstance(try_to_load_from_cache(repo_id, f), str) for f in need}
```

---

## 8. Batch probe: `model_test.probe_batch()`

**Путь:** `model_test.py:341`

```python
def probe_batch(files, save=True):
    if not files:
        warning("Нет .safetensors в папке.")
        return {"files": []}
    section(f"BATCH PROBE: {len(files)} файлов", "📚")
    report = {"files": []}
    for f in files:
        try:
            e = probe_file(f, detect=True)
            hdr = read_header(f); hdr.pop("__metadata__", None)
            rec, _ = classify_quant_recipe(hdr)
            e["quant_recipe"] = dict(rec)
            report["files"].append(e)
            # строка таблицы: ФАЙЛ | GB | TYPE | QUANT | RECIPE
        except Exception as ex:
            error(f"SKIP {f.name}: {type(ex).__name__}: {str(ex)[:80]}")
    if save:
        _save_report(report)        # probe_report.json в CWD
    return report
```

`_list_safetensors(root)` (`model_test.py:311`) обходит папку рекурсивно (`root.rglob("*.safetensors")`), сортирует по `resolve()` и убирает дубликаты.

---

## 9. GPU FP8 тест: `model_test.gpu_test()`

**Путь:** `model_test.py:368`

```python
def gpu_test():
    import torch
    if not torch.cuda.is_available():
        error("CUDA недоступна."); return {}
    section("GPU FP8 TEST (scaled_mm)", "🎮")
    out = {}
    for i in range(torch.cuda.device_count()):
        dev = f"cuda:{i}"
        r = probe_gpu(dev)            # model_probe.py:513
        out[dev] = r
        info(f"{dev}: {r['gpu']}  {r['cap']}  torch {r['torch']}")
        for tag, res in r["scaled_mm"].items():
            success(f"  {tag}: OK") if res == "OK" else error(f"  {tag}: {res}")
    return out
```

`probe_gpu(dev)` проверяет `torch._scaled_mm`:
- `tensorwise` (scale_a, scale_b — скаляры),
- `rowwise` (scale_a[M,1], scale_b[1,N]),
- `tensorwise_bias`,
- флаги `has_float4_e2m1fn_x2`, `has_float8_e8m0fnu`, `has_scaled_mm_v2`,
- `nvfp4_block16` (block-scaled FP4, sm_120),
- `mxfp8_block32_TN` (MXFP8 block32, E8M0 scales).

---

## 10. Полный аудит: `full_audit()`

**Путь:** `model_test.py:388`

```python
def full_audit(root: Path):
    report = probe_batch(_list_safetensors(root), save=False)
    report["gpu"] = gpu_test()
    _save_report(report)        # probe_report.json
```

---

## Ключевые точки

| # | Модуль | Функция | Что делает |
|---|--------|---------|-----------|
| 1 | `main_menu.py` | `run_model_test()` | Точка входа из консольного меню (пункт 3) |
| 2 | `model_test.py` | `run_model_test()` (402) | Меню теста: 1/2/3/4/0 |
| 3 | `model_test.py` | `probe_one()` (299) | Полный отчёт одного файла |
| 4 | `model_test.py` | `print_entry()` (241) | Вердикт: LOADER_MAP + VRAM estimate + repo check |
| 5 | `model_test.py` | `classify_quant_recipe()` (153) | nvfp4 / fp8_tensorwise / fp8_plain / plain_dt |
| 6 | `model_test.py` | `estimate_bf16_gb()` (176) | Оценка VRAM в BF16 |
| 7 | `model_test.py` | `check_hf_cache()` (195) / `print_repo_status()` (55) | Локальная папка → HF-кэш |
| 8 | `model_test.py` | `probe_batch()` (341) | Таблица всех файлов + `probe_report.json` |
| 9 | `model_test.py` | `gpu_test()` (368) | FP8 scaled_mm тест |
| 10 | `model_detector.py` | `probe_file()` | Fingerprint + rules + quantization |
| 11 | `model_detector.py` | `probe_gpu()` | scaled_mm + NVFP4/MXFP8 пробы |

---

## Импортная цепочка

```
model_test.py
  ├─ from colors import section, info, warning, success, error, timing,
  │                    separator, file_saved, cprint, banner, Colors
  ├─ from model_detector import probe_file, probe_gpu, detect_model_format,
  │                            read_header, detect_model_type
  ├─ from huggingface_hub import try_to_load_from_cache (в check_hf_cache)
  └─ from pathlib import Path
```

---

## Передача данных

| Шаг | Откуда | Куда | Что передаётся | Тип |
|-----|--------|------|---------------|-----|
| 1 | main_menu | run_model_test | models_dir | str |
| 2 | run_model_test | probe_one | path | Path |
| 3 | probe_one | probe_file | path, detect=True | Path, bool |
| 4 | probe_one | classify_quant_recipe | hdr | dict |
| 5 | probe_one | detect_model_format | path | Path |
| 6 | probe_one | print_entry | entry, recipes, fmt, model_dir | dict, Counter, tuple, Path |
| 7 | print_entry | estimate_bf16_gb | entry | dict |
| 8 | print_entry | print_repo_status | repo_id, model_dir | str, Path |
| 9 | print_repo_status | check_hf_cache | repo_id | str |

---

## Точки разветвления

### 1. Архитектура unknown
```python
mt = entry.get("model_type", "unknown")
if mt != "unknown":
    success(f"Архитектура: {mt}")
else:
    warning("Архитектура: unknown (fingerprint не сработал)")
```

### 2. VRAM > 16GB
```python
if bf16 > 15.9:
    warning(f"≈ {bf16:.1f} GB в BF16 > 15.9 GB → НЕ влезет в одну 16GB карту.")
    if quant == "fp8":
        info("Решение: enable_layerwise_casting(storage=fp8, compute=bf16) ...")
```

### 3. Repo check: локальная папка vs HF-кэш
```python
local = _local_repo(Path(models_dir), repo_id)
if local is not None:
    # проверка _repo_missing(local) → offline готов / чего не хватает
else:
    cache = check_hf_cache(repo_id)
    # missing → предупреждение; иначе offline готов
```

### 4. Quant recipe
```python
if dt == "U8" and ws and ws2:
    r = "nvfp4"
elif dt == "F8_E4M3" and ws and not ws2:
    r = "fp8_tensorwise"
elif dt in ("F8_E4M3", "F8_E5M2"):
    r = "fp8_plain"
else:
    r = f"plain_{dt}"
```

---

## Зависимости

| Модуль | Зачем | Кто вызывает |
|--------|-------|-------------|
| `model_detector.py` | probe_file, probe_gpu, detect_model_format, read_header, detect_model_type | probe_one, probe_batch, gpu_test, _pick_file |
| `huggingface_hub` | try_to_load_from_cache | check_hf_cache |
| `colors.py` | section, info, warning, success, error, timing, ... | print_entry, probe_one, gpu_test, ветки |

---

## Цикл жизни

```
main_menu.py::main()
  │
  ├─ (консоль) пункт 3 → run_model_test(models_dir)
  │   │
  │   ├─ 1: probe_one(path) → полный отчёт + вердикт
  │   ├─ 2: probe_batch(files) → таблица + JSON
  │   ├─ 3: gpu_test() → FP8 scaled_mm
  │   └─ 4: full_audit(root) → файлы + GPU → JSON
  │
  └─ run_model_single() (пункт 1/2) → probe_one(model_path) → pre-flight verdict
      │
      ├─ fingerprint → model_type
      ├─ classify_quant_recipe → nvfp4/fp8/plain
      ├─ estimate_bf16_gb → VRAM estimate
      └─ print_repo_status → локальная папка / HF-кэш
```

**Pre-flight verdict** вызывается перед каждой генерацией (пункт 1/2 меню) и показывает архитектуру, квантизацию, вердикт, VRAM-оценку и готовность компонентов репо.
