# Нитка 4: Тест модели — probe safetensors + вердикт

## Схематично

```
main_menu.py
  │
  ├─ run_model_single() → выбор "3" → run_model_test(models_dir)
  │   │
  │   └─ model_test.run_model_test(models_dir)
  │       │
  │       ├─ 1: probe_one(path) → полный отчёт + вердикт
  │       │   ├─ probe_file(path, detect=True) → entry (model_type, quantization, gb_by_dtype)
  │       │   ├─ read_header(path) → safetensors заголовок
  │       │   ├─ classify_quant_recipe(hdr) → nvfp4 / fp8_tensorwise / fp8_plain
  │       │   ├─ detect_model_format(path) → compute dtype (BF16/FP16/FP32)
  │       │   └─ print_entry(entry, recipes, fmt) → вердикт + VRAM + HF cache
  │       │
  │       ├─ 2: probe_batch(files) → таблица всех файлов + JSON
  │       │   ├─ probe_file(f, detect=True) для каждого
  │       │   └─ _save_report(report) → probe_report.json
  │       │
  │       ├─ 3: gpu_test() → FP8 scaled_mm тест
  │       │   └─ probe_gpu(dev) → tensorwise/rowwise/bias
  │       │
  │       └─ 4: full_audit(root) → файлы + GPU → JSON
  │           ├─ probe_batch(files, save=False)
  │           └─ gpu_test()
  │
  └─ (в генерации) probe_one(model_path) → pre-flight verdict перед запуском
```

---

## 1. Вход: `main_menu.py::run_model_single()` — пункт 3

**Путь:** `main_menu.py:610`

```python
if choice == "3":
    from model_test import run_model_test
    run_model_test(SESSION_MODEL_DIR)
```

**Также вызывается из:** `run_model_single()` перед запуском генерации:
```python
section("PRE-FLIGHT VERDICT", "🔬")
from model_test import probe_one
probe_one(model_path)
```

---

## 2. Меню теста: `model_test.run_model_test()`

**Путь:** `model_test.py:365`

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
            files = _list_safetensors(root)
            p = _pick_file(files)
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

**Путь:** `model_test.py:277`

```python
def probe_one(path: Path):
    t0 = time.perf_counter()
    entry = probe_file(Path(path), detect=True)  # fingerprint + rules
    hdr = read_header(Path(path))
    hdr.pop("__metadata__", None)
    recipes, _ = classify_quant_recipe(hdr)       # nvfp4 / fp8 / plain
    fmt = detect_model_format(Path(path))         # compute dtype
    print_entry(entry, recipes, fmt)               # вердикт + VRAM + HF cache
    timing("probe", time.perf_counter() - t0)
    return entry
```

**Вход:** `path` (Path к .safetensors файлу)
**Выход:** `entry` (dict с model_type, quantization, gb_by_dtype, tensors, ...)

---

## 4. Вердикт: `model_test.print_entry()`

**Путь:** `model_test.py:232`

```python
def print_entry(entry: dict, recipes: Counter, fmt: tuple):
    name = entry["name"]
    section(f"PROBE: {name}", "🔬")
    info(f"Папка: .../{entry['path']}/  |  Размер: {entry['disk_gb']} GB  |  Тензоров: {entry['tensors']}")

    # Архитектура
    mt = entry.get("model_type", "unknown")
    if mt != "unknown":
        success(f"Архитектура: {mt}  (source: {entry.get('evidence', {}).get('source', '?')})")
    else:
        warning("Архитектура: unknown (fingerprint не сработал)")

    # Квантизация
    quant = entry.get("quantization")
    rcp = ", ".join(f"{k}×{v}" for k, v in recipes.most_common()) or "—"
    if quant:
        success(f"Квантизация (по dtype): {quant}  |  рецепты: {rcp}")
    else:
        info(f"Квантизация: нет  |  рецепты: {rcp}")

    # DTYPE и VRAM
    info(f"DTYPE: {entry['dtypes']}")
    info(f"GB по dtype: {entry['gb_by_dtype']}")
    if entry.get("scale_keys_total"):
        info(f"scale-ключей: {entry['scale_keys_total']}  (пример: {entry['scale_keys_sample'][:2]})")

    # Compute dtype
    dtype_str, reason, _ = fmt
    info(f"Compute dtype: {dtype_str}  ({reason})")

    # ── Вердикт ──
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

    # VRAM estimate
    bf16 = estimate_bf16_gb(entry)
    if bf16 > 15.9:
        warning(f"≈ {bf16:.1f} GB в BF16 > 15.9 GB → НЕ влезет в одну 16GB карту.")
        if quant == "fp8":
            info("Решение: enable_layerwise_casting(storage=fp8, compute=bf16) — хранение ~"
                 f"{entry['disk_gb']:.1f} GB, или разнести transformer/TE по 2 GPU.")
    else:
        success(f"≈ {bf16:.1f} GB в BF16 — влезает в 16 GB.")

    # HF Cache Check
    repos = []
    if mt == "flux2":
        repos = _repo_for(entry.get("name", ""), mt)
    else:
        r = HF_REPO_MAP.get(mt)
        if r:
            repos = [r]
    for repo in repos:
        print_hf_cache_status(repo)
```

---

## 5. Вердикт-карта: `LOADER_MAP`

**Путь:** `model_test.py:30`

```python
LOADER_MAP = {
    "flux2": dict(
        loader="convert FP8→BF16 → from_config(config=REPO) + load_state_dict(assign=True) + enable_layerwise_casting(fp8, bf16)",
        pipeline="Flux2KleinPipeline (klein) / Flux2Pipeline (dev)",
        te="Qwen3-8B (klein) / Mistral3-24B (dev)",
        note="НЕ FluxTransformer2DModel — это класс FLUX.1, упадёт KeyError 'time_in.in_layer.bias'.",
    ),
    "flux": dict(
        loader="FluxTransformer2DModel.from_single_file",
        pipeline="FluxPipeline",
        te="CLIP-L + T5-XXL",
        note="FLUX.1 dev/schnell (double_blocks + single_transformer_blocks).",
    ),
    "krea2": dict(
        loader="KreaGenerator (ваш кастомный)",
        pipeline="—",
        te="Qwen (см. model_architecture_krea_qwen)",
        note="Сигнатура: txtfusion + mod.lin.",
    ),
    "sdxl": dict(
        loader="StableDiffusionXLPipeline.from_single_file",
        pipeline="SDXL",
        te="CLIP-L + CLIP-G",
        note="",
    ),
    # ... sd15, sd3, qwen_image, flux3
}
```

---

## 6. Классификация квантизации: `classify_quant_recipe()`

**Путь:** `model_test.py:117`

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

## 7. VRAM estimate: `estimate_bf16_gb()`

**Путь:** `model_test.py:138`

```python
def estimate_bf16_gb(entry: dict) -> float:
    """Оценка VRAM весов в BF16 по dtype-разбивке.

    gb_by_dtype: {"F8_E4M3": 12.24, "BF16": 0.1} → params = sum(gb / bytes_per_elem) * 2
    """
    BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1,
             "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8}
    total_params_gb = 0.0
    gb_by_dtype = entry.get("gb_by_dtype", {})
    for dt, gb in gb_by_dtype.items():
        bpe = BYTES.get(dt, 2)
        params_gb = gb / bpe
        if dt == "U8" and entry.get("quant_recipe", {}).get("nvfp4"):
            params_gb *= 2  # nvfp4: U8 упакован, params = 2x
        total_params_gb += params_gb
    return total_params_gb * 2  # BF16 = 2 байта на параметр
```

---

## 8. HF Cache Check: `check_hf_cache()`

**Путь:** `model_test.py:156`

```python
def check_hf_cache(repo_id: str) -> dict:
    """Есть ли в кэше HF конфиги репо (для offline from_pretrained). Без сети.

    Returns:
        dict {filename: True/False}
    """
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return {"error": "huggingface_hub < 0.12"}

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
    return {
        f: isinstance(try_to_load_from_cache(repo_id, f), str)
        for f in need
    }
```

**Проверяемые файлы:**
| Файл | Зачем |
|------|-------|
| `model_index.json` | Индекс diffusers репо |
| `transformer/config.json` | Конфиг трансформера |
| `text_encoder/config.json` | Конфиг TE |
| `vae/config.json` | Конфиг VAE |
| `tokenizer/tokenizer_config.json` | Токенизатор |
| `scheduler/scheduler_config.json` | Шедулер |
| `vae/diffusion_pytorch_model.safetensors` | Веса VAE |
| `text_encoder/model.safetensors.index.json` | Индекс весов TE |

---

## 9. Batch probe: `model_test.probe_batch()`

**Путь:** `model_test.py:323`

```python
def probe_batch(files, save=True):
    if not files:
        warning("Нет .safetensors в папке.")
        return {"files": []}
    section(f"BATCH PROBE: {len(files)} файлов", "📚")
    report = {"files": []}
    cprint(f"  {'ФАЙЛ':<46}{'GB':>7}  {'TYPE':<12}{'QUANT':<8}RECIPE", Colors.BOLD)
    for f in files:
        try:
            e = probe_file(f, detect=True)
            hdr = read_header(f)
            hdr.pop("__metadata__", None)
            rec, _ = classify_quant_recipe(hdr)
            e["quant_recipe"] = dict(rec)
            report["files"].append(e)
            rcp = rec.most_common(1)[0][0] if rec else "—"
            mt = e.get("model_type", "unknown")
            color = Colors.GREEN if mt != "unknown" else Colors.YELLOW
            cprint(f"  {e['name']:<46}{e['disk_gb']:>7.2f}  {mt:<12}"
                   f"{str(e.get('quantization') or '-'):<8}{rcp}", color)
        except Exception as ex:
            error(f"SKIP {f.name}: {type(ex).__name__}: {str(ex)[:80]}")
    if save:
        _save_report(report)
    return report
```

---

## 10. GPU FP8 тест: `model_test.gpu_test()`

**Путь:** `model_test.py:351`

```python
def gpu_test():
    import torch
    if not torch.cuda.is_available():
        error("CUDA недоступна.")
        return {}
    section("GPU FP8 TEST (scaled_mm)", "🎮")
    out = {}
    for i in range(torch.cuda.device_count()):
        dev = f"cuda:{i}"
        r = probe_gpu(dev)
        out[dev] = r
        info(f"{dev}: {r['gpu']}  {r['cap']}  torch {r['torch']}")
        for tag, res in r["scaled_mm"].items():
            if res == "OK":
                success(f"  {tag}: OK")
            else:
                error(f"  {tag}: {res}")
    return out
```

**Вызывает:** `probe_gpu(dev)` из `model_detector.py` → проверяет `torch._scaled_mm`:
- tensorwise (scale_a, scale_b)
- rowwise (scale_a[M,1], scale_b[1,N])
- с bias и без

---

## Ключевые точки

| # | Модуль | Функция | Что делает |
|---|--------|---------|-----------|
| 1 | `main_menu.py` | `run_model_test()` | Точка входа: меню теста |
| 2 | `model_test.py` | `probe_one()` | Полный отчёт одного файла |
| 3 | `model_test.py` | `print_entry()` | Вердикт: загрузчик + VRAM + HF cache |
| 4 | `model_test.py` | `classify_quant_recipe()` | nvfp4 / fp8_tensorwise / fp8_plain |
| 5 | `model_test.py` | `estimate_bf16_gb()` | Оценка VRAM в BF16 |
| 6 | `model_test.py` | `check_hf_cache()` | Проверка HF-компонентов в кэше |
| 7 | `model_test.py` | `probe_batch()` | Таблица всех файлов + JSON |
| 8 | `model_test.py` | `gpu_test()` | FP8 scaled_mm тест |
| 9 | `model_detector.py` | `probe_file()` | Fingerprint + rules + quantization |
| 10 | `model_detector.py` | `probe_gpu()` | scaled_mm tensorwise/rowwise/bias |

---

## Импортная цепочка

```
model_test.py
  ├─ from colors import section, info, warning, success, error, timing, separator, file_saved, cprint, banner, Colors
  ├─ from model_detector import probe_file, probe_gpu, detect_model_format, read_header, detect_model_type
  │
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
| 6 | probe_one | print_entry | entry, recipes, fmt | dict, Counter, tuple |
| 7 | print_entry | estimate_bf16_gb | entry | dict |
| 8 | print_entry | check_hf_cache | repo_id | str |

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
        info("Решение: enable_layerwise_casting(storage=fp8, compute=bf16)")
```

### 3. HF cache missing
```python
missing = [k for k, ok in cache.items() if not ok]
if missing:
    warning(f"Offline-загрузка упадёт: нет в кэше {missing}")
    info("Запусти download_klein_components.py")
else:
    success("✅ Компоненты репо в кэше — offline-загрузка готова.")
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
| `model_detector.py` | probe_file, probe_gpu, detect_model_format | probe_one, gpu_test |
| `huggingface_hub` | try_to_load_from_cache | check_hf_cache |
| `colors.py` | section, info, warning, success, error | print_entry, probe_one, gpu_test |

---

## Цикл жизни

```
main_menu.py::run_model_single()
  │
  ├─ Пункт 3 → run_model_test(models_dir)
  │   │
  │   ├─ 1: probe_one(path) → полный отчёт + вердикт
  │   ├─ 2: probe_batch(files) → таблица + JSON
  │   ├─ 3: gpu_test() → FP8 scaled_mm
  │   └─ 4: full_audit(root) → файлы + GPU → JSON
  │
  └─ Пункт 1/2 → probe_one(model_path) → pre-flight verdict
      │
      ├─ fingerprint → model_type
      ├─ classify_quant_recipe → nvfp4/fp8/plain
      ├─ estimate_bf16_gb → VRAM estimate
      └─ check_hf_cache → offline готовность
```

**Pre-flight verdict** вызывается перед каждой генерацией (пункт 1/2 в `run_model_single`):
- Определяет архитектуру
- Показывает LOADER_MAP вердикт
- Оценивает VRAM
- Проверяет HF cache
