# Путь детекции моделей — полный trace

## Схематично

```
main_menu.py
  │
  ├─ scan_models_for_menu() ──→ model_detector.probe_file()
  │                                │
  │                                ├─ fingerprint() → суффиксы+shapes
  │                                ├─ detect_from_fingerprint() → RULES matching
  │                                └─ detect_quant_from_header() → FP8/NF4/I8
  │                                │
  │                                └→ model_type="flux2"|"krea2"|"flux"|...
  │
  ├─ run_model_single()
  │   ├─ probe_one() → pre-flight verdict (model_test.py)
  │   │     ├─ LOADER_MAP → какой загрузчик/пайплайн/TE
  │   │     ├─ estimate_bf16_gb() → VRAM estimate
  │   │     └─ print_repo_status() → локальная папка / HF cache
  │   │
  │   └─ Flux2Generator.generate() → flux2_generator.py
  │   └─ KreaGenerator.generate()  → krea_generator.py
  │
  └─ model_test.run_model_test() → ручной probe (меню пункт 3)
```

---

## 1. Вход: `main_menu.py`

```
main_menu.py
├── main() — главное меню (или переход в ui_simple.py)
│   ├── _ensure_dependencies() → main_utils.py (CUDA backend, venv, pip)
│   ├── get_session_path() — выбор папки с моделями
│   └── choice "1" → run_model_single("FLUX 2", "flux2", Flux2Generator, 20, 3.5)
│   └── choice "2" → run_model_single("KREA2 TURBO", "krea2", KreaGenerator, 8, 0.0)
│   └── choice "3" → run_model_test() → model_test.py (ручной тест)
```

> При наличии `ui_simple.py` после выбора папки меню не открывается — управление переходит в Web-UI (см. `startup.md`).

---

## 2. Сканирование папки: `main_menu.py::scan_models_for_menu()`

**Путь:** `main_menu.py:166`

```python
def scan_models_for_menu(folder, verbose=True):
    p = Path(folder)
    safetensors = sorted(p.glob("*.safetensors"))
    # Кэш _PROBE_CACHE по (resolve(path), hash((name, mtime_ns, size) ...))
    # Параллельный скан через get_probe_pool().map(_one, safetensors)
    #   skip _is_converter_cache(entry) — diffusers-префиксы без BFL-префиксов
    #   в результат попадают только model_type in ("flux2", "krea2")
    # ошибки probe пропускаются со счётчиком
    return filtered  # [(Path, model_type, entry), ...]
```

**Кто ещё использует:** `ui_simple.py::list_models()`.

---

## 3. Ядро детекции: `model_detector.py` → `model_probe.py`

```python
# model_detector.py:87 — фасад
def detect_model_type(model_path, hdr=None) -> str:
    """Тип модели только по ключам. Имя файла не участвует нигде."""
    hdr = hdr or read_header(model_path)
    suffixes, shapes = fingerprint(hdr)
    return detect_from_fingerprint(suffixes, shapes) or _detect_legacy(hdr, "") or "unknown"
```

- Кэш `_DETECT_CACHE[(path, mtime_ns, size)]`.
- `model_detector.probe_file(path, detect=True)` возвращает `entry` с `model_type`, `quantization`, `quant_passport`, `evidence`.
- `model_detector` реэкспортирует публичный API: `probe_file`, `probe_gpu`, `read_header`, `fingerprint`, `RULES`, `PREFIXES`, `QUANT_DTYPES`, `SCALE_HINTS`, `detect_from_fingerprint`, `detect_quant_from_header`, `_detect_legacy`, `detect_model_type`, `detect_quantization`, а из `model_keys` — `parse_dtype`, `get_auto_dtype`, `detect_model_format`, `remap_key`, `remap_vae_keys`, `remap_flux_keys`, `split_state_dict_by_component`, `normalize_vae_state_dict`, `split_flux_state_dict`, `detect_sdxl_from_weights`, `detect_from_keys`.

---

## 4. Fingerprint: `model_probe.py::fingerprint()`

```python
# model_probe.py:54
PREFIXES = ("model.diffusion_model.", "diffusion_model.", "net.", "model.")

def fingerprint(hdr):
    keys = [k for k in hdr if "shape" in hdr.get(k, {})]
    pfx, pfx_len = _normalize_prefix(keys)   # первый префикс, покрывающий >50% ключей
    for k in keys:
        if k.startswith(pfx):
            s = k[pfx_len:] if pfx else k
            suffixes.add(s)
            shapes[s] = hdr[k]["shape"]
    return suffixes, shapes
```

---

## 5. Rules matching: `model_probe.py::RULES`

**Путь:** `model_probe.py:88` — правила детекции по нормализованным суффиксам ключей. Проверка `_match_rule()` (`model_probe.py:175`): `all` — префикс любого суффикса (или суффикс-префикс ключа), `none` — запрет, `shape` — ось `shape[axis] == expected_dim`. Побеждает правило с максимальным `priority`.

| ID | priority | Условие (`all`) | Примечание |
|----|----------|-----------------|------------|
| `flux2` | 95 | `double_stream_modulation_img.`, `double_stream_modulation_txt.` | FLUX.2 Klein |
| `flux3` | 95 | `flux3_transformer.` | якорь FLUX.3 |
| `krea2` | 90 | `txtfusion.`, `last.modulation.` | оба нужны |
| `sd3` | 90 | `joint_blocks.` | |
| `wan` | 85 | `timepos_embed.` | |
| `qwen_image` | 85 | `txt_norm.weight`, `img_in.weight` | |
| `lumina` | 80 | `cap_embedder.1.weight`, `cap_text_pooled` | |
| `zimage` | 80 | `cap_embedder.1.weight`, `x_embedder.` | |
| `anima` | 80 | `llm_adapter.` | |
| `pid` | 80 | `pixel_embedder.`, `adaLN_modulation` | |
| `moss` | 75 | `layers.`, `none=(double_blocks., double_stream_modulation, txtfusion.)` | |
| `fibo` | 75 | `fibo`, `bria` | |
| `chroma` | 75 | `chroma_` | |
| `flux` | 70 | `double_blocks.`, `single_blocks.` | FLUX.1; `none=(distilled_guidance_layer.,)` |
| `flux` | 70 | `double_blocks.`, `single_transformer_blocks.` | FLUX.1 diffusers-формат |
| `sdxl` | 65 | `input_blocks.`, `output_blocks.`, `middle_block.`, shape `input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight[1] == 2048` | |
| `sd15` | 60 | те же `all` + shape `...[1] == 768` | SD 1.5 / 2.x |

> Krea2: в текущем коде правило использует `txtfusion.` + `last.modulation.` (в старой версии было `mod.lin`).

### Имя файла больше не участвует в детекции

```python
# detect_model_type / _enrich_entry
return mt or _detect_legacy(hdr, "") or "unknown"
```

`_detect_legacy(hdr, name_lower)` принимает `name_lower` только для совместимости и не использует; fallback — простые сигнатуры ключей (`double_stream_modulation_img` → flux2, `flux3_transformer` → flux3, `txtfusion` + `mod.lin` → krea2, `joint_blocks` → sd3, `double_blocks` + `single_transformer_blocks` → flux, `input_blocks` + `output_blocks` → sdxl/sd15 по `up_blocks`).

---

## 6. Pre-flight verdict: `model_test.py::probe_one()`

**Путь:** вызов из `main_menu.py::run_model_single()` — `probe_one(model_path)`.

```python
def probe_one(path: Path):
    entry = probe_file(Path(path), detect=True)        # fingerprint + rules
    hdr = read_header(Path(path)); hdr.pop("__metadata__", None)
    recipes, _ = classify_quant_recipe(hdr)           # Counter по рецептам
    fmt = detect_model_format(Path(path))             # (dtype_str, reason, ...)
    print_entry(entry, recipes, fmt, Path(path).parent)
    return entry
```

`print_entry()` (`model_test.py:241`) выводит:
- архитектуру (`model_type`, `evidence.source`),
- квантизацию по dtype (`fp8` / `nf4` / `int8` / нет) и рецепты (`nvfp4`, `fp8_tensorwise`, `fp8_plain`, `plain_*`),
- `dtypes`, `gb_by_dtype`, scale-ключи, 3 крупнейших тензора,
- `compute dtype`,
- вердикт из `LOADER_MAP`, оценку VRAM в BF16 (`estimate_bf16_gb`),
- `print_repo_status()` (`model_test.py:55`): сначала локальная папка репо (приоритет), иначе — `check_hf_cache()` по `try_to_load_from_cache()`.

---

## 7. Прочие проверки

- `check_hf_cache(repo_id)` (`model_test.py:195`) — без сети: `model_index.json`, `transformer/config.json`, `text_encoder/config.json`, `vae/config.json`, `tokenizer/tokenizer_config.json`, `scheduler/scheduler_config.json`, `vae/diffusion_pytorch_model.safetensors`, `text_encoder/model.safetensors.index.json`.
- `probe_gpu(device)` (`model_probe.py:513`) — `torch._scaled_mm` сценарии: `tensorwise`, `rowwise`, `tensorwise_bias`, а также пробы `has_float4_e2m1fn_x2`, `has_float8_e8m0fnu`, `nvfp4_block16`, `has_scaled_mm_v2`, `mxfp8_block32_TN`.
- `quant_passport(hdr)` (`model_probe.py:261`) — рецепт по (dtype веса, суффиксы, форма скейла): `nf4_bnb`, `nvfp4`, `mx_block32`, `block16`, `rowwise`, `fp8_tensorwise`, `fp8_noscale`, `plain_<dtype>`; считает `.comfy_quant`.

---

## Файлы проекта

| Файл | Роль |
|------|------|
| `main_menu.py` | CLI меню, авто-установка зависимостей, сканирование папки |
| `model_detector.py` | Фасад детекции (объединяет model_probe + model_keys) |
| `model_probe.py` | Ядро: fingerprint, rules matching, quant detection |
| `model_keys.py` | Анализ state_dict, remapping ключей, dtype utils |
| `model_test.py` | Pre-flight verdict, VRAM estimate, repo/HF cache check |
| `main_utils.py` | CUDA backend detection, venv, pip/uv установка |
| `flux2_generator.py` | FLUX.2 Klein pipeline (2x GPU) |
| `krea_generator.py` | Krea2 Turbo pipeline (2x GPU) |
| `saves.py` | ImageSaver — сохранение изображений с метаданными |
| `app_config.py` | Централизованная конфигурация |
| `config_loader.py` | Загрузка и валидация JSON конфигов |

> Файла `run.py` / `model_loader.py` в проекте нет — генераторы разнесены по `flux2_generator.py` и `krea_generator.py`.
>
> Поиск локальной папки репо (`model_index.json` / `transformer/config.json`), выбор HF-id и вариант (config → metadata) сведены в `model_variant.py`: `resolve_repo()`, `find_local_repo()`, `infer_variant()`, `is_distilled_flag()`. Генераторы и `model_test._repo_for()` используют их вместо своей копии логики.

---

## Потребители

```python
from model_detector import (
    probe_file, probe_gpu, read_header,
    detect_model_type, detect_quantization, detect_sdxl_from_weights,
    parse_dtype, get_auto_dtype, detect_model_format,
    RULES, fingerprint, PREFIXES, QUANT_DTYPES, SCALE_HINTS,
    detect_from_fingerprint, detect_quant_from_header,
    remap_key, remap_vae_keys, remap_flux_keys,
    split_state_dict_by_component, normalize_vae_state_dict, split_flux_state_dict,
    detect_from_keys,
)
```

---

## Fallback цепочка

```
1. fingerprint() → суффиксы+shapes
2. detect_from_fingerprint() → RULES matching (priority-based)
3. _detect_legacy() → простые сигнатуры ключей (имя файла не используется)
4. "unknown"
```

## Quant detection цепочка

```
1. detect_quant_from_header() → по dtype тензоров (F8_E4M3 → fp8, F8_E5M2 → fp8, NF4, I8 → int8)
2. Scale-ключи — только подсказка, не доказательство
```
