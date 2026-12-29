#!/usr/bin/env python3
"""model_test.py — меню-режим 'Тест модели' (probe safetensors).

Переиспользует движок из model_detector (model_probe + model_keys):
    probe_file(detect=True)  — инвентаризация + fingerprint-детекция
    probe_gpu(device)        — FP8 scaled_mm (tensorwise / rowwise / bias)
    detect_model_format()    — compute dtype из dtype хранения
    read_header()            — только заголовок, без VRAM

Добавляет слой 'вердикт': какой загрузчик/пайплайн использовать,
оценка VRAM в BF16 и предупреждения (FP8 vs NVFP4, 16GB и т.д.).

Добавляет авто-проверку: есть ли в кэше HF компоненты репо
(transformer/config.json, text_encoder, vae, tokenizer, scheduler).
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from colors import (
    section, info, warning, success, error, timing,
    separator, file_saved, cprint, banner, Colors,
)
from model_detector import probe_file, probe_gpu, detect_model_format, read_header, detect_model_type


# ── Локальная проверка репо (приоритетнее hub-кэша) ─────────────────────────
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


def _repo_missing(root: Path) -> list:
    miss = [f for f in _LOCAL_NEED_CFG if not (root / f).exists()]
    for sub in _LOCAL_NEED_WEIGHTS:
        d = root / sub
        if not d.is_dir() or not any(d.glob("*.safetensors")):
            miss.append(f"{sub}/*.safetensors")
    return miss


def print_repo_status(repo_id: str, models_dir=None) -> bool:
    """True = компоненты найдены. Локальная папка приоритетнее hub-кэша."""
    section("REPO CHECK", "📦")
    info(f"Repo: {repo_id}")
    if models_dir is not None:
        local = _local_repo(Path(models_dir), repo_id)
        if local is not None:
            miss = _repo_missing(local)
            if miss:
                warning(f"Папка {local} есть, но не хватает: {miss}")
                return False
            success(f"✅ Локальная папка: {local} — offline готов")
            return True
    cache = check_hf_cache(repo_id)
    if "error" in cache:
        warning(f"HF cache check: {cache['error']}")
        return False
    missing = [k for k, ok in cache.items() if not ok]
    if missing:
        warning(f"Нет ни локальной папки, ни в кэше: {missing}")
        return False
    success("✅ Компоненты в HF-кэше — offline готов")
    return True


# ── Вердикт: model_type → загрузчик / пайплайн / TE ──────────────────────────
LOADER_MAP = {
    "flux2": dict(
        loader="Blackwell: flux2_fp8_native.load_transformer_fp8() (FP8 native scaled_mm); "
               "fallback: convert FP8→BF16 + from_config + load_state_dict(assign=True) + "
               "enable_layerwise_casting(fp8, bf16)",
        pipeline="Flux2KleinPipeline",
        te="Qwen3-8B (NF4)",
        note="НЕ FluxTransformer2DModel — это класс FLUX.1, упадёт KeyError 'time_in.in_layer.bias'.",
    ),
    "flux": dict(
        loader="FluxTransformer2DModel.from_single_file",
        pipeline="FluxPipeline",
        te="CLIP-L + T5-XXL",
        note="FLUX.1 dev/schnell (double_blocks + single_transformer_blocks).",
    ),
    "krea2": dict(
        loader="Krea2Transformer2DModel + load_krea2_native() (single-file, W8A8 / plain)",
        pipeline="Krea2Pipeline",
        te="Qwen3-VL-4B (BF16)",
        note="Сигнатура: txtfusion. + last.modulation. (RULES); VAE/TE — GPU1, transformer — GPU0.",
    ),
    "sdxl": dict(
        loader="StableDiffusionXLPipeline.from_single_file",
        pipeline="SDXL",
        te="CLIP-L + CLIP-G",
        note="",
    ),
    "sd15": dict(
        loader="StableDiffusionPipeline.from_single_file",
        pipeline="SD 1.5",
        te="CLIP-L",
        note="",
    ),
    "sd3": dict(
        loader="StableDiffusion3Pipeline",
        pipeline="SD3",
        te="CLIP-L/G + T5",
        note="",
    ),
    "qwen_image": dict(
        loader="QwenImagePipeline",
        pipeline="Qwen-Image",
        te="Qwen2.5-VL",
        note="",
    ),
    "flux3": dict(
        loader="experimental",
        pipeline="—",
        te="—",
        note="FLUX.3 — поддержка свежая, сверьтесь с diffusers main.",
    ),
}

# ── HF-репо для известных архитектур (для проверки кэша) ─────────────────────
def _repo_for(path, mt):
    """Выбор HF-репо по имени файла. Возвращает список для проверки обоих."""
    if mt == "flux2":
        name = Path(path).name.lower()
        if "base" in name:
            return ["black-forest-labs/FLUX.2-klein-base-9B", "black-forest-labs/FLUX.2-klein-9B"]
        return ["black-forest-labs/FLUX.2-klein-9B", "black-forest-labs/FLUX.2-klein-base-9B"]
    repos = HF_REPO_MAP.get(mt)
    return [repos] if repos else []

HF_REPO_MAP = {
    "flux2": "black-forest-labs/FLUX.2-klein-9B",
    "flux": "black-forest-labs/FLUX.1-dev",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "sd15": "runwayml/stable-diffusion-v1-5",
    "sd3": "stabilityai/stable-diffusion-3.5-large",
}


# ── Quant recipe (логика из probe_recipes.classify, встроена без import-side-effect) ──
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


# ── Проверка HF-компонентов в кэше (try_to_load_from_cache) ─────────────────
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


def print_hf_cache_status(repo_id: str):
    """Печать статуса HF-кэша с рекомендациями."""
    section("HF CACHE CHECK", "🤗")
    info(f"Repo: {repo_id}")

    cache = check_hf_cache(repo_id)
    if "error" in cache:
        warning(f"HF cache check: {cache['error']}")
        return

    missing = [k for k, ok in cache.items() if not ok]
    if missing:
        warning(f"Offline-загрузка упадёт: нет в кэше {missing}")
        info("Запусти download_klein_components.py (snapshot_download с allow_patterns).")
    else:
        success("✅ Компоненты репо в кэше — offline-загрузка готова.")


# ── Печать одного отчёта + вердикт ──────────────────────────────────────────
def print_entry(entry: dict, recipes: Counter, fmt: tuple, model_dir=None):
    name = entry["name"]
    section(f"PROBE: {name}", "🔬")
    info(f"Папка: .../{entry['path']}/  |  Размер: {entry['disk_gb']} GB  |  Тензоров: {entry['tensors']}")

    mt = entry.get("model_type", "unknown")
    if mt != "unknown":
        success(f"Архитектура: {mt}  (source: {entry.get('evidence', {}).get('source', '?')})")
    else:
        warning("Архитектура: unknown (fingerprint не сработал)")

    quant = entry.get("quantization")
    rcp = ", ".join(f"{k}×{v}" for k, v in recipes.most_common()) or "—"
    if quant:
        success(f"Квантизация (по dtype): {quant}  |  рецепты: {rcp}")
    else:
        info(f"Квантизация: нет  |  рецепты: {rcp}")

    info(f"DTYPE: {entry['dtypes']}")
    info(f"GB по dtype: {entry['gb_by_dtype']}")
    if entry.get("scale_keys_total"):
        info(f"scale-ключей: {entry['scale_keys_total']}  (пример: {entry['scale_keys_sample'][:2]})")
    for i, lg in enumerate(entry.get("largest", [])[:3]):
        info(f"top{i+1}: {lg['key']}  {lg['dtype']}  {lg['shape']}")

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

    bf16 = estimate_bf16_gb(entry)
    if bf16 > 15.9:
        warning(f"≈ {bf16:.1f} GB в BF16 > 15.9 GB → НЕ влезет в одну 16GB карту.")
        if quant == "fp8":
            info("Решение: enable_layerwise_casting(storage=fp8, compute=bf16) — хранение ~"
                 f"{entry['disk_gb']:.1f} GB, или разнести transformer/TE по 2 GPU.")
    else:
        success(f"≈ {bf16:.1f} GB в BF16 — влезает в 16 GB.")

    # ── Repo Check (локальная папка приоритетнее hub-кэша) ──
    repos = _repo_for(entry.get("name", ""), mt) if mt == "flux2" else (
        [HF_REPO_MAP[mt]] if mt in HF_REPO_MAP else [])
    for repo in repos:
        if print_repo_status(repo, model_dir):
            break


# ── Режимы ──────────────────────────────────────────────────────────────────
def probe_one(path: Path):
    t0 = time.perf_counter()
    entry = probe_file(Path(path), detect=True)
    hdr = read_header(Path(path))
    hdr.pop("__metadata__", None)
    recipes, _ = classify_quant_recipe(hdr)
    fmt = detect_model_format(Path(path))
    print_entry(entry, recipes, fmt, Path(path).parent)
    timing("probe", time.perf_counter() - t0)
    return entry


def _list_safetensors(root: Path):
    seen, out = set(), []
    for f in sorted(root.rglob("*.safetensors"), key=lambda p: p.resolve()):
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out


def _pick_file(files):
    section("ВЫБОР ФАЙЛА", "📂")
    for i, f in enumerate(files, 1):  # 1-based
        gb = f.stat().st_size / 1024**3
        mt = detect_model_type(f)       # быстрый детект по заголовку
        print(f"    {i} - {f.name}  ({gb:.2f} GB)  [{mt}]")
    print("    0 - Назад")
    ch = input("  Номер: ").strip()
    if not ch.isdigit():
        warning("Неверный номер.")
        return None
    n = int(ch)
    if n == 0:
        return None
    if 1 <= n <= len(files):
        return files[n - 1]
    warning("Неверный номер.")
    return None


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


def full_audit(root: Path):
    report = probe_batch(_list_safetensors(root), save=False)
    report["gpu"] = gpu_test()
    _save_report(report)


def _save_report(report: dict, out: str = "probe_report.json"):
    Path(out).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    file_saved(out)


# ── Точка входа для меню ────────────────────────────────────────────────────
def run_model_test(models_dir=None):
    """Меню 'Тест модели' — probe safetensors + вердикт + HF cache check."""
    banner("🔬 ТЕСТ МОДЕЛИ — PROBE SAFETENSORS")
    if models_dir is None:
        models_dir = input("  Путь к папке с моделями: ").strip().strip('"')
    root = Path(models_dir)
    if not root.is_dir():
        error(f"Папка не найдена: {root}")
        return
    info(f"Сканирую: {root}")

    while True:
        section("ТЕСТ МОДЕЛИ", "🔬")
        print("  1 - Probe одного файла (полный отчёт + вердикт)")
        print("  2 - Probe всех файлов (таблица + JSON)")
        print("  3 - GPU FP8 тест (scaled_mm)")
        print("  4 - Полный аудит (файлы + GPU) + JSON")
        print("  0 - Назад")
        separator()
        ch = input("  Выбор: ").strip()
        if ch == "1":
            files = _list_safetensors(root)
            if not files:
                warning("Нет .safetensors.")
                continue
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
        else:
            warning("Неверный выбор.")


if __name__ == "__main__":
    import sys
    run_model_test(sys.argv[1] if len(sys.argv) > 1 else None)
