#!/usr/bin/env python3
"""model_probe.py — движок fingerprint-детекции по safetensors заголовку.

Один проход по заголовку:
1. Fingerprint — нормализованные суффиксы ключей + shapes
2. Rules-based matching — all/none/shape предикаты
3. Quant detection — по dtype тензоров (не по имени!)
4. probe_file — инвентаризация + детекция

Публичный API:
    probe_file(), probe_gpu() — основные функции
    fingerprint(), detect_from_fingerprint() — для прямого вызова
    RULES — список правил детекции
    detect_quant_from_header() — FP8/NF4 detection
    _detect_legacy() — fallback по ключам
"""
from __future__ import annotations

import argparse
import heapq
import json
import struct
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from paths import REPORTS_DIR

try:
    import torch
except Exception:
    torch = None

try:
    from safetensors import safe_open
except Exception:
    safe_open = None


# ============================================================================
# Fingerprint: суффиксы + shapes
# ============================================================================

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "net.", "model.")


def _normalize_prefix(hdr_keys: list) -> Tuple[str, int]:
    """Возвращает (common_prefix, prefix_len) — какой префикс покрывает >50% ключей."""
    for pfx in PREFIXES:
        cnt = sum(1 for k in hdr_keys if k.startswith(pfx))
        if cnt > len(hdr_keys) // 2:
            return pfx, len(pfx)
    return "", 0


def fingerprint(hdr: dict) -> Tuple[Set[str], Dict]:
    """(множество суффиксов, mapping суффикс->shape). Один проход, O(n).
    
    Args:
        hdr: Заголовок safetensors (dict key->dict{dtype, data_offsets, shape})
        
    Returns:
        (suffixes, shapes) — нормализованные суффиксы и их shapes
    """
    keys = [k for k in hdr if "shape" in hdr.get(k, {})]
    pfx, pfx_len = _normalize_prefix(keys)
    suffixes = set()
    shapes = {}
    for k in keys:
        if k.startswith(pfx):
            s = k[pfx_len:] if pfx else k
            suffixes.add(s)
            shapes[s] = hdr[k]["shape"]
    return suffixes, shapes


# ============================================================================
# Rules: all/none/shape — точное совпадение суффиксов
# ============================================================================
# Provenance (2026-12-08):
#   flux2  — эталоны FLUX.2-klein-9B + FLUX.2-klein-base-9B (diffusers, transformer/*.safetensors)
#            маркеры: double_stream_modulation_img. / double_stream_modulation_txt.
#   krea2  — bootstrap из native-чекпойнтов (эталонный diffusers отсутствует, только config.json)
#            маркеры: txtfusion. + last.modulation. (оба нужны)
#   flux   — эталон FLUX.1-dev (diffusers, transformer/*.safetensors)
#            маркеры: double_blocks. + single_blocks. / single_transformer_blocks.
#   Все остальные — по уникальным ключам из model_index.json / config.json репо.
#   Имя файла НЕ участвует в детекции — только ключи state_dict.

RULES = [
    # ---- FLUX.2 (double_stream_modulation_img/txt — вынесенная модуляция) ----
    dict(id="flux2", priority=95,
         all=("double_stream_modulation_img.", "double_stream_modulation_txt."),
         none=()),

    # ---- FLUX.3 (flux3_transformer — уникальный якорь) ----
    dict(id="flux3", priority=95,
         all=("flux3_transformer.",),
         none=()),

    # ---- Krea2 (txtfusion + last.modulation — оба нужны) ----
    dict(id="krea2", priority=90,
         all=("txtfusion.", "last.modulation."),
         none=()),

    # ---- SD3 (joint_blocks — уникален) ----
    dict(id="sd3", priority=90,
         all=("joint_blocks.",),
         none=()),

    # ---- Wan (timepos_embed + temporal_blocks) ----
    dict(id="wan", priority=85,
         all=("timepos_embed.",),
         none=()),

    # ---- Qwen Image (txt_norm.weight + img_in.weight) ----
    dict(id="qwen_image", priority=85,
         all=("txt_norm.weight", "img_in.weight"),
         none=()),

    # ---- Lumina (cap_embedder + cap_text_pooled) ----
    dict(id="lumina", priority=80,
         all=("cap_embedder.1.weight", "cap_text_pooled"),
         none=()),

    # ---- ZImage (cap_embedder + x_embedder) ----
    dict(id="zimage", priority=80,
         all=("cap_embedder.1.weight", "x_embedder."),
         none=()),

    # ---- Anima (llm_adapter) ----
    dict(id="anima", priority=80,
         all=("llm_adapter.",),
         none=()),

    # ---- PID (pixel_embedder + adaLN_modulation) ----
    dict(id="pid", priority=80,
         all=("pixel_embedder.", "adaLN_modulation"),
         none=()),

    # ---- Moss (moss_ или layers.) ----
    dict(id="moss", priority=75,
         all=("layers.",),
         none=("double_blocks.", "double_stream_modulation", "txtfusion.")),

    # ---- Fibo (fibo + bria) ----
    dict(id="fibo", priority=75,
         all=("fibo", "bria"),
         none=()),

    # ---- Chroma (chroma_) ----
    dict(id="chroma", priority=75,
         all=("chroma_",),
         none=()),

    # ---- FLUX.1 dev/schnell (double_blocks + single_blocks) ----
    dict(id="flux", priority=70,
         all=("double_blocks.", "single_blocks."),
         none=("distilled_guidance_layer.",)),
    # ---- FLUX.1 diffusers-формат (double_blocks + single_transformer_blocks) ----
    dict(id="flux", priority=70,
         all=("double_blocks.", "single_transformer_blocks."),
         none=("distilled_guidance_layer.",)),

    # ---- SDXL (input_blocks.4.1.attn2.to_k.weight shape[1]==2048) ----
    dict(id="sdxl", priority=65,
         all=("input_blocks.", "output_blocks.", "middle_block."),
         shape=(("input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight", 1, 2048),)),

    # ---- SD 1.5/2.x (input_blocks + shape[1]==768) ----
    dict(id="sd15", priority=60,
         all=("input_blocks.", "output_blocks.", "middle_block."),
         shape=(("input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight", 1, 768),)),
]


def _match_rule(rule: dict, suffixes: Set[str], shapes: Dict) -> bool:
    """Проверяет all/none/shape предикаты правила.
    
    Args:
        rule: Правило из RULES с полями all/none/shape
        suffixes: Множество суффиксов из fingerprint()
        shapes: Mapping суффикс->shape из fingerprint()
        
    Returns:
        True если все предикаты правила выполняются
    """
    # all — все суффиксы должны присутствовать (prefix match)
    for sfx in rule.get("all", ()):
        if not any(sf.startswith(sfx) or sfx.startswith(sf) for sf in suffixes):
            return False

    # none — ни один из запрещающих не должен присутствовать
    for sfx in rule.get("none", ()):
        if any(sf.startswith(sfx) or sfx.startswith(sf) for sf in suffixes):
            return False

    # shape — точное совпадение shape по суффиксу
    for sfx, axis, expected_dim in rule.get("shape", ()):
        # Ищем ключ с этим суффиксом
        matched_key = None
        for sf in suffixes:
            if sf.startswith(sfx) or sfx.startswith(sf):
                matched_key = sf
                break
        if matched_key is None:
            return False
        shape = shapes.get(matched_key)
        if shape is None or len(shape) <= axis:
            return False
        if shape[axis] != expected_dim:
            return False

    return True


def detect_from_fingerprint(suffixes: Set[str], shapes: Dict) -> Optional[str]:
    """Rules-based matching. Побеждает правило с максимальным priority.
    
    Args:
        suffixes: Множество суффиксов из fingerprint()
        shapes: Mapping суффикс->shape из fingerprint()
        
    Returns:
        ID модели (например "flux2", "krea2") или None
    """
    best = None
    for rule in RULES:
        if _match_rule(rule, suffixes, shapes):
            if best is None or rule["priority"] > best["priority"]:
                best = rule
    return best["id"] if best else None


# ============================================================================
# Quant detection — по dtype тензоров (не по имени!)
# ============================================================================

QUANT_DTYPES = {
    "F8_E4M3": "fp8",
    "F8_E5M2": "fp8",
    "NF4": "nf4",
    "I8": "int8",
}

SCALE_HINTS = ("scale_weight", "weight_scale", "scaled_fp8", "input_scale", "scale")

# ============================================================================
# Quant passport — recipe detection from header keys/dtypes
# ============================================================================

QUANT_SUFFIXES = ("weight_scale_2", "weight_scale", "scale_weight", "weight_packed",
                  "nested_absmax", "quant_map", "absmax", "scales", "weight", "bias")


def _split_suffix(name: str):
    for s in QUANT_SUFFIXES:
        if name.endswith("." + s):
            return name[: -len(s) - 1], s
    return name, None


def quant_passport(hdr: dict) -> dict:
    """Рецепт по (dtype веса, суффиксы, ФОРМА скейла). Только заголовок."""
    groups = {}
    for name, t in hdr.items():
        if not isinstance(t, dict) or "shape" not in t:
            continue
        base, suf = _split_suffix(name)
        if suf:
            groups.setdefault(base, {})[suf] = (t["dtype"], t["shape"])

    recipes, examples = Counter(), {}
    for base, g in groups.items():
        w = g.get("weight") or g.get("weight_packed")
        if not w:
            continue
        dt, shape = w
        s = g.get("weight_scale") or g.get("scale_weight") or g.get("scales")
        s2 = g.get("weight_scale_2")
        if "absmax" in g or "quant_map" in g:
            r = "nf4_bnb"
        elif dt == "U8" and s and s2:
            r = "nvfp4"
        elif s and len(s[1]) == 2 and len(shape) == 2 and s[1][1]:
            k_w = shape[1] * (2 if dt == "U8" else 1)
            ratio = round(k_w / s[1][1], 2)
            r = ("mx_block32" if ratio >= 32 else "block16" if ratio >= 16
                 else "rowwise" if ratio == 1 else f"block{ratio:g}")
        elif dt.startswith("F8") and s:
            r = "fp8_tensorwise"
        elif dt.startswith("F8"):
            r = "fp8_noscale"
        else:
            r = f"plain_{dt}"
        recipes[r] += 1
        examples.setdefault(r, {"key": base, "weight": [dt, shape],
                                "scale": list(s) if s else None,
                                "scale_2": list(s2) if s2 else None})
    return {"recipes": dict(recipes), "examples": examples,
            "comfy_quant": sum(1 for k in hdr if k.endswith(".comfy_quant"))}


def detect_quant_from_header(hdr: dict) -> Optional[str]:
    """Определяет квантизацию по dtype тензоров в заголовке.
    
    ТОЛЬКО по dtype — НЕ по имени ключей! Имя ключа (weight_scale, input_scale)
    — это подсказка, но не доказательство. Доказательство — dtype F8_E4M3/F8_E5M2.
    
    Args:
        hdr: Заголовок safetensors
        
    Returns:
        "fp8", "nf4", "int8" или None
    """
    # Проверяем dtype всех тензоров
    has_quant_dtype = False
    for key, val in hdr.items():
        dtype = val.get("dtype", "")
        if dtype in QUANT_DTYPES:
            has_quant_dtype = True
            return QUANT_DTYPES[dtype]
    
    # НЕТ quant dtype → нет квантизации
    # Раньше здесь была проверка scale keys — это ложноположительные срабатывания!
    # Ключи типа "time_scale", "guidance_scale" есть в любой модели, не только FP8.
    
    return None


# ============================================================================
# Legacy fallback — по ключам и имени файла
# ============================================================================

def _detect_legacy(hdr: dict, name_lower: str) -> Optional[str]:
    """Legacy fallback: простые сигнатуры ключей.
    
    Используется ТОЛЬКО если fingerprint не определил модель.
    Имя файла НЕ используется для детекции — только ключи.
    
    Args:
        hdr: Заголовок safetensors
        name_lower: Имя файла (сохранено для совместимости, но не используется)
        
    Returns:
        ID модели или None
    """
    # Уровень 1: простые сигнатуры (prefix match, не "in")
    keys = list(hdr.keys())
    for pfx in PREFIXES:
        pfx_keys = [k[len(pfx):] for k in keys if k.startswith(pfx)]
        if not pfx_keys:
            continue

        pfx_str = " ".join(pfx_keys)
        if "double_stream_modulation_img" in pfx_str:
            return "flux2"
        if "flux3_transformer" in pfx_str:
            return "flux3"
        if "txtfusion" in pfx_str and "mod.lin" in pfx_str:
            return "krea2"
        if "joint_blocks" in pfx_str:
            return "sd3"
        if "double_blocks" in pfx_str and "single_transformer_blocks" in pfx_str:
            return "flux"
        if "input_blocks" in pfx_str and "output_blocks" in pfx_str:
            return "sdxl" if "up_blocks" in pfx_str else "sd15"

    return None


def _build_evidence(suffixes: Set[str], shapes: Dict, model_type: Optional[str], source: str) -> dict:
    """Возвращает evidence: источник и детали детекции.
    
    Args:
        suffixes: Суффиксы из fingerprint()
        shapes: Shapes из fingerprint()
        model_type: Определённый тип модели
        source: 'rules' | 'legacy_keys' | 'filename'
        
    Returns:
        Словарь с деталями детекции
    """
    if model_type is None:
        return {"status": "unknown", "source": source, "top_suffixes": sorted(suffixes)[:5]}

    return {
        "status": "matched",
        "source": source,
        "rule": model_type,
        "top_suffixes": sorted(suffixes)[:5],
    }


# ============================================================================
# Probe file — один проход: инвентаризация + детекция
# ============================================================================

_HDR_CACHE: dict[tuple, dict] = {}


def read_header(path: Path) -> dict:
    """Считывает заголовок safetensors с кэшем по (path, mtime_ns, size); возвращает копию."""
    path = Path(path)
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _HDR_CACHE:
        with path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            _HDR_CACHE[key] = json.loads(f.read(n))
        if len(_HDR_CACHE) > 32:
            _HDR_CACHE.clear()
    return {k: dict(v) if isinstance(v, dict) else v
            for k, v in _HDR_CACHE[key].items()}


def probe_file(path: Path, detect: bool = False) -> dict:
    """Один проход по заголовку: инвентаризация + (опционально) детекция.
    
    Считает только заголовок safetensors (первые 8 байт + JSON).
    Без загрузки тензоров, без torch.
    
    Args:
        path: Путь к .safetensors файлу
        detect: Добавлять ли model_type/quant detection (медленнее)
        
    Returns:
        Словарь с метаданными файла
    """
    hdr = read_header(path)
    meta = hdr.pop("__metadata__", None) or {}

    dtypes: Counter = Counter()
    gb: Counter = Counter()
    prefixes: Counter = Counter()
    scales: List[str] = []
    big_heap: List[Tuple[int, str, str, list]] = []

    scale_hints = SCALE_HINTS
    for key, t in hdr.items():
        off = t["data_offsets"]
        nbytes = off[1] - off[0]
        dt = t["dtype"]
        dtypes[dt] += 1
        gb[dt] += nbytes
        prefixes[key.split(".", 1)[0]] += 1

        if any(h in key for h in scale_hints):
            if len(scales) < 10:
                scales.append(key)

        numel = 1
        for s in t["shape"]:
            numel *= s
        if numel >= 1 << 20:
            heapq.heappush(big_heap, (numel, key, dt, t["shape"]))
            if len(big_heap) > 5:
                heapq.heappop(big_heap)

    big = sorted(big_heap, reverse=True)

    entry = {
        "name": path.name,
        "path": str(path.parent.name),
        "disk_gb": round(path.stat().st_size / 1024**3, 2),
        "tensors": len(hdr),
        "dtypes": dict(dtypes),
        "gb_by_dtype": {k: round(v / 1024**3, 2) for k, v in gb.items()},
        "prefixes": dict(prefixes.most_common(8)),
        "scale_keys_sample": scales,
        "scale_keys_total": sum(1 for k in hdr if any(h in k for h in scale_hints)),
        "largest": [{"key": k, "dtype": d, "shape": s} for _, k, d, s in big],
    }

    if detect:
        _enrich_entry(entry, path, hdr, meta)

    return entry


def _enrich_entry(entry: dict, path: Path, hdr: dict, meta: dict) -> None:
    """Детекция по fingerprint — без загрузки тензоров.
    
    Args:
        entry: Словарь метаданных (обновляется на месте)
        path: Путь к файлу
        hdr: Заголовок safetensors
        meta: Метаданные из __metadata__
    """
    try:
        suffixes, shapes = fingerprint(hdr)
        model_type = detect_from_fingerprint(suffixes, shapes)
        source = "rules"

        # Fallback: если fingerprint не определил, пробуем legacy keys
        if model_type is None:
            model_type = _detect_legacy(hdr, path.name.lower())
            source = "legacy_keys"

        quant = detect_quant_from_header(hdr)

        entry.update({
            "model_type": model_type or "unknown",
            "quantization": quant,
            "suffixes_count": len(suffixes),
            "evidence": _build_evidence(suffixes, shapes, model_type, source),
        })
        entry["quant_passport"] = quant_passport(hdr)
    except Exception as e:
        entry["detect_error"] = f"{type(e).__name__}: {str(e)[:160]}"


# ============================================================================
# GPU-тест FP8 scaled_mm
# ============================================================================

def probe_gpu(device: str) -> dict:
    """Тестирует FP8 scaled_mm на GPU.
    
    Args:
        device: CUDA device (например "cuda:0")
        
    Returns:
        Словарь с результатами тестов
    """
    if torch is None:
        return {"error": "torch не установлен"}
    cap = torch.cuda.get_device_capability(device)
    M, K, N = 128, 2048, 2048
    a = (torch.randn(M, K, device=device) / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(N, K, device=device) / 8).to(torch.float8_e4m3fn)
    one = torch.ones((), device=device)
    tests: dict = {}

    def run(tag, **kw):
        try:
            torch._scaled_mm(a, b.t(), out_dtype=torch.bfloat16, **kw)
            tests[tag] = "OK"
        except Exception as e:
            tests[tag] = f"{type(e).__name__}: {str(e)[:120]}"

    run("tensorwise", scale_a=one, scale_b=one)
    run("rowwise", scale_a=torch.ones(M, 1, device=device),
                    scale_b=torch.ones(1, N, device=device))
    run("tensorwise_bias", scale_a=one, scale_b=one,
        bias=torch.zeros(N, device=device, dtype=torch.bfloat16))

    # Block-scaled NVFP4 probe (sm_120 Blackwell)
    fp4 = getattr(torch, "float4_e2m1fn_x2", None)
    tests["has_float4_e2m1fn_x2"] = fp4 is not None
    tests["has_float8_e8m0fnu"] = hasattr(torch, "float8_e8m0fnu")
    if fp4 is not None:
        try:
            a4 = torch.randint(0, 255, (M, K // 2), device=device, dtype=torch.uint8).view(fp4)
            b4 = torch.randint(0, 255, (N, K // 2), device=device, dtype=torch.uint8).view(fp4)
            sa = torch.ones(M, K // 16, device=device, dtype=torch.float8_e4m3fn)
            sb = torch.ones(N, K // 16, device=device, dtype=torch.float8_e4m3fn)
            torch._scaled_mm(a4, b4.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
            tests["nvfp4_block16"] = "OK"
        except Exception as e:
            tests["nvfp4_block16"] = f"{type(e).__name__}: {str(e)[:120]}"

    # MXFP8 block32 probe (E8M0 scales)
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    tests["has_scaled_mm_v2"] = hasattr(torch, "_scaled_mm_v2")
    if e8m0 is not None:
        try:
            a8 = (torch.randn(M, K, device=device) / 8).to(torch.float8_e4m3fn)
            b8 = (torch.randn(N, K, device=device) / 8).to(torch.float8_e4m3fn)
            sa = torch.full((M, K // 32), 127, device=device, dtype=torch.uint8).view(e8m0)
            sb = torch.full((N, K // 32), 127, device=device, dtype=torch.uint8).view(e8m0)
            torch._scaled_mm(a8, b8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
            tests["mxfp8_block32_TN"] = "OK"
        except Exception as e:
            tests["mxfp8_block32_TN"] = f"{type(e).__name__}: {str(e)[:160]}"

    return {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device),
        "cap": f"sm_{cap[0]}{cap[1]}",
        "scaled_mm": tests,
    }


# ============================================================================
# CLI
# ============================================================================

def cmd_detect_file(file_path: Path) -> dict:
    """Анализирует один файл, возвращает полный отчёт."""
    entry = probe_file(file_path, detect=True)
    if safe_open is not None:
        try:
            with safe_open(str(file_path), framework="pt") as f:
                keys = list(f.keys())
        except Exception as e:
            entry["sd_analysis_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    return entry


def main() -> None:
    ap = argparse.ArgumentParser(description="Shape-based model detector from safetensors headers.")
    ap.add_argument("roots", nargs="*", type=Path, default=[])
    ap.add_argument("--gpu", help="CUDA device for FP8 scaled_mm test")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.out = args.out or (REPORTS_DIR / "probe_report.json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ap.add_argument("--detect", action="store_true", help="Add model/quant detection")
    ap.add_argument("--detect-file", type=Path, help="Analyze one file, print to stdout")
    args = ap.parse_args()

    if args.detect_file:
        print(json.dumps(cmd_detect_file(args.detect_file), indent=2, ensure_ascii=False))
        return

    report: dict = {}

    if args.gpu:
        report["gpu"] = probe_gpu(args.gpu)
        print(json.dumps(report["gpu"], indent=2, ensure_ascii=False))

    if args.roots:
        report["files"] = []
        for p in args.roots:
            if not p.is_dir():
                print(f"SKIP {p.name}: not a directory")
                continue
            for st in sorted(p.glob("*.safetensors")):
                try:
                    entry = probe_file(st, detect=args.detect)
                    report["files"].append(entry)
                except Exception as e:
                    print(f"SKIP {st.name} ({st.parent.name}/): {type(e).__name__}: {str(e)[:80]}")

        for r in report["files"]:
            line = f"{r['name']:<52} {r['disk_gb']:>6.2f}GB  {r['dtypes']}"
            if args.detect and "model_type" in r:
                line += f"  model={r['model_type']}  quant={r.get('quantization', '?')}"
            print(line)

    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] {args.out}")


if __name__ == "__main__":
    main()
