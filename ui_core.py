"""ui_core.py — чистые помощники web-UI (без Gradio и torch).

Вынесены из ui_simple.py, чтобы их можно было тестировать отдельно
и не держать в одном файле с разметкой/потоками.
"""
from __future__ import annotations

import random
from pathlib import Path

from config_defaults import MAX_MP, default_max_seq, preset_for
from config_loader import find_config_for_model, load_config


def fit_size(w, h, mtype=None):
    """Только сетка ×64 и диапазон слайдеров. Лимит Мп НЕ ужимает — проверяется отдельно."""
    w = max(512, min(4096, int(round(int(w) / 64)) * 64))
    h = max(512, min(4096, int(round(int(h) / 64)) * 64))
    return w, h


def over_mp(w, h) -> bool:
    # Бюджет по реальному выделению пайплайна (округление ВВЕРХ до 16).
    return (((int(w) + 15) // 16 * 16) * ((int(h) + 15) // 16 * 16)) / 1e6 > MAX_MP


def mp_text(w, h, mtype=None) -> str:
    mp = int(w) * int(h) / 1e6
    return f"{mp:.2f} Мп / лимит {MAX_MP:.2f}" + ("  ⛔ превышен — уменьши сам" if over_mp(w, h) else "  ✓")


def find_cfg(model_name: str, mtype: str, configs_dir=None):
    """Обёртка над единым поиском конфига (config_loader.find_config_for_model)."""
    return find_config_for_model(model_name, mtype, configs_dir)


def prepare_generation(model_name: str, prompt: str, folder: str, mtype: str, *,
                       cfg_finder=None, auto_create=None):
    """Проверки до запуска генерации. Возвращает (request_dict, error_text)."""
    if cfg_finder is None:
        cfg_finder = find_cfg
    if not model_name:
        return None, "Выбери модель (🔄)."
    model_path = Path(folder) / model_name
    if not model_path.is_file():
        return None, f"Файл не найден: {model_path}"
    cfg_path = cfg_finder(model_name, mtype)
    if cfg_path is None:
        if auto_create is None:
            from normalize_configs import auto_create_configs_for_folder as auto_create
        auto_create(folder)      # бутстрап модели, не сессии
        cfg_path = cfg_finder(model_name, mtype)
    if cfg_path is None:
        return None, "Конфиг не создался — смотри консоль: [!] Error processing …"
    if not (prompt or "").strip():
        return None, "Пустой промпт."
    return {"model_path": model_path, "cfg_path": cfg_path}, None


def generation_fields_from_config(cfg_path, mtype: str, model_name: str = "") -> dict:
    """Поля UI из generation-секции конфига с fallback на пресет модели."""
    p = preset_for(mtype, model_name or "")
    gen = (load_config(cfg_path).get("generation") or {})

    def _num(key, default, cast):
        value = gen.get(key)
        if value is None:
            return default
        try:
            return cast(value)
        except (TypeError, ValueError):
            return default

    return {
        "prompt": gen.get("prompt", ""),
        "negative_prompt": gen.get("negative_prompt", ""),
        "num_steps": _num("num_steps", p["num_steps"], int),
        "guidance_scale": _num("guidance_scale", p["guidance_scale"], float),
        "width": _num("width", p["width"], int),
        "height": _num("height", p["height"], int),
        "seed": gen.get("seed"),
        "num_images": _num("num_images", 1, int),
        "max_sequence_length": _num("max_sequence_length", default_max_seq(mtype), int),
    }


def normalize_generation_params(mtype: str, w, h, seed, num_images, *, rng=None):
    """Приводит размер/seed/кадры. Возвращает dict или ValueError с текстом для UI."""
    w0, h0 = int(w), int(h)
    w, h = fit_size(w0, h0, mtype)
    if over_mp(w, h):
        raise ValueError(
            f"Превышен лимит {MAX_MP:.2f} Мп: {w}×{h} = {w * h / 1e6:.2f} Мп. "
            f"Уменьши размер сам (например 1920×1856 или 4096×832)."
        )
    notes = []
    if (w, h) != (w0, h0):
        notes.append(f"размер {w0}×{h0} → {w}×{h} (кратно 64)")
    rng = rng or random
    sd = int(seed) if seed is not None and int(seed) >= 0 else rng.randint(0, 2**32 - 1)
    if seed is None or int(seed) < 0:
        notes.append(f"seed random → {sd}")
    n = max(1, int(num_images))
    return {"w": w, "h": h, "sd": sd, "n": n, "notes": notes, "note": " · ".join(notes)}
