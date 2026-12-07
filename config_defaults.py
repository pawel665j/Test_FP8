"""Единый источник дефолтов конфигов. Только словари, без torch/diffusers."""
from __future__ import annotations
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
CONFIGS_DIR = PROJECT_ROOT / "configs"
CONVERTED_SUBDIR = "_converted"

DEFAULT_PROMPTS = {
    "flux2": ("A head-and-shoulders portrait of a young woman, soft window light "
              "from the left, neutral grey background, shot on 85mm lens, "
              "natural skin, sharp focus on the eyes."),
    "krea2": ("A cinematic head-and-shoulders portrait, soft diffused daylight, "
              "neutral background, 85mm lens, natural skin texture."),
    "other": "",
}

PRESETS = {
    "flux2_base":      dict(num_steps=32, guidance_scale=4.0, width=832,  height=1152),
    "flux2_distilled": dict(num_steps=8,  guidance_scale=1.0, width=1024, height=1024),
    "krea2":           dict(num_steps=8,  guidance_scale=0.0, width=1024, height=1024),
    "other":           dict(num_steps=28, guidance_scale=5.5, width=512,  height=768),
}

PRESET_KEY = {("flux2", "base"): "flux2_base", ("flux2", "distilled"): "flux2_distilled",
              ("krea2", "turbo"): "krea2"}

# Разрешения для выбора в сессии
SIZES = [
    ("верт 832x1216", 832, 1216),
    ("верт 896x1344", 896, 1344),
    ("квадр 1024x1024", 1024, 1024),
    ("порт 1024x1408", 1024, 1408),
    ("гор 1216x832", 1216, 832),
    ("гор 1344x896", 1344, 896),
]


def is_converted(name: str) -> bool:
    n = name.lower()
    return "_bf16" in n or "_converted" in n


def variant(model_type: str, model_name: str = "", explicit: str | None = None) -> str:
    """Вариант модели для пресета.

    explicit — явный вариант из конфига/metadata (приоритет).
    model_name — legacy fallback для миграции (имя файла).
    """
    if (model_type, explicit) in PRESET_KEY:
        return PRESET_KEY[(model_type, explicit)]
    if model_type == "flux2":
        return "flux2_base" if "base" in model_name.lower() else "flux2_distilled"
    if model_type == "krea2":
        return "krea2_raw" if ("raw" in model_name.lower() or "base" in model_name.lower()) else "krea2"
    return model_type if model_type in PRESETS else "other"


def preset_for(model_type: str, model_name: str = "", explicit: str | None = None) -> dict:
    return dict(PRESETS[variant(model_type, model_name, explicit)])


def resolve(model_type: str, model_name: str, cfg_gen: dict, session: dict, explicit: str | None = None) -> tuple:
    """Резолв параметров: session > config > preset.

    Returns:
        (params: dict, source: dict) — значения и источник каждого ключа.
    """
    pr = preset_for(model_type, model_name, explicit)
    params, source = {}, {}
    for k in ("prompt", "negative_prompt", "width", "height",
              "num_steps", "guidance_scale", "seed", "num_images"):
        if k in session:
            params[k], source[k] = session[k], "session"
        elif k in ("prompt", "negative_prompt"):
            v = cfg_gen.get(k)
            if v:
                params[k], source[k] = v, "config"
            else:
                params[k] = DEFAULT_PROMPTS.get(model_type, "") if k == "prompt" else ""
                source[k] = "preset"
        elif cfg_gen.get(k) is not None:  # 0.0 — валидное, не falsy
            params[k], source[k] = cfg_gen[k], "config"
        else:
            params[k] = pr.get(k, 1 if k == "num_images" else None)
            source[k] = "preset"
    return params, source


def print_params(p: dict, src: dict):
    """Печать параметров с источниками — лечение вранья."""
    from colors import section, info
    section("ПАРАМЕТРЫ", "⚙")
    info(f"prompt   [{src['prompt']}] {p['prompt'][:90]}")
    info(f"negative [{src['negative_prompt']}] {p.get('negative_prompt') or '(пусто)'}")
    info(f"size     [{src['width']}] {p['width']}x{p['height']}")
    info(f"steps    [{src['num_steps']}] {p['num_steps']}")
    info(f"CFG      [{src['guidance_scale']}] {p['guidance_scale']}")
    info(f"seed     [{src['seed']}] {p['seed'] if p['seed'] is not None else 'random'}")
    info(f"кадров   [{src['num_images']}] {p['num_images']}")


def make_config(model_path, model_type: str, explicit: str | None = None) -> dict:
    p = Path(model_path)
    pr = preset_for(model_type, p.name, explicit)
    known = model_type in ("flux2", "krea2")
    return {
        "_comment": f"{model_type} / {variant(model_type, p.name)} — авто-конфиг",
        "devices": {"generation": "cuda:0", "upscale": "cuda:0"},
        "model": {
            "models_dir": str(p.parent), "model_filename": p.name,
            "torch_dtype": "bfloat16" if known else "float16",
            "force_fp32": False, "use_safetensors": True, "add_watermark": False,
        },
        "generation": {
            "prompt": DEFAULT_PROMPTS.get(model_type, ""),
            "negative_prompt": "",
            "width": pr["width"], "height": pr["height"],
            "num_steps": pr["num_steps"], "guidance_scale": pr["guidance_scale"],
            "num_images": 1, "seed": None,
        },
        # Справочная секция: генератор её НЕ читает.
        # Реальный шедулер — FlowMatchEulerDiscrete из HF-репо + динамический mu.
        "scheduler": {
            "type": "FlowMatchEulerDiscreteScheduler" if known else "DPMSolverMultistepScheduler",
            "use_karras_sigmas": not known,
            "use_dynamic_shifting": known,
            "_note": "informational only",
        },
        "output": {"output_dir": "S:/test/output",
                   "format": "PNG", "quality": 100},
        "performance": {
            "enable_xformers": False, "enable_vae_slicing": True,
            "enable_vae_tiling": False, "enable_attention_slicing": False,
            "enable_cpu_offload": False,
            "enable_model_cpu_offload": False,   # ручная раскладка по 2 GPU
        },
        "presets_file": "",
        "upscale": {"enabled": False, "scale": 2, "type": "model", "tile_pad": 128,
                    "parallel": True, "denoise_strength": 0.32, "num_steps": 24,
                    "guidance_scale": 5.5, "tile_width": 512, "tile_height": 768,
                    "offload_mode": "none", "enable_xformers": False},
    }


def apply_defaults(cfg: dict, model_type: str, model_name: str = "", explicit: str | None = None) -> list:
    """Дозаполняет пустое, правит опасное. Валидные значения пользователя не трогает.
    Возвращает список изменений для лога."""
    ch, pr = [], preset_for(model_type, model_name, explicit)
    v = variant(model_type, model_name, explicit)
    gen = cfg.setdefault("generation", {})
    if not gen.get("prompt"):
        gen["prompt"] = DEFAULT_PROMPTS.get(model_type, "")
        ch.append("prompt ← default")
    for k in ("width", "height", "num_steps", "guidance_scale", "num_images"):
        if gen.get(k) is None:
            gen[k] = pr[k]
            ch.append(f"{k} ← {pr[k]}")
    gen.setdefault("negative_prompt", "")
    gen.setdefault("seed", None)

    g, s = gen.get("guidance_scale", 1.0), gen.get("num_steps", pr["num_steps"])
    if v == "flux2_distilled":
        if g > 1.0:
            gen["guidance_scale"] = 1.0
            ch.append(f"CFG {g} → 1.0 (distilled: CFG игнорируется)")
        if s > 16:
            gen["num_steps"] = 8
            ch.append(f"steps {s} → 8 (distilled: 4-8 достаточно)")
    elif v == "flux2_base":
        if g <= 1.0:
            gen["guidance_scale"] = 4.0
            ch.append(f"CFG {g} → 4.0 (base без CFG = мыло)")
        if s < 20:
            gen["num_steps"] = 32
            ch.append(f"steps {s} → 32 (base недожог при <20)")
    elif v == "krea2":
        if s > 12:
            gen["num_steps"] = 8
            ch.append(f"steps {s} → 8 (turbo: 8 достаточно)")

    m = cfg.setdefault("model", {})
    if model_type in ("flux2", "krea2") and m.get("torch_dtype") != "bfloat16":
        ch.append(f"torch_dtype {m.get('torch_dtype')} → bfloat16")
        m["torch_dtype"] = "bfloat16"
    perf = cfg.setdefault("performance", {})
    if perf.get("enable_model_cpu_offload"):
        perf["enable_model_cpu_offload"] = False
        ch.append("model_cpu_offload → False (2 GPU вручную)")
    return ch
