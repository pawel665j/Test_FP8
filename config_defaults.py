"""Единый источник дефолтов конфигов. Только словари, без torch/diffusers."""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path

from config_loader import CONFIGS_DIR, is_converted
from paths import OUTPUT_DIR
CONVERTED_SUBDIR = "_converted"
MAX_MP = 3.63   # общий лимит Web-UI по мегапикселям (для всех моделей)
DEFAULT_MAX_SEQ = 2048                 # единый дефолт для всех моделей
_MAX_SEQ_BY_MODEL: dict[str, int] = {} # пусто = нет исключений; нужен override — впиши сюда

# алиасы для совместимости со старыми импортами
DEFAULT_MAX_SEQ_FLUX2 = DEFAULT_MAX_SEQ
DEFAULT_MAX_SEQ_KREA2 = DEFAULT_MAX_SEQ

def default_max_seq(model_type: str) -> int:
    return _MAX_SEQ_BY_MODEL.get(model_type, DEFAULT_MAX_SEQ)


def get_krea_w8a8(cfg: dict | None) -> bool:
    """Эффективный w8a8 для Krea2: явный false в конфиге уважается."""
    model_cfg = (cfg or {}).get("model") or {}
    value = model_cfg.get("w8a8")
    return DEFAULT_KREA_W8A8 if value is None else bool(value)


def get_max_seq(cfg: dict | None, model_type: str) -> int:
    """Прочитать generation.max_sequence_length с дефолтом по типу модели."""
    raw = ((cfg or {}).get("generation") or {}).get("max_sequence_length")
    if raw is None:
        return default_max_seq(model_type)
    try:
        value = int(raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"max_sequence_length должен быть целым положительным числом: {raw!r}") from e
    if value <= 0:
        raise ValueError(f"max_sequence_length должен быть > 0: {value}")
    return value

GEN_KEYS = ("prompt", "negative_prompt", "width", "height",
            "num_steps", "guidance_scale", "seed", "num_images")


@dataclass
class GenerationParams:
    """Параметры генерации: поля + dict-совместимый доступ для старого кода."""
    prompt: str = ""
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    num_steps: int = 28
    guidance_scale: float = 0.0
    seed: int | None = None
    num_images: int = 1

    def keys(self):
        return GEN_KEYS

    def __iter__(self):
        return iter(GEN_KEYS)

    def __len__(self):
        return len(GEN_KEYS)

    def __contains__(self, key):
        return key in GEN_KEYS

    def __getitem__(self, key):
        if key not in GEN_KEYS:
            raise KeyError(key)
        return getattr(self, key)

    def __setitem__(self, key, value):
        if key not in GEN_KEYS:
            raise KeyError(key)
        setattr(self, key, value)

    def get(self, key, default=None):
        return getattr(self, key, default) if key in GEN_KEYS else default

    def items(self):
        return [(k, getattr(self, k)) for k in GEN_KEYS]

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in GEN_KEYS}

    @classmethod
    def from_dict(cls, data: dict):
        return cls(**{k: data[k] for k in GEN_KEYS if k in data})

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
    "krea2":           dict(num_steps=8,  guidance_scale=0.0, width=832,  height=1216),
    "other":           dict(num_steps=28, guidance_scale=5.5, width=832,  height=1152),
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
        return "krea2"
    return model_type if model_type in PRESETS else "other"


def preset_for(model_type: str, model_name: str = "", explicit: str | None = None) -> dict:
    return dict(PRESETS[variant(model_type, model_name, explicit)])


def resolve(model_type: str, model_name: str, cfg_gen: dict, session: dict, explicit: str | None = None) -> tuple:
    """Резолв параметров: session > config > preset.

    Returns:
        (params: GenerationParams, source: dict) — значения и источник каждого ключа.
    """
    pr = preset_for(model_type, model_name, explicit)
    params, source = {}, {}
    for k in GEN_KEYS:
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
    return GenerationParams.from_dict(params), source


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
    model_cfg = {
        "models_dir": str(p.parent), "model_filename": p.name,
        "torch_dtype": "bfloat16" if known else "float16",
        "force_fp32": False, "use_safetensors": True, "add_watermark": False,
    }
    if model_type == "krea2":
        model_cfg["w8a8"] = DEFAULT_KREA_W8A8
    return {
        "_comment": f"{model_type} / {variant(model_type, p.name)} — авто-конфиг",
        "devices": {"generation": "cuda:0"},
        "model": model_cfg,
        "generation": {
            "prompt": DEFAULT_PROMPTS.get(model_type, ""),
            "negative_prompt": "",
            "width": pr["width"], "height": pr["height"],
            "num_steps": pr["num_steps"], "guidance_scale": pr["guidance_scale"],
            "num_images": 1, "seed": None,
            "max_sequence_length": default_max_seq(model_type),
        },
        # Справочная секция: генератор её НЕ читает.
        # Реальный шедулер — FlowMatchEulerDiscrete из HF-репо + динамический mu.
        "scheduler": {
            "type": "FlowMatchEulerDiscreteScheduler",
            "use_dynamic_shifting": known,
            "_note": "informational only",
        },
        "output": {"output_dir": str(OUTPUT_DIR),
                   "format": "PNG", "quality": 100},
        "performance": {
            "enable_xformers": False, "enable_vae_slicing": True,
            "enable_vae_tiling": False, "enable_attention_slicing": False,
            "enable_cpu_offload": False,
            "enable_model_cpu_offload": False,   # ручная раскладка по 2 GPU
        },
        "presets_file": "",
    }


def build_model_config(model_path, model_type: str, *, variant: str | None = None,
                       output_dir: str | None = None) -> dict:
    """Создать конфиг модели из шаблона (без записи на диск)."""
    cfg = make_config(model_path, model_type, explicit=variant or None)
    cfg.setdefault("model", {})["model_type"] = model_type
    if variant is not None:
        cfg["model"]["variant"] = variant
    if output_dir is not None:
        cfg["output"]["output_dir"] = output_dir
    return cfg


def _fill_generation_defaults(gen: dict, model_type: str, pr: dict) -> list:
    ch = []
    if not gen.get("prompt"):
        gen["prompt"] = DEFAULT_PROMPTS.get(model_type, "")
        ch.append("prompt ← default")
    for k in ("width", "height", "num_steps", "guidance_scale", "num_images"):
        if gen.get(k) is None:
            gen[k] = pr[k]
            ch.append(f"{k} ← {pr[k]}")
    gen.setdefault("negative_prompt", "")
    gen.setdefault("seed", None)
    gen.setdefault("max_sequence_length", default_max_seq(model_type))
    return ch


def _sanitize_generation(gen: dict, v: str, pr: dict) -> list:
    ch = []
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
    return ch


def _normalize_model_settings(cfg: dict, model_type: str) -> list:
    ch = []
    m = cfg.setdefault("model", {})
    if model_type in ("flux2", "krea2") and m.get("torch_dtype") != "bfloat16":
        ch.append(f"torch_dtype {m.get('torch_dtype')} → bfloat16")
        m["torch_dtype"] = "bfloat16"
    if model_type == "krea2" and m.get("w8a8") is None:
        m["w8a8"] = DEFAULT_KREA_W8A8
        ch.append(f"w8a8 ← {str(DEFAULT_KREA_W8A8).lower()} (по умолчанию)")
    perf = cfg.setdefault("performance", {})
    if perf.get("enable_model_cpu_offload"):
        perf["enable_model_cpu_offload"] = False
        ch.append("model_cpu_offload → False (2 GPU вручную)")
    return ch


def apply_defaults(cfg: dict, model_type: str, model_name: str = "", explicit: str | None = None) -> list:
    """Дозаполняет пустое, правит опасное. Валидные значения пользователя не трогает.
    Возвращает список изменений для лога."""
    pr = preset_for(model_type, model_name, explicit)
    v = variant(model_type, model_name, explicit)
    gen = cfg.setdefault("generation", {})
    ch = _fill_generation_defaults(gen, model_type, pr)
    ch += _sanitize_generation(gen, v, pr)
    ch += _normalize_model_settings(cfg, model_type)
    return ch
