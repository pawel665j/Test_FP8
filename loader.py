"""
loader.py — автономный загрузчик Krea2 (SingleStreamDiT + Qwen2-VL + Qwen VAE).
Без forge, без backend, без внешних зависимостей.
Только S:\test.
Использует fp8_gemm_patch.py для BF16→FP8 конвертации на Blackwell.
"""
import os
import sys
import time
import logging
import threading
from pathlib import Path
from typing import Optional, List

import torch
from safetensors.torch import load_file
from diffusers import (
    FluxTransformer2DModel,
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
)
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

logger = logging.getLogger("loader")

# Локальные пути
LOCAL_FLUX_TRANSFORMER_CONFIG = r"S:\test\models\flux\transformer_config\config.json"
LOCAL_QWEN_VAE = r"S:\test\models\vae\qwen_image_vae.safetensors"


# ============================================================================
# FP8 GEMM patch
# ============================================================================

def apply_fp8_gemm_patch():
    """Применяет FP8 GEMM патч для Blackwell (sm_120)."""
    FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
    _capable = {}

    def _fp8_supported(device_idx):
        if device_idx not in _capable:
            major, minor = torch.cuda.get_device_capability(device_idx)
            _capable[device_idx] = (major >= 9) and hasattr(torch, "_scaled_mm")
        return _capable[device_idx]

    if not hasattr(torch.nn.functional, '_original_linear'):
        torch.nn.functional._original_linear = torch.nn.functional.linear

        def _fp8_linear_impl(input, weight, bias=None):
            if input.dtype not in (torch.bfloat16, torch.float16):
                return torch.nn.functional._original_linear(input, weight, bias)
            if weight.dtype != torch.float8_e4m3fn:
                return torch.nn.functional._original_linear(input, weight, bias)
            if weight.device.type != "cuda":
                return torch.nn.functional._original_linear(input, weight, bias)
            input_device = input.device.index if input.device.type == "cuda" else 0
            if not _fp8_supported(input_device):
                return torch.nn.functional._original_linear(input, weight, bias)
            if input.dim() < 2:
                return torch.nn.functional._original_linear(input, weight, bias)
            in_features = input.shape[-1]
            if in_features % 16 != 0 or weight.shape[1] % 16 != 0:
                return torch.nn.functional._original_linear(input, weight, bias)
            try:
                original_shape = input.shape
                x2d = input.reshape(-1, in_features)
                mn, mx = x2d.aminmax()
                sx = (torch.maximum(mx, -mn).float() / FP8_MAX).clamp(min=1e-12)
                x8 = (x2d * (1.0 / sx).to(x2d.dtype)).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
                wmn, wmx = weight.aminmax()
                sw_val = (torch.maximum(wmx, -wmn).float() / FP8_MAX).clamp(min=1e-12)
                w_t = weight.t()
                if not w_t.is_contiguous():
                    w_t = w_t.contiguous()
                raw = torch._scaled_mm(x8, w_t, scale_a=sx, scale_b=sw_val, out_dtype=input.dtype)
                out = raw[0] if isinstance(raw, tuple) else raw
                if bias is not None:
                    out = out + bias
                out = out.reshape(*original_shape[:-1], weight.shape[0])
                return out
            except Exception:
                return torch.nn.functional._original_linear(input, weight, bias)

        torch.nn.functional.linear = _fp8_linear_impl
        print("[FP8] torch.nn.functional.linear patched for FP8 GEMM")


# ============================================================================
# Кэш и таймеры
# ============================================================================

_ENGINE_CACHE: dict = {}
_ENGINE_LOCK = threading.Lock()


def _get_cache_key(model_path: str, additional_state_dicts) -> str:
    additional_key = ""
    if additional_state_dicts:
        additional_key = "|".join(str(Path(p).resolve()) for p in additional_state_dicts)
    return f"{Path(model_path).resolve()}|{additional_key}"


class _Timer:
    def __init__(self):
        self._start = time.time()
        self._stage = self._start
        self._timings: dict = {}

    def checkpoint(self, name: str) -> float:
        elapsed = time.time() - self._stage
        self._timings[name] = elapsed
        self._stage = time.time()
        return elapsed

    def total(self) -> float:
        return time.time() - self._start

    def summary(self) -> str:
        return " | ".join(f"{k}: {v:.2f}s" for k, v in self._timings.items())


# ============================================================================
# Конвертация BF16 → FP8
# ============================================================================

def convert_bf16_to_fp8(state_dict: dict) -> dict:
    """Конвертирует BF16 веса в FP8 (torch.float8_e4m3fn) на лету."""
    fp8_sd = {}
    for k, v in state_dict.items():
        if v.dtype == torch.bfloat16:
            fp8_sd[k] = v.to(torch.float8_e4m3fn)
        else:
            fp8_sd[k] = v
    return fp8_sd


# ============================================================================
# Engine — автономный Krea2
# ============================================================================

class Krea2Engine:
    """Автономный engine для Krea2 генерации."""

    def __init__(self, pipe, model_path: Path, dtype: torch.dtype):
        self.pipe = pipe
        self.model_path = model_path
        self.dtype = dtype
        self._timer = _Timer()
        self._timer.checkpoint("init")

    def __call__(self, prompt, negative_prompt="", width=1024, height=1024,
                 num_steps=28, guidance_scale=5.5, seed=None, generator=None):
        """Вызов как diffusers pipeline."""
        if seed is None:
            seed = torch.randint(0, 2**31, (1,)).item()
        gen = generator or torch.Generator(device="cuda").manual_seed(seed)
        image = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            generator=gen,
        ).images[0]
        self._timer.checkpoint("generate_end")
        return image

    def get_learned_conditioning(self, prompt: str):
        """Получает conditioning для промпта."""
        return self.pipe.encode_prompt(prompt)[0]

    def decode_first_stage(self, samples):
        """Decode latent to image."""
        if hasattr(self.pipe.vae, 'decode'):
            decoded = self.pipe.vae.decode(samples / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
        else:
            decoded = samples
        return decoded


# ============================================================================
# forge_loader — автономный Krea2 с FP8 GEMM
# ============================================================================

def forge_loader(
    model_path,
    additional_state_dicts: Optional[List] = None,
    skip_cache: bool = False,
) -> Krea2Engine:
    """
    Загрузка Krea2 модели с FP8 GEMM патчем для Blackwell.
    Krea2 = FluxTransformer2D (SingleStreamDiT) + Qwen2-VL 4B + Qwen VAE
    """
    model_path = Path(model_path).resolve()
    cache_key = _get_cache_key(str(model_path), additional_state_dicts)

    # Кэш
    with _ENGINE_LOCK:
        if not skip_cache and cache_key in _ENGINE_CACHE:
            logger.info(f"Model found in cache. Fast reload...")
            return _ENGINE_CACHE[cache_key]

    timer = _Timer()
    timer.checkpoint("start")

    logger.info(f"Loading Krea2 model: {model_path.name}")

    # Загружаем safetensors
    state_dict = load_file(str(model_path))
    timer.checkpoint("load_safetensors")

    # Определяем dtype
    bf16_count = sum(1 for v in state_dict.values() if v.dtype == torch.bfloat16)
    total_count = len(state_dict)
    logger.info(f"Model dtype: BF16={bf16_count}/{total_count} tensors")

    # Конвертируем BF16 → FP8
    if bf16_count > 0:
        logger.info(f"Converting {bf16_count} BF16 tensors to FP8...")
        state_dict = convert_bf16_to_fp8(state_dict)
        timer.checkpoint("bf16_to_fp8")

    # Применяем FP8 GEMM патч
    logger.info("Applying FP8 GEMM patch...")
    apply_fp8_gemm_patch()
    timer.checkpoint("fp8_patch")

    # Создаём FluxTransformer2DModel из config
    logger.info("Creating FluxTransformer2DModel from config...")
    transformer = FluxTransformer2DModel.from_config(LOCAL_FLUX_TRANSFORMER_CONFIG)
    timer.checkpoint("create_transformer")

    # Загружаем веса модели в transformer
    logger.info("Loading model weights into transformer...")
    transformer.load_state_dict(state_dict, strict=False)
    timer.checkpoint("load_weights")

    # Создаём Qwen VAE
    logger.info("Loading Qwen VAE...")
    vae_sd = load_file(LOCAL_QWEN_VAE)
    vae = AutoencoderKL()
    vae.load_state_dict(vae_sd, strict=False)
    timer.checkpoint("load_vae")

    # Создаём scheduler
    logger.info("Creating scheduler...")
    scheduler = FlowMatchEulerDiscreteScheduler()
    timer.checkpoint("create_scheduler")

    # Создаём FluxPipeline (Krea2 использует FluxPipeline!)
    logger.info("Creating FluxPipeline...")
    pipe = FluxPipeline(
        transformer=transformer,
        vae=vae,
        scheduler=scheduler,
        text_encoder=None,
        tokenizer=None,
        text_encoder_2=None,
        tokenizer_2=None,
    )
    timer.checkpoint("create_pipeline")

    pipe = pipe.to("cuda")
    timer.checkpoint("to_cuda")

    # Создаём engine
    engine = Krea2Engine(pipe, model_path, torch.float16)

    # Кэшируем
    load_time = timer.total()
    with _ENGINE_LOCK:
        _ENGINE_CACHE[cache_key] = engine

    logger.info(f"Model loaded in {load_time:.2f}s [{timer.summary()}]")
    return engine


def clear_engine_cache():
    """Очищает кэш."""
    with _ENGINE_LOCK:
        _ENGINE_CACHE.clear()
        torch.cuda.empty_cache()


def get_cache_info():
    """Возвращает информацию о кэше."""
    with _ENGINE_LOCK:
        return {"entries": len(_ENGINE_CACHE)}
