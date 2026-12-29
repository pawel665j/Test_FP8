"""Process-level generator cache with three residency levels.

Level 1 — VRAM-resident: transformer fp8 on GPU0 + TE on GPU1 (0 s repeat)
Level 2 — RAM-parked: transformer fp8 in RAM (~8.9 GB), TE stays on GPU1 (~1-2 s reload)
Level 3 — disk: _bf16_v2.safetensors (~40-60 s cold start)

TE (Qwen3 NF4) is NEVER parked — it lives on GPU1 permanently.
"""
from __future__ import annotations

import gc
import logging
import torch
from pathlib import Path

logger = logging.getLogger(__name__)
_CACHE: dict = {}
_ORDER: list = []


def key_for(model_path, repo: str) -> str:
    """Unique cache key based on resolved path, repo, and file mtime."""
    p = Path(model_path)
    return f"{p.resolve()}|{repo}|{p.stat().st_mtime_ns}"


def get(generator_class, app_config, model_path, repo):
    """Get or create a generator from the process-level cache.

    If the generator was evicted to RAM, reloads transformer+VAE to GPU0.
    If VRAM is full, evicts the LRU entry before creating a new one.
    """
    k = key_for(model_path, repo)

    if k in _CACHE:
        gen = _CACHE[k]
        gen.ensure_on_gpu()          # from RAM if parked
        if k in _ORDER:
            _ORDER.remove(k)
        _ORDER.append(k)
        return gen

    # VRAM full — evict LRU
    evict_all()

    gen = generator_class(app_config)
    gen.ensure_on_gpu()
    _CACHE[k] = gen
    _ORDER.append(k)
    return gen


def evict_all():
    """Unload all cached generators and free VRAM/RAM."""
    for k in list(_ORDER):
        gen = _CACHE.pop(k, None)
        if gen is not None:
            try:
                gen.unload()
            except Exception as e:
                logger.warning("unload failed for %s: %s", k, e)
    _ORDER.clear()
    gc.collect()
    torch.cuda.empty_cache()
