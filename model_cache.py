"""Process-level generator cache with three residency levels.

Level 1 — VRAM-resident: transformer fp8 on GPU0 + TE on GPU1 (0 s repeat)
Level 2 — RAM-parked (Krea2): transformer+VAE in RAM, TE stays on GPU1
Level 3 — disk: cold reload

Krea2 LRU-вытеснение паркует слот через park_to_ram(); генераторы без park
(Flux2Generator) выгружаются через unload().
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


def _park_or_drop(k: str, gen) -> bool:
    """Park Krea2 в RAM; для генераторов без park — unload и удалить из кэша."""
    park = getattr(gen, "park_to_ram", None)
    if callable(park):
        try:
            park()
            return True
        except Exception as e:
            logger.warning("park failed for %s: %s", k, e)
    _CACHE.pop(k, None)
    try:
        gen.unload()
    except Exception as e:
        logger.warning("unload failed for %s: %s", k, e)
    return False


def _park_others(keep_key: str):
    """Освободить VRAM: припарковать/выгрузить все слоты кроме keep_key."""
    for other_k in list(_ORDER):
        if other_k == keep_key:
            continue
        gen = _CACHE.get(other_k)
        if gen is None:
            _ORDER.remove(other_k)
            continue
        if getattr(gen, "_parked", False):
            continue
        if not _park_or_drop(other_k, gen):
            if other_k in _ORDER:
                _ORDER.remove(other_k)
    gc.collect()
    torch.cuda.empty_cache()


def get(generator_class, app_config, model_path, repo):
    """Get or create a generator from the process-level cache.

    Krea2 LRU-слоты паркуются в RAM вместо unload; Flux2 без park выгружается.
    """
    k = key_for(model_path, repo)

    if k in _CACHE:
        gen = _CACHE[k]
        _park_others(k)
        gen.ensure_on_gpu()          # from RAM if parked
        if k in _ORDER:
            _ORDER.remove(k)
        _ORDER.append(k)
        return gen

    # VRAM освобождаем: Krea2 → RAM (Level 2), остальные → unload
    _park_others(None)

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
    _CACHE.clear()
    gc.collect()
    torch.cuda.empty_cache()
