import torch
from typing import Dict, List, Tuple, Optional, Any

SD15_MAX_LENGTH = 77
SDXL_MAX_LENGTH = 77


def count_tokens(tokenizer, text: str) -> int:
    """Считает количество контентных токенов (без BOS/EOS)."""
    if not text or not tokenizer:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def count_tokens_with_special(tokenizer, text: str) -> int:
    """Считает токены включая special tokens (BOS/EOS)."""
    if not text or not tokenizer:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=True))


def split_by_break(prompt: str) -> List[str]:
    """
    Разбивает промпт по маркеру BREAK.
    BREAK используется в Pony и для явного разделения чанков.
    """
    if not prompt:
        return [""]
    parts = [p.strip() for p in prompt.split("BREAK")]
    parts = [p for p in parts if p]
    return parts if parts else [""]


def get_tokenizer_info(pipe) -> Optional[Dict]:
    if pipe is None:
        return None
    info = {}
    if hasattr(pipe, "tokenizer"):
        info["tokenizer_vocab_size"] = len(pipe.tokenizer)
    if hasattr(pipe, "tokenizer_2"):
        info["tokenizer_2_vocab_size"] = len(pipe.tokenizer_2)
    return info


def validate_prompt(prompt: str, pipe, dtype: torch.dtype) -> Dict[str, Any]:
    """Валидация промпта: подсчёт токенов, проверка лимитов, оценка памяти."""
    from .inspector import ModelInspector
    profile = ModelInspector.analyze(pipe)
    max_tokens = profile.max_tokens_clip_l if profile else 77
    tokenizer = pipe.tokenizer if hasattr(pipe, "tokenizer") else None
    if tokenizer is None:
        return {
            "token_counts": [],
            "warnings": ["No tokenizer available"],
            "memory_estimate_mb": 0.0
        }
    token_count = count_tokens(tokenizer, prompt)
    is_within = token_count <= max_tokens
    warnings = []
    if not is_within:
        warnings.append(f"Prompt has {token_count} tokens, but max is {max_tokens}. Will be truncated.")
    return {
        "token_counts": [{"token_count": token_count, "max_length": max_tokens, "is_within_limit": is_within}],
        "warnings": warnings,
        "memory_estimate_mb": token_count * 0.01  # приблизительно
    }
