"""
Модуль выбора стратегии обработки промптов на основе ModelProfile.
Каждая стратегия — самостоятельный класс с методом execute().
"""
import torch
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod

from .inspector import ModelProfile
from .truncate import truncate_prompt_smart
from .embeddings_sd15 import create_sd15_embeddings
from .embeddings_sdxl import create_sdxl_embeddings
from .chunking import chunk_prompt
from .tokenizer import count_tokens


class PromptStrategy(ABC):
    """Базовый класс стратегии обработки промптов."""

    name: str = "base"

    @abstractmethod
    def execute(self, prompt: str, negative_prompt: str, pipe: Any,
                dtype: torch.dtype, clip_skip: int, do_cfg: bool) -> Dict[str, Any]:
        """
        Выполняет стратегию и возвращает результат.
        Результат: dict с prompt_embeds / pooled_prompt_embeds ИЛИ prompt / negative_prompt.
        """
        pass


class StringsStrategy(PromptStrategy):
    """
    Стратегия "strings" — обрезаем до лимита токенов, возвращаем строки.
    Самая безопасная стратегия, используется как fallback.
    """
    name = "strings"

    def execute(self, prompt: str, negative_prompt: str, pipe: Any,
                dtype: torch.dtype, clip_skip: int, do_cfg: bool) -> Dict[str, Any]:
        print(f"  [STRATEGY] Using {self.name}: truncated strings")

        max_tokens = 77
        if hasattr(pipe, "tokenizer"):
            # Для Flux max_sequence_length=512
            if hasattr(pipe, "transformer") and not hasattr(pipe, "unet"):
                max_tokens = 512
            tokenizer = pipe.tokenizer
            prompt, _ = truncate_prompt_smart(prompt, tokenizer, max_tokens)
            negative_prompt, _ = truncate_prompt_smart(negative_prompt, tokenizer, max_tokens)

        return {
            "prompt": prompt,
            "negative_prompt": negative_prompt if do_cfg else "",
        }


class ChunkedStringsStrategy(PromptStrategy):
    """
    Стратегия "chunked_strings" — для SD 1.5.
    Разбиваем на чанки по 75 токенов, склеиваем через запятые, возвращаем строку.
    Проще чем эмбеддинги, но без averaging.
    """
    name = "chunked_strings"

    def execute(self, prompt: str, negative_prompt: str, pipe: Any,
                dtype: torch.dtype, clip_skip: int, do_cfg: bool) -> Dict[str, Any]:
        print(f"  [STRATEGY] Using {self.name}: chunked strings for SD 1.5")

        tokenizer = pipe.tokenizer if hasattr(pipe, "tokenizer") else None
        if tokenizer:
            prompt = self._chunk_and_join(prompt, tokenizer)
            negative_prompt = self._chunk_and_join(negative_prompt, tokenizer) if negative_prompt else ""

        return {
            "prompt": prompt,
            "negative_prompt": negative_prompt if do_cfg else "",
        }

    @staticmethod
    def _chunk_and_join(text: str, tokenizer) -> str:
        if not text:
            return text
        token_count = count_tokens(tokenizer, text)
        if token_count <= 75:
            return text
        chunks = chunk_prompt(text, tokenizer, max_length=77)
        # Склеиваем через запятые — токенизатор сам обрежет до 77 при вызове pipe()
        return ", ".join(chunks)


class SD15EmbeddingsStrategy(PromptStrategy):
    """
    Стратегия "sd15_embeddings" — эмбеддинги с weighted averaging чанков.
    
    Раздельная обработка:
    - Промпт и негативный промпт проверяются отдельно
    - Если оба <= 75 токенов → строки (экономия VRAM)
    - Если хотя бы один > 75 → embeddings для обоих (гарантия)
    
    Pipe не поддерживает смешанный ввод (строки + embeddings), поэтому
    при длинном негативном промпте создаём embeddings для обоих.
    """
    name = "sd15_embeddings"

    def execute(self, prompt: str, negative_prompt: str, pipe: Any,
                dtype: torch.dtype, clip_skip: int, do_cfg: bool) -> Dict[str, Any]:
        tokenizer = pipe.tokenizer
        prompt_tokens = count_tokens(tokenizer, prompt)
        neg_tokens = count_tokens(tokenizer, negative_prompt) if do_cfg and negative_prompt else 0
        
        # Оба короткие → строки (оптимально)
        if prompt_tokens <= 75 and neg_tokens <= 75:
            print(f"  [STRATEGY] {self.name}: prompt ({prompt_tokens} tokens), negative ({neg_tokens} tokens) — both short, using raw strings")
            return {
                "prompt": prompt,
                "negative_prompt": negative_prompt if do_cfg else "",
            }
        
        # Хотя бы один длинный → embeddings для обоих
        print(f"  [STRATEGY] {self.name}: prompt ({prompt_tokens} tokens), negative ({neg_tokens} tokens) — creating embeddings")
        return create_sd15_embeddings(
            prompt, negative_prompt,
            pipe.text_encoder, pipe.tokenizer,
            dtype, clip_skip, do_cfg
        )


class SDXLEmbeddingsStrategy(PromptStrategy):
    """
    Стратегия для SDXL.
    
    Раздельная обработка:
    - Промпт и негативный промпт проверяются отдельно
    - Если оба <= 77 токенов → строки (экономия ресурсов)
    - Если хотя бы один > 77 → dual embeddings (гарантия)
    
    Pipe не поддерживает смешанный ввод, поэтому при длинном негативе
    создаём embeddings для обоих.
    """
    name = "sdxl_dual_embeddings"

    def execute(self, prompt: str, negative_prompt: str, pipe: Any,
                dtype: torch.dtype, clip_skip: int, do_cfg: bool) -> Dict[str, Any]:
        tokenizer = pipe.tokenizer
        prompt_tokens = count_tokens(tokenizer, prompt)
        neg_tokens = count_tokens(tokenizer, negative_prompt) if do_cfg and negative_prompt else 0
        
        # Оба короткие → строки
        if prompt_tokens <= 77 and neg_tokens <= 77:
            print(f"  [STRATEGY] {self.name}: prompt ({prompt_tokens} tokens), negative ({neg_tokens} tokens) — both short, using raw strings")
            return {
                "prompt": prompt,
                "negative_prompt": negative_prompt if do_cfg else "",
            }
        
        # Хотя бы один длинный → dual embeddings
        print(f"  [STRATEGY] {self.name}: prompt ({prompt_tokens} tokens), negative ({neg_tokens} tokens) — using dual embeddings")
        return create_sdxl_embeddings(
            prompt, negative_prompt,
            pipe.text_encoder, pipe.text_encoder_2,
            pipe.tokenizer, pipe.tokenizer_2,
            dtype, clip_skip, do_cfg
        )


class FluxStringsStrategy(PromptStrategy):
    """
    Стратегия "flux_strings" — Flux работает только со строками.
    max_sequence_length=512, обрезаем до 512 токенов.
    """
    name = "flux_strings"

    def execute(self, prompt: str, negative_prompt: str, pipe: Any,
                dtype: torch.dtype, clip_skip: int, do_cfg: bool) -> Dict[str, Any]:
        print(f"  [STRATEGY] Using {self.name}: Flux strings (max 512 tokens)")

        tokenizer = pipe.tokenizer if hasattr(pipe, "tokenizer") else None
        if tokenizer:
            prompt, _ = truncate_prompt_smart(prompt, tokenizer, 512)
            negative_prompt, _ = truncate_prompt_smart(negative_prompt, tokenizer, 512)

        return {
            "prompt": prompt,
            "negative_prompt": negative_prompt if do_cfg else "",
        }


class SD3EmbeddingsStrategy(PromptStrategy):
    """
    Заглушка для SD3 — три энкодера.
    Пока не реализовано, fallback на strings.
    """
    name = "sd3_embeddings"

    def execute(self, prompt: str, negative_prompt: str, pipe: Any,
                dtype: torch.dtype, clip_skip: int, do_cfg: bool) -> Dict[str, Any]:
        print(f"  [STRATEGY] Using {self.name}: SD3 not yet implemented, falling back to strings")

        tokenizer = pipe.tokenizer if hasattr(pipe, "tokenizer") else None
        if tokenizer:
            prompt, _ = truncate_prompt_smart(prompt, tokenizer, 77)
            negative_prompt, _ = truncate_prompt_smart(negative_prompt, tokenizer, 77)

        return {
            "prompt": prompt,
            "negative_prompt": negative_prompt if do_cfg else "",
        }


class StrategyRouter:
    """Выбирает подходящую стратегию на основе ModelProfile."""

    @staticmethod
    def select(profile: ModelProfile) -> PromptStrategy:
        """
        Выбирает стратегию по приоритету:
        1. offload_active -> StringsStrategy (критично)
        2. Семейство -> соответствующая стратегия
        3. Если embeddings-стратегия выбрана, но fallback_to_strings -> StringsStrategy
        4. Неизвестное семейство -> StringsStrategy
        """
        if profile.is_offload:
            print(f"  [ROUTER] StringsStrategy (reason: model CPU offload is active)")
            return StringsStrategy()

        if profile.model_type == "sd15":
            if profile.supports_embeddings and not profile.fallback_to_strings:
                print(f"  [ROUTER] SD15EmbeddingsStrategy (reason: sd15 family, embeddings supported)")
                return SD15EmbeddingsStrategy()
            else:
                print(f"  [ROUTER] ChunkedStringsStrategy (reason: sd15 family, embeddings disabled)")
                return ChunkedStringsStrategy()

        if profile.model_type == "sdxl":
            if profile.supports_embeddings and profile.encoder_count >= 2 and not profile.fallback_to_strings:
                print(f"  [ROUTER] SDXLEmbeddingsStrategy (reason: sdxl family, dual encoder, no offload)")
                return SDXLEmbeddingsStrategy()
            else:
                reason = "missing second encoder or embeddings disabled"
                print(f"  [ROUTER] StringsStrategy (reason: {reason})")
                return StringsStrategy()

        if profile.model_type == "flux":
            print(f"  [ROUTER] FluxStringsStrategy (reason: flux family)")
            return FluxStringsStrategy()

        if profile.model_type == "sd3":
            print(f"  [ROUTER] SD3EmbeddingsStrategy (reason: sd3 family)")
            return SD3EmbeddingsStrategy()

        # Неизвестное семейство — безопасный fallback
        print(f"  [ROUTER] StringsStrategy (reason: unknown family '{profile.model_type}')")
        return StringsStrategy()
