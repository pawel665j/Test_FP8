"""
Модуль безопасности: перехватывает ошибки при создании эмбеддингов
и автоматически переключается на более простые стратегии.

Возможности:
- Проверка NaN/Inf в тензорах
- Понижение стратегии при ошибках (embeddings → chunked → strings)
- Кэширование стабильных стратегий для повторных вызовов
- Permanent fallback для "мертвых" моделей
- История стратегий для отладки
"""

import torch
from typing import Dict, Any, Optional, List

from .inspector import ModelProfile
from .router import (
    StrategyRouter,
    PromptStrategy,
    StringsStrategy,
    ChunkedStringsStrategy,
    SD15EmbeddingsStrategy,
    SDXLEmbeddingsStrategy,
    FluxStringsStrategy,
    SD3EmbeddingsStrategy,
)


class SafetyNet:
    """
    Обёртка над созданием эмбеддингов с автоматическим fallback.
    Если стратегия падает или возвращает NaN/Inf — понижает стратегию.
    """

    def __init__(self, router: Optional[StrategyRouter] = None, max_retries: int = 2):
        self.router = router or StrategyRouter()
        self.max_retries = max_retries
        # Кэш: для каждого профиля запоминаем стабильную стратегию
        self._stable_strategy_cache: Dict[str, str] = {}
        # Модели с перманентным fallback (id(pipe) или cache_key)
        self._permanent_fallback: set = set()
        # История для отладки
        self._strategy_history: Dict[str, List[str]] = {}

    def _get_cache_key(self, profile: ModelProfile) -> str:
        """Уникальный ключ для конфигурации модели."""
        return (
            f"{profile.model_type}_"
            f"{profile.has_dual_encoder}_"
            f"{profile.is_offload}_"
            f"{profile.torch_dtype}"
        )

    def execute_with_fallback(
        self,
        profile: ModelProfile,
        prompt: str,
        negative_prompt: str,
        pipe: Any,
        dtype: torch.dtype,
        clip_skip: int,
        do_cfg: bool,
    ) -> Dict[str, Any]:
        """
        Выполняет выбранную стратегию с защитой.
        При ошибке или NaN/Inf — понижает до более простой стратегии.
        """
        cache_key = self._get_cache_key(profile)

        # Если для этой модели установлен перманентный fallback — сразу strings
        if cache_key in self._permanent_fallback:
            print(f"  [SAFETY_NET] Permanent fallback active for {profile.model_type}, using strings")
            return StringsStrategy().execute(prompt, negative_prompt, pipe, dtype, clip_skip, do_cfg)

        # Если есть кэшированная стабильная стратегия — пробуем её
        if cache_key in self._stable_strategy_cache:
            stable_name = self._stable_strategy_cache[cache_key]
            print(f"  [SAFETY_NET] Using cached stable strategy: {stable_name}")
            strategy = self._strategy_by_name(stable_name)
            try:
                result = strategy.execute(prompt, negative_prompt, pipe, dtype, clip_skip, do_cfg)
                if self._has_nan_or_inf(result):
                    raise ValueError("NaN/Inf detected in cached strategy result")
                return result
            except Exception as e:
                print(f"  [SAFETY_NET] Cached strategy failed: {e}, retrying fresh")
                del self._stable_strategy_cache[cache_key]

        # Определяем цепочку стратегий для попыток (от сложной к простой)
        strategies = self._build_fallback_chain(profile)
        self._log_strategy(cache_key, strategies[0].name)

        last_exception = None
        for i, strategy in enumerate(strategies[: self.max_retries + 1]):
            print(f"  [SAFETY_NET] Trying strategy [{i+1}/{len(strategies[:self.max_retries+1])}]: {strategy.name}")
            try:
                result = strategy.execute(prompt, negative_prompt, pipe, dtype, clip_skip, do_cfg)
            except Exception as e:
                last_exception = e
                print(f"  [SAFETY_NET] Strategy '{strategy.name}' failed: {e}")
                continue

            # Проверка NaN/Inf в тензорах результата
            if self._has_nan_or_inf(result):
                print(f"  [SAFETY_NET] Strategy '{strategy.name}' produced NaN/Inf")
                last_exception = ValueError(f"NaN/Inf in {strategy.name}")
                continue

            # Успех! Кэшируем стратегию
            self._stable_strategy_cache[cache_key] = strategy.name
            print(f"  [SAFETY_NET] Strategy '{strategy.name}' succeeded, caching for future")
            return result

        # Все стратегии провалились — устанавливаем перманентный fallback
        self._permanent_fallback.add(cache_key)
        print(f"  [SAFETY_NET] All strategies failed for {profile.model_type}. Permanent fallback to strings.")
        print(f"  [SAFETY_NET] Last error: {last_exception}")

        # Последняя попытка — strings (всегда должно работать)
        return StringsStrategy().execute(prompt, negative_prompt, pipe, dtype, clip_skip, do_cfg)

    def _build_fallback_chain(self, profile: ModelProfile) -> List[PromptStrategy]:
        """Строит цепочку стратегий от сложной к простой."""
        chain = []

        # Начальная стратегия от роутера
        initial = self.router.select(profile)
        chain.append(initial)

        # Добавляем понижающие стратегии
        if profile.model_type == "sd15":
            if not isinstance(initial, ChunkedStringsStrategy):
                chain.append(ChunkedStringsStrategy())
            if not isinstance(initial, StringsStrategy):
                chain.append(StringsStrategy())
        elif profile.model_type in ("sdxl", "pony"):
            if not isinstance(initial, StringsStrategy):
                chain.append(StringsStrategy())
        elif profile.model_type == "flux":
            if not isinstance(initial, FluxStringsStrategy):
                chain.append(FluxStringsStrategy())
            if not isinstance(initial, StringsStrategy):
                chain.append(StringsStrategy())
        elif profile.model_type == "sd3":
            if not isinstance(initial, StringsStrategy):
                chain.append(StringsStrategy())
        else:
            # Unknown — только strings
            if not isinstance(initial, StringsStrategy):
                chain.append(StringsStrategy())

        # Убираем дубликаты
        seen = set()
        unique_chain = []
        for s in chain:
            if s.name not in seen:
                seen.add(s.name)
                unique_chain.append(s)

        return unique_chain

    @staticmethod
    def _has_nan_or_inf(result: Dict[str, Any]) -> bool:
        """Проверяет все тензоры в результате на NaN и Inf."""
        for key, value in result.items():
            if isinstance(value, torch.Tensor):
                if torch.isnan(value).any():
                    print(f"    [SAFETY_NET] NaN detected in '{key}'")
                    return True
                if torch.isinf(value).any():
                    print(f"    [SAFETY_NET] Inf detected in '{key}'")
                    return True
        return False

    @staticmethod
    def _strategy_by_name(name: str) -> PromptStrategy:
        """Возвращает стратегию по имени."""
        mapping = {
            "strings": StringsStrategy(),
            "chunked_strings": ChunkedStringsStrategy(),
            "sd15_embeddings": SD15EmbeddingsStrategy(),
            "sdxl_dual_embeddings": SDXLEmbeddingsStrategy(),
            "flux_strings": FluxStringsStrategy(),
            "sd3_embeddings": SD3EmbeddingsStrategy(),
        }
        return mapping.get(name, StringsStrategy())

    def _log_strategy(self, cache_key: str, strategy_name: str):
        """Логирует историю стратегий для отладки."""
        if cache_key not in self._strategy_history:
            self._strategy_history[cache_key] = []
        self._strategy_history[cache_key].append(strategy_name)

    def get_history(self, profile: ModelProfile) -> List[str]:
        """Возвращает историю стратегий для данного профиля."""
        cache_key = self._get_cache_key(profile)
        return self._strategy_history.get(cache_key, [])

    def clear_cache(self, profile: Optional[ModelProfile] = None):
        """Очищает кэш для профиля или полностью."""
        if profile is None:
            self._stable_strategy_cache.clear()
            self._permanent_fallback.clear()
            self._strategy_history.clear()
            print("  [SAFETY_NET] All caches cleared")
        else:
            cache_key = self._get_cache_key(profile)
            self._stable_strategy_cache.pop(cache_key, None)
            self._permanent_fallback.discard(cache_key)
            self._strategy_history.pop(cache_key, None)
            print(f"  [SAFETY_NET] Cache cleared for {profile.model_type}")

    def get_cache_status(self) -> Dict[str, Any]:
        """Возвращает статус кэша для отладки."""
        return {
            "stable_strategies": dict(self._stable_strategy_cache),
            "permanent_fallbacks": list(self._permanent_fallback),
            "history": {k: list(v) for k, v in self._strategy_history.items()},
        }
