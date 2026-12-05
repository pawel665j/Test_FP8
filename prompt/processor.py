import torch
from pathlib import Path
from typing import Dict, Optional, Union

from .tokenizer import get_tokenizer_info
from .truncate import truncate_prompt_smart
from .safety import SafetyFilter
from .presets import PresetManager
from .inspector import ModelInspector
from .router import StrategyRouter
from .safety_net import SafetyNet
from .utils import log_embeddings_info


class PromptProcessor:
    def __init__(self, pipe=None, presets_path: Optional[str] = None,
                 safety_config_path: Optional[str] = None,
                 is_pony: bool = False, clip_skip: int = 1,
                 dtype: torch.dtype = torch.float16,
                 device: str = "cuda:0"):
        self.pipe = pipe
        self.is_pony = is_pony
        self.clip_skip = clip_skip
        self.dtype = dtype
        self.device = device
        self.preset_manager = PresetManager(presets_path)
        self.safety_filter = None
        if safety_config_path and Path(safety_config_path).exists():
            try:
                self.safety_filter = SafetyFilter(safety_config_path)
            except Exception as e:
                print(f"[PromptProcessor] Safety filter error: {e}")

        # Анализ модели через inspector
        self.profile = ModelInspector.analyze(self.pipe) if self.pipe else None

        # Router и safety net
        self.router = StrategyRouter()
        self.safety_net = SafetyNet(self.router)

        # Логирование профиля
        if self.profile:
            print(f"[PromptProcessor] Init | Profile: {self.profile}")
        else:
            print(f"[PromptProcessor] Init | No pipe provided | Dtype: {dtype} | Device: {device}")

    def process_prompts(self, prompt: str, negative_prompt: str = "",
                        do_cfg: bool = True) -> Dict[str, Union[str, torch.Tensor]]:
        model_label = self.profile.model_type.upper() if self.profile else "NO MODEL"
        print(f"\n{'='*60}\nPROCESSING PROMPT ({model_label})\n{'='*60}")

        # Safety check
        if self.safety_filter:
            safe, prompt, violations = self.safety_filter.check_prompt(prompt, negative_prompt)
            if not safe:
                raise ValueError("Prompt blocked")

        # Pony tag injection
        if self.is_pony:
            prompt = self._add_pony_score_tags(prompt)
            negative_prompt = self._add_pony_negative_tags(negative_prompt)

        # Если нет pipe — fallback на строки
        if self.pipe is None or self.profile is None:
            print("  [FALLBACK] No pipe available, returning raw strings")
            return {"prompt": prompt, "negative_prompt": negative_prompt if do_cfg else ""}

        # Основной путь: safety_net выбирает стратегию и выполняет с защитой
        result = self.safety_net.execute_with_fallback(
            self.profile,
            prompt,
            negative_prompt,
            self.pipe,
            self.dtype,
            self.clip_skip,
            do_cfg,
        )

        # Логирование если результат содержит эмбеддинги
        if any(isinstance(v, torch.Tensor) for v in result.values()):
            print(f"\n{log_embeddings_info(result)}")

        return result

    def _add_pony_score_tags(self, prompt: str) -> str:
        if "score_9" in prompt.lower():
            return prompt
        score_tags = "score_9, score_8_up, score_7_up"
        cleaned = prompt.strip()
        if cleaned.startswith("BREAK, "):
            return f"{score_tags}, {cleaned}"
        return f"{score_tags}, BREAK, {cleaned}"

    def _add_pony_negative_tags(self, negative: str) -> str:
        if "score_4" in negative.lower() or "score_5" in negative.lower():
            return negative
        neg_tags = "score_4, score_5, score_6"
        if negative.strip():
            return f"{neg_tags}, {negative}"
        return neg_tags

    def list_presets(self):
        return self.preset_manager.list_presets()

    def get_preset_info(self, name):
        return self.preset_manager.presets.get(name)
