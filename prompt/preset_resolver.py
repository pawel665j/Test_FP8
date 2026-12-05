"""
Модуль разрешения пресетов: определяет подходящий пресет на основе промпта
и применяет шаблоны. НЕ занимается параметрами генерации (width, height, steps, cfg).

Принцип: пользовательский промпт — главный. Пресет только ДОБАВЛЯЕТ
к нему стилистику, не заменяет и не усредняет.
"""

import json
import re
from pathlib import Path
from typing import Dict, Optional, List, Tuple


class PresetResolver:
    """
    Разрешает пресеты с защитой пользовательского промпта.
    
    Правила:
    1. Пользовательский промпт никогда не заменяется полностью
    2. Пресет только дополняет (стиль, качество, framing)
    3. При конфликте — приоритет у пользовательского текста
    4. Автоопределение пресета по ключевым словам (опционально)
    """

    # Ключевые слова для автоопределения пресета
    # Порядок важен: более специфичные сначала
    PRESET_KEYWORDS = {
        "anime": ["anime", "manga", "chibi", "kawaii"],
        "photorealistic": ["photorealistic", "8k uhd", "dslr", "cinematic photo"],
        "creature": ["creature", "animal", "dragon", "wolf", "cat", "dog", "bird", "monster", "beast"],
        "landscape": ["landscape", "mountain", "forest", "city", "building", "ocean", "river", "scenery", "nature"],
        "full_body": ["full body", "standing", "walking", "running", "full-length", "whole body"],
        "character": ["game character", "concept art", "conceptart", "hero", "npc"],
        "portrait": ["portrait", "face", "close-up", "closeup", "headshot", "bust"],
    }

    def __init__(self, presets_path: Optional[str] = None):
        self.presets: Dict[str, Dict] = {}
        if presets_path and Path(presets_path).exists():
            self._load_presets(presets_path)

    def _load_presets(self, path: str):
        """Загружает пресеты из JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.presets = data.get("presets", {})
        print(f"[PresetResolver] Loaded {len(self.presets)} presets")

    # ------------------------------------------------------------------
    # Автоопределение пресета
    # ------------------------------------------------------------------

    def suggest_preset(self, prompt: str) -> Optional[str]:
        """Определяет наиболее подходящий пресет по ключевым словам промпта."""
        if not prompt:
            return None
        prompt_lower = prompt.lower()
        scores = {}
        for preset_name, keywords in self.PRESET_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in prompt_lower)
            if score > 0:
                scores[preset_name] = score
        if not scores:
            return None
        # Выбираем пресет с максимальным score
        return max(scores.items(), key=lambda item: item[1])[0]

    def list_available_presets(self) -> List[str]:
        """Возвращает список доступных пресетов."""
        return list(self.presets.keys())

    def get_preset_info(self, preset_name: str) -> Optional[Dict]:
        """Возвращает сырые данные пресета."""
        return self.presets.get(preset_name)

    # ------------------------------------------------------------------
    # Применение шаблона пресета (с защитой пользовательского промпта)
    # ------------------------------------------------------------------

    def apply_preset_template(
        self,
        user_prompt: str,
        preset_name: str,
        subject: Optional[str] = None,
        clothing: Optional[str] = None,
        style: Optional[str] = None,
    ) -> Tuple[str, str]:
        """
        Применяет шаблон пресета к пользовательскому промпту.
        
        Защита:
        - Пользовательский промпт всегда сохраняется
        - Шаблон только ДОПОЛНЯЕТ (стиль, качество, framing)
        - При дублировании — пользовательский текст имеет приоритет
        
        Returns:
            (final_prompt, negative_prompt)
        """
        preset = self.presets.get(preset_name)
        if not preset:
            print(f"  [PRESET] Warning: preset '{preset_name}' not found, using raw prompt")
            return user_prompt, ""

        template = preset.get("prompt_template", "")
        
        # Если шаблон пустой или просто {subject} — не трогаем промпт
        if not template or template.strip() == "{subject}":
            final_prompt = user_prompt
        else:
            final_prompt = self._merge_prompt_with_template(
                user_prompt, template, subject, clothing, style
            )

        negative = preset.get("negative_prompt", "")
        return final_prompt, negative

    def _merge_prompt_with_template(
        self,
        user_prompt: str,
        template: str,
        subject: Optional[str],
        clothing: Optional[str],
        style: Optional[str],
    ) -> str:
        """
        Безопасное слияние пользовательского промпта с шаблоном.
        
        Правила:
        1. {subject} заменяется на user_prompt (не наоборот!)
        2. Пользовательский текст всегда в начале
        3. Дублирующиеся фразы удаляются
        4. Пустые placeholder'ы вычищаются
        """
        # Заменяем placeholder'ы
        result = template
        result = result.replace("{subject}", user_prompt)
        result = result.replace("{clothing}", clothing or "")
        result = result.replace("{style}", style or "")
        
        # Удаляем оставшиеся пустые placeholder'ы
        result = re.sub(r'\{[^}]+\}', '', result)
        
        # Убираем дублирующиеся фразы (которые есть и в user_prompt, и в шаблоне)
        user_words = set(user_prompt.lower().split())
        template_parts = [p.strip() for p in result.split(",") if p.strip()]
        
        # Фильтруем части шаблона, которые полностью содержится в user_prompt
        unique_parts = []
        for part in template_parts:
            part_words = set(part.lower().split())
            if not part_words or part_words.issubset(user_words):
                continue
            unique_parts.append(part)
        
        # Собираем: пользовательский промпт + уникальные части шаблона
        if unique_parts:
            final = user_prompt
            for part in unique_parts:
                if part.lower() not in user_prompt.lower():
                    final += ", " + part
            return final
        
        return user_prompt

    # ------------------------------------------------------------------
    # Полное разрешение
    # ------------------------------------------------------------------

    def resolve(
        self,
        user_prompt: str,
        preset_name: Optional[str] = None,
        auto_detect: bool = True,
    ) -> Dict[str, str]:
        """
        Полное разрешение: определяет пресет и применяет шаблон.
        
        Returns:
            {
                "prompt": str,           # итоговый промпт
                "negative_prompt": str,  # негативный промпт
                "preset_used": str,      # имя использованного пресета (или None)
            }
        """
        # Определяем пресет
        active_preset_name = preset_name
        if not active_preset_name and auto_detect:
            active_preset_name = self.suggest_preset(user_prompt)

        # Применяем шаблон только если пресет существует
        if active_preset_name and active_preset_name in self.presets:
            final_prompt, negative = self.apply_preset_template(
                user_prompt, active_preset_name
            )
        else:
            final_prompt = user_prompt
            negative = ""
            active_preset_name = None

        return {
            "prompt": final_prompt,
            "negative_prompt": negative,
            "preset_used": active_preset_name,
        }
