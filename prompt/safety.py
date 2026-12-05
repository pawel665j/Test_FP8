"""
Safety filter с поддержкой уровней light/hard и картой моделей.
Интегрируется с configs/Запрет/ фильтрами.
"""
import json
import re
from pathlib import Path
from typing import Tuple, List, Dict, Optional


class SafetyFilter:
    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self.level = "light"
        self.enabled = True
        self.blocked_tags = []
        self.blocked_patterns = []
        self.model_map = {}
        self.action = "block"
        self.log_violations = True
        self._load_config()
    
    def _load_config(self):
        if not self.config_path.exists():
            return
        with open(self.config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        self.enabled = data.get("enabled", True)
        self.level = data.get("level", "light")
        self.blocked_tags = [t.lower() for t in data.get("blocked_tags", [])]
        self.blocked_patterns = [re.compile(p, re.IGNORECASE) for p in data.get("blocked_patterns", [])]
        self.action = data.get("action", "block")
        self.log_violations = data.get("log_violations", True)
        
        # Загрузка карты моделей если есть
        model_map_path = Path("configs/Запрет/model_nsfw_map.json")
        if model_map_path.exists():
            with open(model_map_path, "r", encoding="utf-8") as f:
                map_data = json.load(f)
            self.model_map = map_data.get("models", {})
    
    def get_filter_for_model(self, model_filename: str) -> str:
        """Возвращает рекомендуемый фильтр для модели."""
        model_info = self.model_map.get(model_filename)
        if model_info:
            return model_info.get("recommended_filter", "light")
        # Автоопределение по имени
        name_lower = model_filename.lower()
        if any(x in name_lower for x in ["pony", "lustify", "nsfw", "porn", "hentai"]):
            return "hard"
        return "light"
    
    def check_prompt(self, prompt: str, negative_prompt: str = "",
                     model_filename: str = "") -> Tuple[bool, str, List[Dict]]:
        """
        Проверяет промпт на нарушения.
        
        Returns:
            (is_safe, modified_prompt, violations)
        """
        if not self.enabled:
            return True, prompt, []
        
        # Автовыбор фильтра по модели
        if model_filename:
            recommended = self.get_filter_for_model(model_filename)
            if recommended == "hard" and self.level == "light":
                print(f"  [SAFETY] Model '{model_filename}' requires hard filter, upgrading...")
                self.level = "hard"
                # Перезагрузим с hard конфигом
                hard_path = Path("configs/Запрет/nsfw_filter_hard.json")
                if hard_path.exists():
                    self.config_path = hard_path
                    self._load_config()
        
        violations = []
        text = f"{prompt} {negative_prompt}".lower()
        
        # Проверка по тегам
        for tag in self.blocked_tags:
            if tag in text:
                violations.append({
                    "severity": "error",
                    "type": "blocked_tag",
                    "message": f"Blocked tag: '{tag}'"
                })
        
        # Проверка по паттернам
        for pattern in self.blocked_patterns:
            matches = pattern.findall(text)
            if matches:
                violations.append({
                    "severity": "error",
                    "type": "blocked_pattern",
                    "message": f"Blocked pattern match: {matches[:3]}"
                })
        
        # Проверка Pony score тегов (для hard уровня)
        if self.level == "hard":
            pony_low_scores = ["score_1", "score_2", "score_3", "score_4", "score_5", "score_6"]
            for score in pony_low_scores:
                if score in text:
                    violations.append({
                        "severity": "error",
                        "type": "pony_score",
                        "message": f"Low Pony score blocked: {score}"
                    })
        
        is_safe = len([v for v in violations if v["severity"] == "error"]) == 0
        
        if violations and self.log_violations:
            print(f"  [SAFETY] {len(violations)} violation(s) found:")
            for v in violations:
                print(f"    - {v['message']}")
        
        return is_safe, prompt, violations
    
    def check_model_always_block(self, model_filename: str) -> bool:
        """Проверяет, нужно ли всегда блокировать модель."""
        model_info = self.model_map.get(model_filename)
        if model_info:
            return model_info.get("always_block", False)
        return False
    
    def get_violations_summary(self) -> str:
        return f"Safety filter [{self.level}] active, {len(self.blocked_tags)} tags, {len(self.blocked_patterns)} patterns"
