import json
import re
from pathlib import Path
from typing import Dict, Optional, List


class PresetManager:
    def __init__(self, presets_path: Optional[str]):
        self.presets = {}
        if presets_path and Path(presets_path).exists():
            self._load(presets_path)
    
    def _load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.presets = data.get("presets", {})
        self.recommended = data.get("recommended_settings", {})
        print(f"[Presets] Loaded {len(self.presets)} presets")
    
    def apply_preset(self, user_prompt: str, preset_name: str, subject: str = None, clothing: str = None, style: str = None) -> tuple[str, str, Dict]:
        preset = self.presets.get(preset_name)
        if not preset:
            return user_prompt, "", {}
        template = preset.get("prompt_template", "{subject}")
        if "{" in template:
            result = template.replace("{subject}", user_prompt)
            result = result.replace("{clothing}", clothing or "")
            result = result.replace("{style}", style or "")
            result = re.sub(r'\{[^}]+\}', '', result)
        else:
            result = f"{user_prompt}, {template}"
        negative = preset.get("negative_prompt", "")
        recommended = {
            "width": preset.get("width", 1024),
            "height": preset.get("height", 1344),
            "guidance_scale": preset.get("guidance_scale", 5.5),
            "num_steps": preset.get("num_steps", 40)
        }
        return result, negative, recommended
    
    def list_presets(self) -> List[str]:
        return list(self.presets.keys())
