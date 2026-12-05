"""
Модуль управления Text Encoder: проверка и замена битых энкодеров.

Некоторые модели (например, illustriousNova) содержат NaN в весах text_encoder.
Этот модуль проверяет веса и заменяет битый энкодер на чистый из HuggingFace.

Кэширование:
- Проверка кэшируется по хешу весов text_encoder
- Кэш сохраняется на диск (models/vae/.te_cache.json)
- При повторном запуске проверка пропускается
"""

import torch
import hashlib
import json
from typing import Optional, Dict
from pathlib import Path


class TextEncoderManager:
    """Проверяет и фиксит битые text encoder'ы."""

    # Кэш чистых энкодеров в памяти (чтобы не грузить повторно)
    _clean_encoders_cache = {}
    
    # Файл кэша на диске
    CACHE_FILE = Path("models/vae/.te_cache.json")

    def __init__(self):
        # Загружаем кэш с диска
        self._disk_cache = self._load_disk_cache()

    def _load_disk_cache(self) -> Dict:
        """Загружает кэш проверок text encoder с диска."""
        if self.CACHE_FILE.exists():
            try:
                with open(self.CACHE_FILE, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save_disk_cache(self):
        """Сохраняет кэш проверок text encoder на диск."""
        try:
            self.CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(self.CACHE_FILE, 'w', encoding='utf-8') as f:
                json.dump(self._disk_cache, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[TE] Failed to save cache: {e}")

    def _get_model_hash(self, pipe) -> str:
        """Создаёт хеш модели по весам text_encoder."""
        if not hasattr(pipe, 'text_encoder') or pipe.text_encoder is None:
            return "no_te"
        try:
            p = next(pipe.text_encoder.parameters())
            key = f"{p.shape}_{p.dtype}_{p.flatten()[:10].tolist()}"
            return hashlib.md5(key.encode()).hexdigest()[:16]
        except:
            return "unknown"

    def _get_model_hash_for_te2(self, pipe) -> str:
        """Создаёт хеш для text_encoder_2."""
        if not hasattr(pipe, 'text_encoder_2') or pipe.text_encoder_2 is None:
            return "no_te2"
        try:
            p = next(pipe.text_encoder_2.parameters())
            key = f"te2_{p.shape}_{p.dtype}_{p.flatten()[:10].tolist()}"
            return hashlib.md5(key.encode()).hexdigest()[:16]
        except:
            return "unknown_te2"

    def validate_and_fix(self, pipe, model_type: str = "sdxl") -> bool:
        """
        Проверяет text_encoder на NaN в весах и заменяет при необходимости.
        Использует кэш на диске.
        """
        if not hasattr(pipe, 'text_encoder') or pipe.text_encoder is None:
            return True

        model_hash = self._get_model_hash(pipe)
        
        # Проверяем дисковый кэш
        if model_hash in self._disk_cache:
            entry = self._disk_cache[model_hash]
            status = entry.get("status", "unknown")
            
            if status == "clean":
                print(f"[TE Manager] [OK] Cached: text_encoder is clean")
                return True
            elif status == "replaced":
                print(f"[TE Manager] [OK] Cached: text_encoder was replaced")
                # Повторно применяем замену
                return self._apply_cached_replacement(pipe, model_type)
            elif status == "failed":
                print(f"[TE Manager] [WARN] Cached: replacement previously failed")
                return False

        print(f"[TE Manager] Checking text_encoder weights...")
        
        has_nan = self._check_weights_for_nan(pipe.text_encoder)
        
        if not has_nan:
            print(f"[TE Manager] [OK] text_encoder weights are clean")
            self._disk_cache[model_hash] = {"status": "clean"}
            self._save_disk_cache()
            return True
        
        print(f"[TE Manager] [FAIL] text_encoder has NaN in weights, replacing with clean CLIP...")
        
        result = self._replace_text_encoder(pipe, model_type)
        self._disk_cache[model_hash] = {
            "status": "replaced" if result else "failed"
        }
        self._save_disk_cache()
        return result

    def _check_weights_for_nan(self, encoder) -> bool:
        """Проверяет все параметры энкодера на NaN/Inf."""
        for name, param in encoder.named_parameters():
            if torch.isnan(param).any() or torch.isinf(param).any():
                nan_count = torch.isnan(param).sum().item()
                inf_count = torch.isinf(param).sum().item()
                print(f"  [TE Check] NaN/Inf in {name}: NaN={nan_count}, Inf={inf_count}")
                return True
        return False

    def _replace_text_encoder(self, pipe, model_type: str) -> bool:
        """Заменяет битый text_encoder на чистый из HuggingFace."""
        try:
            target_dtype = pipe.text_encoder.dtype if pipe.text_encoder is not None else torch.float16
            cache_key = f"clip-l-{target_dtype}"
            
            if cache_key in self._clean_encoders_cache:
                print(f"[TE Manager] Using cached clean CLIP-L")
                clean_encoder = self._clean_encoders_cache[cache_key]
                clean_tokenizer = self._clean_encoders_cache.get(f"{cache_key}-tokenizer")
            else:
                print(f"[TE Manager] Loading fresh CLIP-L from HuggingFace...")
                from transformers import CLIPTextModel, CLIPTokenizer
                
                clean_encoder = CLIPTextModel.from_pretrained(
                    "openai/clip-vit-large-patch14",
                    torch_dtype=target_dtype,
                )
                clean_tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
                
                self._clean_encoders_cache[cache_key] = clean_encoder
                self._clean_encoders_cache[f"{cache_key}-tokenizer"] = clean_tokenizer
            
            pipe.text_encoder = clean_encoder
            if clean_tokenizer is not None:
                pipe.tokenizer = clean_tokenizer
            
            print(f"[TE Manager] Testing replaced encoder...")
            test_tokens = pipe.tokenizer("test", return_tensors="pt")
            device = next(pipe.text_encoder.parameters()).device
            test_tokens = {k: v.to(device) for k, v in test_tokens.items()}
            
            with torch.no_grad():
                output = pipe.text_encoder(**test_tokens)
                if torch.isnan(output.last_hidden_state).any():
                    print(f"[TE Manager] [FAIL] Replaced encoder still has NaN!")
                    return False
            
            print(f"[TE Manager] [OK] text_encoder replaced successfully")
            return True
            
        except Exception as e:
            print(f"[TE Manager] [FAIL] Failed to replace text_encoder: {e}")
            return False

    def _apply_cached_replacement(self, pipe, model_type: str) -> bool:
        """Применяет кэшированную замену text_encoder."""
        try:
            target_dtype = pipe.text_encoder.dtype if pipe.text_encoder is not None else torch.float16
            cache_key = f"clip-l-{target_dtype}"
            
            if cache_key in self._clean_encoders_cache:
                clean_encoder = self._clean_encoders_cache[cache_key]
                clean_tokenizer = self._clean_encoders_cache.get(f"{cache_key}-tokenizer")
                
                pipe.text_encoder = clean_encoder
                if clean_tokenizer is not None:
                    pipe.tokenizer = clean_tokenizer
                return True
            else:
                # Кэш чистого энкодера потерян — загружаем заново
                return self._replace_text_encoder(pipe, model_type)
        except Exception as e:
            print(f"[TE Manager] [FAIL] Failed to apply cached replacement: {e}")
            return False

    def validate_text_encoder_2(self, pipe) -> bool:
        """Проверяет text_encoder_2 (CLIP-G для SDXL)."""
        if not hasattr(pipe, 'text_encoder_2') or pipe.text_encoder_2 is None:
            return True
        
        model_hash = self._get_model_hash_for_te2(pipe)
        
        # Проверяем дисковый кэш
        if model_hash in self._disk_cache:
            entry = self._disk_cache[model_hash]
            status = entry.get("status", "unknown")
            
            if status == "clean":
                print(f"[TE Manager] [OK] Cached: text_encoder_2 is clean")
                return True
            elif status == "checked":
                print(f"[TE Manager] [OK] Cached: text_encoder_2 was checked")
                return True
            elif status == "failed":
                print(f"[TE Manager] [WARN] Cached: text_encoder_2 previously had issues")
                return False
        
        print(f"[TE Manager] Checking text_encoder_2 weights...")
        has_nan = self._check_weights_for_nan(pipe.text_encoder_2)
        
        if not has_nan:
            print(f"[TE Manager] [OK] text_encoder_2 weights are clean")
            self._disk_cache[model_hash] = {"status": "clean"}
            self._save_disk_cache()
            return True
        
        print(f"[TE Manager] [FAIL] text_encoder_2 has NaN! No replacement available for CLIP-G")
        self._disk_cache[model_hash] = {"status": "failed"}
        self._save_disk_cache()
        return False
