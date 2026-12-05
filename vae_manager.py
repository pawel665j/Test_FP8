"""
Модуль управления VAE: проверка встроенного VAE и подмена на внешний при необходимости.

Логика:
1. После загрузки модели проверяем встроенный VAE (только если не проверяли раньше)
2. Если VAE даёт NaN/артефакты или отсутствует — ищем подходящий внешний VAE
3. VAE должен соответствовать типу модели (SD1.5/SDXL/FLUX)

Кэширование:
- Проверка VAE кэшируется по хешу весов VAE
- Кэш сохраняется на диск (models/vae/.vae_cache.json)
- При повторном запуске проверка пропускается
"""

import torch
import hashlib
import json
from pathlib import Path
from typing import Optional, Dict, List
from diffusers import AutoencoderKL


class VAEManager:
    """Управляет VAE для моделей Stable Diffusion."""

    # Директории для поиска VAE (в порядке приоритета)
    VAE_DIRS = [
        Path("models/vae"),
        Path("S:/test/models/vae"),
    ]

    # Файл кэша на диске
    CACHE_FILE = Path("models/vae/.vae_cache.json")

    # Соответствие типов моделей и ключевых слов в именах файлов
    VAE_PATTERNS = {
        "flux": ["flux", "ae.safetensors", "FLUX.VAE", "autoencoder"],
        "sdxl": ["sdxl", "xl_vae", "xl-vae", "fixfp16", "fix_fp16", "fixfp16error"],
        "sd15": ["sd15", "sd-1.5", "840000", "560000", "mse", "ema", "vae-ft"],
    }
    
    VAE_IGNORE = [
        "vaeapprox", "approx", "taesd", "taef1", "taesdxl",
        "config.json", "model.pt", "put vae here", "vae_here",
        "README", ".txt", "diffusion_pytorch_model"
    ]

    def __init__(self, vae_dir: Optional[str] = None):
        self.vae_files: Dict[str, List[Path]] = {"sd15": [], "sdxl": [], "flux": []}
        
        # Загружаем кэш с диска
        self._disk_cache = self._load_disk_cache()
        
        # Сканируем директории с VAE
        dirs = [Path(vae_dir)] if vae_dir else self.VAE_DIRS
        for vae_path in dirs:
            if vae_path.exists():
                self._scan_vae_directory(vae_path)
        
        # Убираем дубликаты
        for key in self.vae_files:
            seen = set()
            unique = []
            for p in self.vae_files[key]:
                if p.name not in seen:
                    seen.add(p.name)
                    unique.append(p)
            self.vae_files[key] = unique

    def _load_disk_cache(self) -> Dict:
        """Загружает кэш проверок VAE с диска."""
        if self.CACHE_FILE.exists():
            try:
                with open(self.CACHE_FILE, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save_disk_cache(self):
        """Сохраняет кэш проверок VAE на диск."""
        try:
            self.CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(self.CACHE_FILE, 'w', encoding='utf-8') as f:
                json.dump(self._disk_cache, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[VAE] Failed to save cache: {e}")

    def _scan_vae_directory(self, path: Path):
        """Сканирует директорию и классифицирует VAE файлы."""
        for file in path.iterdir():
            if not file.is_file():
                continue
            if file.suffix.lower() not in ('.safetensors', '.ckpt', '.pt'):
                continue
                
            name_lower = file.name.lower()
            
            if any(ign in name_lower for ign in self.VAE_IGNORE):
                continue
            
            size_mb = file.stat().st_size / (1024*1024)
            if size_mb < 50:
                continue
            
            if file.name == "ae.safetensors" or file.name == "FLUX.VAE.safetensors" or \
               any(p in name_lower for p in ["flux", "autoencoder"]):
                self.vae_files["flux"].append(file)
            elif any(p in name_lower for p in self.VAE_PATTERNS["sdxl"]):
                self.vae_files["sdxl"].append(file)
            elif any(p in name_lower for p in self.VAE_PATTERNS["sd15"]):
                self.vae_files["sd15"].append(file)
            else:
                if "xl" in name_lower:
                    self.vae_files["sdxl"].append(file)
                elif "flux" in name_lower:
                    self.vae_files["flux"].append(file)
                else:
                    self.vae_files["sd15"].append(file)

    def _get_model_hash(self, pipe) -> str:
        """Создаёт хеш модели по весам VAE."""
        if not hasattr(pipe, 'vae') or pipe.vae is None:
            return "no_vae"
        try:
            p = next(pipe.vae.parameters())
            key = f"{p.shape}_{p.dtype}_{p.flatten()[:10].tolist()}"
            return hashlib.md5(key.encode()).hexdigest()[:16]
        except:
            return "unknown"

    def validate_and_fix_vae(self, pipe, model_type: str = "unknown", device: str = "cpu", fast_test: bool = True) -> bool:
        """
        Проверяет VAE модели и подменяет при необходимости.
        Использует кэш на диске — если модель уже проверена, пропускает тест.
        """
        vae_type = self._detect_model_type(model_type, pipe)
        model_hash = self._get_model_hash(pipe)
        cache_key = f"{model_hash}_{vae_type}"
        
        # Проверяем дисковый кэш
        if cache_key in self._disk_cache:
            entry = self._disk_cache[cache_key]
            status = entry.get("status", "unknown")
            replacement = entry.get("replacement")
            
            if status == "ok":
                print(f"[VAE] [OK] Cached: built-in VAE is valid")
                return True
            elif status == "replaced" and replacement:
                print(f"[VAE] [OK] Cached: using external VAE ({replacement})")
                return self._apply_cached_replacement(pipe, vae_type, replacement, device)
            elif status == "failed":
                print(f"[VAE] [WARN] Cached: VAE validation previously failed")
                return False
        
        if not hasattr(pipe, 'vae') or pipe.vae is None:
            print(f"[VAE] No VAE in pipe, attempting to load external {vae_type.upper()} VAE")
            result = self._load_external_vae(pipe, vae_type, device, fast_test)
            self._disk_cache[cache_key] = {
                "status": "replaced" if result else "failed",
                "replacement": getattr(pipe.vae, '_vae_source', None) if result else None,
                "model_type": vae_type
            }
            self._save_disk_cache()
            return result
        
        # Проверяем встроенный VAE
        print(f"[VAE] Testing built-in VAE (type: {vae_type}, fast={fast_test})...")
        if self._test_vae(pipe.vae, device, fast=fast_test):
            print("[VAE] [OK] Built-in VAE is OK")
            self._disk_cache[cache_key] = {"status": "ok", "model_type": vae_type}
            self._save_disk_cache()
            return True
        
        print("[VAE] [FAIL] Built-in VAE has issues, trying external...")
        result = self._load_external_vae(pipe, vae_type, device, fast_test)
        replacement_name = getattr(pipe.vae, '_vae_source', None) if result else None
        self._disk_cache[cache_key] = {
            "status": "replaced" if result else "failed",
            "replacement": replacement_name,
            "model_type": vae_type
        }
        self._save_disk_cache()
        return result

    def _apply_cached_replacement(self, pipe, vae_type: str, replacement: str, device: str) -> bool:
        """Применяет кэшированную замену VAE."""
        candidates = self.vae_files.get(vae_type, [])
        for vae_path in candidates:
            if replacement in vae_path.name or vae_path.name in replacement:
                try:
                    target_dtype = torch.float32
                    if hasattr(pipe, 'unet') and pipe.unet is not None:
                        target_dtype = pipe.unet.dtype
                    elif hasattr(pipe, 'transformer') and pipe.transformer is not None:
                        target_dtype = pipe.transformer.dtype
                    
                    vae = AutoencoderKL.from_single_file(str(vae_path), torch_dtype=target_dtype)
                    vae = vae.to(device)
                    pipe.vae = vae
                    return True
                except:
                    continue
        return self._load_external_vae(pipe, vae_type, device, fast_test=True)

    def _detect_model_type(self, model_type: str, pipe) -> str:
        """Определяет тип модели."""
        mt = model_type.lower()
        if "flux" in mt:
            return "flux"
        if "xl" in mt or "sdxl" in mt or "pony" in mt:
            return "sdxl"
        if "sd15" in mt or "sd-1.5" in mt or "sd_1_5" in mt:
            return "sd15"
        if hasattr(pipe, 'transformer') and pipe.transformer is not None:
            return "flux"
        if hasattr(pipe, 'text_encoder_2') and pipe.text_encoder_2 is not None:
            if not hasattr(pipe, 'text_encoder_3') or pipe.text_encoder_3 is None:
                return "sdxl"
        return "sd15"

    def _test_vae(self, vae, device: str = "cpu", fast: bool = True) -> bool:
        """Тестирует VAE на корректность."""
        try:
            vae_device = next(vae.parameters()).device
            vae_dtype = vae.dtype
            test_dtype = torch.float16 if vae_dtype == torch.float16 else torch.float32
            test_latent = torch.randn(1, 4, 4, 4, dtype=test_dtype, device=vae_device)
            
            with torch.no_grad():
                decoded = vae.decode(test_latent).sample
                if torch.isnan(decoded).any():
                    return False
                if fast:
                    if decoded.min() < -10 or decoded.max() > 10:
                        return False
                    return True
                encoded = vae.encode(decoded).latent_dist.sample()
                if torch.isnan(encoded).any():
                    return False
            return True
        except Exception:
            return False

    def _load_external_vae(self, pipe, vae_type: str, device: str = "cpu", fast_test: bool = True) -> bool:
        """Загружает внешний VAE."""
        candidates = self.vae_files.get(vae_type, [])
        if not candidates:
            print(f"[VAE] No external {vae_type.upper()} VAE found")
            return False
        
        target_dtype = torch.float32
        if hasattr(pipe, 'unet') and pipe.unet is not None:
            target_dtype = pipe.unet.dtype
        elif hasattr(pipe, 'transformer') and pipe.transformer is not None:
            target_dtype = pipe.transformer.dtype
        
        for vae_path in candidates:
            print(f"[VAE] Trying external VAE: {vae_path.name}")
            try:
                vae = AutoencoderKL.from_single_file(str(vae_path), torch_dtype=target_dtype)
                vae = vae.to(device)
                
                if self._test_vae(vae, device, fast=fast_test):
                    pipe.vae = vae
                    pipe.vae._vae_source = vae_path.name
                    print(f"[VAE] [OK] Successfully loaded external VAE: {vae_path.name}")
                    return True
                else:
                    print(f"  [VAE] External VAE also has issues, trying next...")
            except Exception as e:
                print(f"  [VAE] Failed to load {vae_path.name}: {e}")
                continue
        
        print("[VAE] [FAIL] All external VAE failed, keeping built-in")
        return False

    def force_replace_vae(self, pipe, vae_type: str, device: str = "cpu", preferred: str = None) -> bool:
        """Принудительно заменяет VAE."""
        candidates = self.vae_files.get(vae_type, [])
        if not candidates:
            return False
        
        if preferred:
            preferred_lower = preferred.lower()
            candidates = sorted(candidates, key=lambda p: 0 if preferred_lower in p.name.lower() else 1)
        
        target_dtype = torch.float32
        if hasattr(pipe, 'unet') and pipe.unet is not None:
            target_dtype = pipe.unet.dtype
        elif hasattr(pipe, 'transformer') and pipe.transformer is not None:
            target_dtype = pipe.transformer.dtype
        
        for vae_path in candidates:
            try:
                vae = AutoencoderKL.from_single_file(str(vae_path), torch_dtype=target_dtype)
                vae = vae.to(device)
                pipe.vae = vae
                pipe.vae._vae_source = vae_path.name
                print(f"[VAE] Force-replaced with: {vae_path.name}")
                return True
            except Exception:
                continue
        return False

    def get_vae_info(self) -> Dict:
        """Возвращает информацию о доступных VAE."""
        return {
            "sd15": [str(p) for p in self.vae_files["sd15"]],
            "sdxl": [str(p) for p in self.vae_files["sdxl"]],
            "flux": [str(p) for p in self.vae_files["flux"]],
        }
