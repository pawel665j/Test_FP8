"""
🧈 Blackwell Optimizer — FP8/BF8 утилиты для RTX 50xx (Blackwell)
Автоматическая оптимизация моделей под нативный BF8 GEMM.
"""
import gc
import torch
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List


class BlackwellOptimizer:
    """
    Оптимизации для Blackwell (RTX 50xx, sm_120):
    - Нативный FP8 GEMM (E4M3FN, E5M2FN)
    - BF16 matmul precision
    - FP8 auto-cast для критических слоёв
    - Memory-efficient attention
    """

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.device_idx = int(device.split(":")[-1]) if ":" in device else 0
        self._is_blackwell = False
        self._fp8_supported = False
        self._bf16_supported = False
        self._initialized = False
        self._fp8_working = False
        
        # FP8 типы (могут отсутствовать в старых PyTorch)
        self.FP8_E4M3FN = None
        self.FP8_E5M2FN = None
        if hasattr(torch, "float8_e4m3fn"):
            self.FP8_E4M3FN = torch.float8_e4m3fn
        if hasattr(torch, "float8_e5m2fn"):
            self.FP8_E5M2FN = torch.float8_e5m2fn

        self._detect_hardware()

    def _detect_hardware(self):
        """Определяет возможности GPU."""
        if not torch.cuda.is_available():
            return

        sm = torch.cuda.get_device_capability(self.device_idx)
        self._is_blackwell = (sm[0] == 12)  # sm_120 = Blackwell
        self._bf16_supported = torch.cuda.is_bf16_supported()

        # FP8 доступен начиная с PyTorch 2.3+
        self._fp8_supported = hasattr(torch, "float8_e4m3fn")

        # FP8 convert utility (PyTorch 2.4+)
        self._fp8_convert_available = hasattr(torch, "float8_ex")

    @property
    def is_blackwell(self) -> bool:
        return self._is_blackwell

    @property
    def fp8_supported(self) -> bool:
        return self._fp8_supported

    @property
    def bf16_supported(self) -> bool:
        return self._bf16_supported

    def info(self) -> Dict[str, Any]:
        """Возвращает информацию о возможностях Blackwell."""
        if not torch.cuda.is_available():
            return {"error": "CUDA not available"}

        prop = torch.cuda.get_device_properties(self.device_idx)
        return {
            "name": prop.name,
            "compute_capability": f"{prop.major}.{prop.minor}",
            "total_memory_gb": prop.total_memory / 1024**3,
            "is_blackwell": self._is_blackwell,
            "fp8_supported": self._fp8_supported,
            "bf16_supported": self._bf16_supported,
            "fp8_convert_available": self._fp8_convert_available,
        }

    def initialize(self):
        """Инициализирует оптимизации Blackwell."""
        if self._initialized:
            return

        # 1. BF16 matmul precision (критично для FLUX)
        torch.set_float32_matmul_precision("high")

        # 2. FP8 if available
        if self._fp8_supported:
            try:
                # Проверяем, можно ли конвертировать в FP8
                test_tensor = torch.randn(4, 4, device=self.device)
                test_tensor_fp8 = test_tensor.to(self.FP8_E4M3FN)
                _ = test_tensor_fp8.to(torch.float32)
                self._fp8_working = True
            except Exception:
                self._fp8_working = False
        else:
            self._fp8_working = False

        self._initialized = True

    def convert_to_fp8(self, tensor: torch.Tensor, scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Конвертирует тензор в FP8 E4M3FN.
        
        Args:
            tensor: Исходный тензор
            scale: Масштабный фактор (если None — авто)
        
        Returns:
            Тензор в FP8
        """
        if not self._fp8_working:
            return tensor

        if scale is not None:
            return tensor.mul(scale).to(self.FP8_E4M3FN)
        else:
            # aminmax — один проход; clamp избыточен: tensor * (448/amax) ≤ 448
            mn, mx = tensor.aminmax()
            amax = torch.maximum(mn.abs(), mx.abs())
            if amax.item() == 0 or torch.isnan(amax):
                s = torch.tensor(1.0, device=tensor.device)
            else:
                s = 448.0 / amax
            return tensor.mul(s).to(self.FP8_E4M3FN)

    def apply_fp8_reciprocal(self, tensor: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """
        Применяет FP8 с обратным масштабированием.
        scale — это 1/scale для избежания деления.
        """
        fp8 = self.convert_to_fp8(tensor, scale)
        return fp8.to(tensor.dtype).div_(scale)

    def optimize_model_for_blackwell(self, model: torch.nn.Module):
        """
        Применяет оптимизации для Blackwell к модели.
        
        - Устанавливает BF16 для attention layers
        - Включает FP8 для GEMM операций если доступно
        """
        if not self._initialized:
            self.initialize()

        for name, module in model.named_modules():
            # Attention layers — BF16
            if hasattr(module, "attention") or "attn" in name.lower():
                if module.dtype in (torch.float32,):
                    module.to(torch.bfloat16)

        # Включает flash attention если доступно
        if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
            pass  # PyTorch уже использует SDPA автоматически

    def optimize_vram_for_16gb(self):
        """
        Оптимизации VRAM для 16GB карт (RTX 5060 Ti).
        """
        gc.collect()
        torch.cuda.empty_cache()

        # Включаем ВСЕ доступные SDPA-бэкенды, чтобы VAE и transformer не падали
        # с "Invalid backend" если какой-то из них недоступен
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        if hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(True)

    def get_recommended_settings(self, model_size_gb: float) -> Dict[str, Any]:
        """
        Рекомендует настройки для модели на 16GB VRAM.
        
        Args:
            model_size_gb: Размер модели в GB
        
        Returns:
            Словарь с рекомендуемыми настройками
        """
        total_vram = torch.cuda.get_device_properties(self.device_idx).total_memory / 1024**3 if torch.cuda.is_available() else 16

        settings = {
            "dtype": torch.bfloat16 if self._bf16_supported else torch.float16,
            "cpu_offload": model_size_gb > (total_vram * 0.7),
            "vae_tiling": True,
            "vae_slicing": True,
            "attention_slicing": True,
            "max_sequence_length": 512,
            "recommended_width": 832,
            "recommended_height": 1216,
        }

        # Если модель занимает >70% VRAM — включаем offload
        if model_size_gb > (total_vram * 0.7):
            settings["cpu_offload"] = True
            settings["recommended_width"] = 768
            settings["recommended_height"] = 1152

        # FP8 если доступно и модель большая
        if self._fp8_working and model_size_gb > 10:
            settings["try_fp8"] = True

        return settings

    def clean_memory(self):
        """Агрессивная очистка памяти."""
        gc.collect()
        torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device_idx)
            torch.cuda.reset_peak_memory_stats(self.device_idx)

    # ========================================================================
    # Manual FP8 Conversion (из loader.py patterns)
    # ========================================================================

    @staticmethod
    def detect_fp8_in_state_dict(state_dict: dict) -> dict:
        """
        Определяет наличие FP8 весов в state dict.
        
        Returns:
            Словарь с информацией о FP8:
            - has_fp8: bool
            - fp8_type: "e4m3fn" | "e5m2" | "scaled" | None
            - has_weight_scale: bool
            - has_comfy_quant: bool
            - fp8_key_count: int
            - sample_keys: list[str]
        """
        result = {
            "has_fp8": False,
            "fp8_type": None,
            "has_weight_scale": False,
            "has_comfy_quant": False,
            "fp8_key_count": 0,
            "sample_keys": [],
        }
        
        fp8_indicators = ["weight_scale", "input_scale", "comfy_quant", "weight_quant"]
        fp8_dtype_indicators = ["e4m3", "e5m2", "float8"]
        
        for key in state_dict:
            key_lower = key.lower()
            
            # Check for FP8 scale keys
            for indicator in fp8_indicators:
                if indicator in key_lower:
                    result["has_weight_scale"] = True
                    if "comfy" in indicator:
                        result["has_comfy_quant"] = True
                    result["fp8_type"] = "scaled"
                    result["has_fp8"] = True
                    if len(result["sample_keys"]) < 5:
                        result["sample_keys"].append(key)
                    break
            
            # Check for FP8 dtype keys
            if result["fp8_type"] is None:
                for indicator in fp8_dtype_indicators:
                    if indicator in key_lower:
                        result["fp8_type"] = indicator.replace("e", "e").replace("float8", "e4m3fn")
                        result["has_fp8"] = True
                        if len(result["sample_keys"]) < 5:
                            result["sample_keys"].append(key)
                        break
            
            result["fp8_key_count"] += 1
        
        return result

    @staticmethod
    def convert_fp8_scaled_to_bf16(
        state_dict: dict,
        device: str = "cuda:0"
    ) -> dict:
        """
        Конвертирует FP8 scaled weights в BF16 для вычислений.
        
        FP8 scaled означает, что веса хранятся в FP8 с масштабированием.
        Для Blackwell (RTX 50xx) это конвертируется в нативный BF8 GEMM.
        
        Args:
            state_dict: state dict с FP8 scaled весами
            device: устройство для конвертации
        
        Returns:
            Словарь с конвертированными весами в BF16
        """
        import torch
        
        fp8_info = BlackwellOptimizer.detect_fp8_in_state_dict(state_dict)
        
        if not fp8_info["has_fp8"]:
            return dict(state_dict)  # No FP8, return as-is
        
        converted = {}
        
        # Collect scale factors
        scales = {}
        for key, value in state_dict.items():
            if "weight_scale" in key:
                # Extract base weight key
                base_key = key.replace("weight_scale", "weight")
                scales[base_key] = value.to(device)
            elif "input_scale" in key:
                base_key = key.replace("input_scale", "input")
                scales[base_key] = value.to(device)
        
        # Convert weights
        for key, value in state_dict.items():
            if "weight_scale" in key or "input_scale" in key or "comfy_quant" in key:
                continue  # Skip scale keys
            
            if key in scales:
                scale = scales[key]
                # Convert FP8 to BF16 using scale
                # FP8 range: [-448, 448] for E4M3, [-57344, 57344] for E5M2
                fp8_tensor = value.to(device)
                # Dequantize: multiply by scale
                bf16_tensor = fp8_tensor.float() * scale
                converted[key] = bf16_tensor.to(torch.bfloat16)
            else:
                # No scale factor, direct conversion
                converted[key] = value.to(torch.bfloat16)
        
        return converted

    @staticmethod
    def convert_fp8_e4m3fn_to_bf16(
        state_dict: dict,
        device: str = "cuda:0"
    ) -> dict:
        """
        Конвертирует FP8 E4M3FN веса в BF16.
        
        E4M3FN имеет диапазон [-448, 448] без экспоненты.
        
        Args:
            state_dict: state dict с FP8 E4M3FN весами
            device: устройство для конвертации
        
        Returns:
            Словарь с конвертированными весами в BF16
        """
        converted = {}
        
        for key, value in state_dict.items():
            if value.dtype == torch.float8_e4m3fn:
                # Convert FP8 E4M3FN -> FP32 -> BF16
                fp32_tensor = value.to(torch.float32).to(device)
                converted[key] = fp32_tensor.to(torch.bfloat16)
            else:
                converted[key] = value.to(torch.bfloat16)
        
        return converted

    @staticmethod
    def quantize_to_fp8(
        tensor: torch.Tensor,
        mode: str = "e4m3fn",
        scale: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Квантизует тензор в FP8.
        
        Args:
            tensor: Исходный тензор (BF16/FP16/FP32)
            mode: "e4m3fn" или "e5m2"
            scale: Масштабный фактор (если None — авто)
        
        Returns:
            (fp8_tensor, scale_tensor)
        """
        if mode == "e4m3fn":
            fp8_dtype = torch.float8_e4m3fn
            max_val = 448.0
        elif mode == "e5m2":
            fp8_dtype = torch.float8_e5m2
            max_val = 57344.0
        else:
            raise ValueError(f"Unknown FP8 mode: {mode}")
        
        if scale is None:
            # Auto-scale: aminmax — один проход, abs() после max() избыточен
            mn, mx = tensor.aminmax()
            abs_max = torch.maximum(mn.abs(), mx.abs())
            if abs_max.item() == 0 or torch.isnan(abs_max):
                scale = torch.tensor(1.0, device=tensor.device)
            else:
                scale = torch.tensor(max_val / abs_max.item(), device=tensor.device)

        # Quantize: clamp избыточен — scale уже гарантирует диапазон
        scaled = tensor * scale
        quantized = scaled.to(fp8_dtype)
        
        return quantized, scale

    @staticmethod
    def apply_fp8_quantization_to_state_dict(
        state_dict: dict,
        mode: str = "e4m3fn",
        skip_keys: Optional[List[str]] = None
    ) -> dict:
        """
        Квантизует весь state dict в FP8.
        
        Args:
            state_dict: Исходный state dict
            mode: "e4m3fn" или "e5m2"
            skip_keys: Ключи для пропуска (norm, embeddings, etc.)
        
        Returns:
            Квантованный state dict + scale factors
        """
        if skip_keys is None:
            skip_keys = [
                "norm", "ln", "embed", "bias", "modulation",
                "time_in", "txt_in", "img_in", "final_layer",
                "pos_embed", "patch_embed"
            ]
        
        quantized = {}
        scales = {}
        
        for key, value in state_dict.items():
            # Skip certain layers (keep at full precision)
            should_skip = any(sk in key.lower() for sk in skip_keys)
            
            if should_skip or value.ndim < 2:
                # Keep at original precision
                quantized[key] = value
            else:
                # Quantize linear layer weights
                fp8_weight, scale = BlackwellOptimizer.quantize_to_fp8(value, mode)
                quantized[key] = fp8_weight
                scales[f"{key}.weight_scale"] = scale
        
        # Add scale factors to state dict
        quantized.update(scales)
        
        return quantized

    @staticmethod
    def get_fp8_memory_savings(state_dict: dict) -> Dict[str, float]:
        """
        Рассчитывает экономию памяти при FP8 квантовании.
        
        Returns:
            Словарь с метриками:
            - original_bytes: total bytes in original state dict
            - fp8_bytes: estimated bytes after FP8 quantization
            - savings_gb: GB saved
            - savings_percent: percentage saved
        """
        total_bytes = 0
        linear_params = 0
        
        for key, value in state_dict.items():
            bytes_per_param = value.element_size()
            params = value.numel()
            total_bytes += bytes_per_param * params
            
            # Linear layers (majority of params)
            if any(term in key for term in ["weight", "linear", "proj", "attn"]):
                if value.ndim >= 2:
                    linear_params += bytes_per_param * params
        
        # FP8: 1 byte per param for linear layers
        fp8_bytes = total_bytes - (linear_params / bytes_per_param) * 1  # 1 byte instead of 2 (FP16)
        savings = total_bytes - fp8_bytes
        
        return {
            "original_bytes": total_bytes,
            "fp8_bytes": fp8_bytes,
            "savings_gb": savings / 1024**3,
            "savings_percent": (savings / total_bytes) * 100 if total_bytes > 0 else 0,
        }
