"""
Blackwell Optimizer — FP8/BF16 утилиты для RTX 50xx (Blackwell).
Автоматическая оптимизация моделей под нативный BF8 GEMM.
"""
import gc
import torch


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

    @property
    def is_blackwell(self) -> bool:
        return self._is_blackwell

    @property
    def fp8_supported(self) -> bool:
        return self._fp8_supported

    @property
    def bf16_supported(self) -> bool:
        return self._bf16_supported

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
