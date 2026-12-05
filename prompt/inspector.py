"""
Модуль анализа модели: определяет возможности пайплайна и возвращает профиль.
Не содержит логики выбора стратегии — только интроспекция.
"""

import torch
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    FluxPipeline,
)


@dataclass
class ModelProfile:
    """Полный профиль модели с возможностями пайплайна."""

    # --- Базовая идентификация ---
    model_type: str = "unknown"          # "sd15", "sdxl", "pony", "flux", "sd3", "unknown"
    is_pony: bool = False                # автоопределение по имени/тегам

    # --- Текстовые энкодеры ---
    encoder_count: int = 1               # 1 или 2 (для Flux может быть 0/1/2)
    has_dual_encoder: bool = False       # есть ли text_encoder_2

    # --- Диффузионная модель ---
    diffusion_backbone: str = "unknown"  # "unet" | "transformer" | "unknown"
    torch_dtype: torch.dtype = torch.float16
    device: str = "cuda:0"
    model_size_gb: float = 0.0           # примерный размер в ГБ

    # --- VAE ---
    has_vae: bool = False
    vae_dtype: Optional[torch.dtype] = None
    vae_device: Optional[str] = None
    vae_slicing: bool = False            # включён ли vae.enable_slicing()
    vae_tiling: bool = False             # включён ли vae.enable_tiling()

    # --- Scheduler ---
    scheduler_type: str = "unknown"      # имя класса scheduler'а

    # --- Токенизация ---
    max_tokens_clip_l: int = 77
    max_tokens_clip_g: int = 0           # 0 если нет второго энкодера

    # --- Возможности ---
    supports_chunking: bool = False      # можно ли разбивать промпт на чанки
    supports_embeddings: bool = False    # можно ли использовать prompt_embeds
    recommended_encoder: str = "clip_l"  # "clip_l", "clip_g", "both"
    fallback_to_strings: bool = True     # принудительный fallback

    # --- Offload ---
    is_offload: bool = False             # model_cpu_offload / sequential_offload
    offload_type: Optional[str] = None   # "cpu" | "sequential" | "disk" | None

    # --- Дополнительно ---
    raw_info: Dict[str, Any] = field(default_factory=dict)  # сырые данные для отладки

    # --- Convenience properties ---
    @property
    def is_sdxl(self) -> bool:
        return self.model_type in ("sdxl", "pony")

    @property
    def is_sd15(self) -> bool:
        return self.model_type == "sd15"

    @property
    def is_flux(self) -> bool:
        return self.model_type == "flux"

    def __repr__(self) -> str:
        return (
            f"ModelProfile(type={self.model_type}, enc={self.encoder_count}, "
            f"backbone={self.diffusion_backbone}, offload={self.is_offload}, "
            f"dtype={self.torch_dtype}, device={self.device}, "
            f"vae={self.has_vae}, embeddings={self.supports_embeddings}, "
            f"chunking={self.supports_chunking}, fallback={self.fallback_to_strings})"
        )


class ModelInspector:
    """Анализирует diffusers pipeline и возвращает ModelProfile."""

    @classmethod
    def analyze(cls, pipe) -> ModelProfile:
        if pipe is None:
            return ModelProfile(
                model_type="unknown",
                fallback_to_strings=True,
                supports_embeddings=False,
                supports_chunking=False,
            )

        profile = ModelProfile()

        # 1. Базовый тип модели
        profile.model_type = cls._get_model_type(pipe)
        profile.is_pony = cls._detect_pony(pipe, profile.model_type)
        if profile.is_pony:
            profile.model_type = "pony"

        is_flux = profile.model_type == "flux"
        is_sdxl = profile.is_sdxl
        is_sd15 = profile.is_sd15

        # 2. Диффузионная модель (UNet vs Transformer)
        profile.diffusion_backbone = cls._get_diffusion_backbone(pipe)

        # 3. Энкодеры
        profile.has_dual_encoder = hasattr(pipe, "text_encoder_2") and pipe.text_encoder_2 is not None
        profile.encoder_count = cls._count_encoders(pipe)

        # 4. Dtype и device
        profile.torch_dtype = cls._get_dtype(pipe)
        profile.device = cls._get_device(pipe)

        # 5. Размер модели (приблизительно)
        profile.model_size_gb = cls._estimate_model_size(pipe)

        # 6. VAE
        vae_info = cls._analyze_vae(pipe)
        profile.has_vae = vae_info["has_vae"]
        profile.vae_dtype = vae_info["vae_dtype"]
        profile.vae_device = vae_info["vae_device"]
        profile.vae_slicing = vae_info["vae_slicing"]
        profile.vae_tiling = vae_info["vae_tiling"]

        # 7. Scheduler
        profile.scheduler_type = cls._get_scheduler_type(pipe)

        # 8. Лимиты токенов
        profile.max_tokens_clip_l = 77
        profile.max_tokens_clip_g = 77 if profile.has_dual_encoder else 0
        if is_flux:
            profile.max_tokens_clip_l = getattr(pipe.config, "max_sequence_length", 512) if hasattr(pipe, "config") else 512
            profile.max_tokens_clip_g = 0

        # 9. Поддержка чанкинга
        profile.supports_chunking = is_sd15 or is_sdxl

        # 10. Рекомендованный энкодер
        if is_sdxl and profile.has_dual_encoder:
            profile.recommended_encoder = "both"
        elif is_sd15:
            profile.recommended_encoder = "clip_l"
        elif is_flux:
            profile.recommended_encoder = "clip_l"
        else:
            profile.recommended_encoder = "clip_l"

        # 11. Offload (должен быть ДО supports_embeddings)
        offload_info = cls._check_offload(pipe)
        profile.is_offload = offload_info["is_offload"]
        profile.offload_type = offload_info["offload_type"]

        # 12. Поддержка эмбеддингов (зависит от offload)
        profile.supports_embeddings = cls._check_embeddings_support(pipe, profile)

        # 13. Fallback на строки
        profile.fallback_to_strings = not profile.supports_embeddings

        # 14. Сырые данные для отладки
        profile.raw_info = {
            "pipe_class": type(pipe).__name__,
            "pipe_module": type(pipe).__module__,
            "has_tokenizer": hasattr(pipe, "tokenizer") and pipe.tokenizer is not None,
            "has_tokenizer_2": hasattr(pipe, "tokenizer_2") and pipe.tokenizer_2 is not None,
            "has_text_encoder": hasattr(pipe, "text_encoder") and pipe.text_encoder is not None,
            "has_text_encoder_2": hasattr(pipe, "text_encoder_2") and pipe.text_encoder_2 is not None,
            "has_text_encoder_3": hasattr(pipe, "text_encoder_3") and pipe.text_encoder_3 is not None,
            "has_unet": hasattr(pipe, "unet") and pipe.unet is not None,
            "has_transformer": hasattr(pipe, "transformer") and pipe.transformer is not None,
        }

        print(f"  [INSPECTOR] {profile}")
        return profile

    # ------------------------------------------------------------------
    # Вспомогательные методы
    # ------------------------------------------------------------------

    @staticmethod
    def _get_model_type(pipe) -> str:
        """Определяет тип модели по классу или атрибутам."""
        if isinstance(pipe, StableDiffusionXLPipeline):
            return "sdxl"
        elif isinstance(pipe, StableDiffusionPipeline):
            return "sd15"
        elif isinstance(pipe, FluxPipeline):
            return "flux"

        # Fallback по атрибутам (для кастомных pipeline-классов)
        if hasattr(pipe, "transformer") and not hasattr(pipe, "unet"):
            return "flux"
        if hasattr(pipe, "text_encoder_3") and pipe.text_encoder_3 is not None:
            return "sd3"
        if hasattr(pipe, "tokenizer_2") and pipe.tokenizer_2 is not None:
            return "sdxl"
        if hasattr(pipe, "tokenizer") and pipe.tokenizer is not None:
            return "sd15"

        return "unknown"

    @staticmethod
    def _detect_pony(pipe, model_type: str) -> bool:
        """Автоопределение Pony по имени модели или конфигу."""
        if model_type not in ("sdxl", "unknown"):
            return False

        # Проверяем имя модели в конфиге
        if hasattr(pipe, "config") and hasattr(pipe.config, "_name_or_path"):
            name = pipe.config._name_or_path.lower()
            if "pony" in name:
                return True

        # Проверяем атрибуты pipe (иногда устанавливаются вручную)
        if hasattr(pipe, "_model_name"):
            name = str(pipe._model_name).lower()
            if "pony" in name:
                return True

        return False

    @staticmethod
    def _get_diffusion_backbone(pipe) -> str:
        """Определяет, используется UNet или Transformer."""
        if hasattr(pipe, "transformer") and pipe.transformer is not None:
            return "transformer"
        if hasattr(pipe, "unet") and pipe.unet is not None:
            return "unet"
        return "unknown"

    @staticmethod
    def _count_encoders(pipe) -> int:
        """Считает активные текстовые энкодеры."""
        count = 0
        for attr in ["text_encoder", "text_encoder_2", "text_encoder_3"]:
            if hasattr(pipe, attr) and getattr(pipe, attr) is not None:
                count += 1
        return count

    @staticmethod
    def _get_dtype(pipe) -> torch.dtype:
        """Извлекает dtype из diffusion backbone, fallback на text_encoder."""
        # Пробуем UNet / Transformer
        module = getattr(pipe, "unet", None) or getattr(pipe, "transformer", None)
        if module is not None:
            try:
                return next(module.parameters()).dtype
            except StopIteration:
                pass

        # Fallback на text_encoder
        if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
            try:
                return next(pipe.text_encoder.parameters()).dtype
            except StopIteration:
                pass

        return torch.float16

    @staticmethod
    def _get_device(pipe) -> str:
        """Извлекает device из diffusion backbone, fallback на text_encoder."""
        module = getattr(pipe, "unet", None) or getattr(pipe, "transformer", None)
        if module is not None:
            try:
                return str(next(module.parameters()).device)
            except StopIteration:
                pass

        if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
            try:
                return str(next(pipe.text_encoder.parameters()).device)
            except StopIteration:
                pass

        return "cuda:0"

    @staticmethod
    def _estimate_model_size(pipe) -> float:
        """Приблизительный размер модели в ГБ (по параметрам)."""
        total_params = 0
        for attr in ["unet", "transformer", "vae", "text_encoder", "text_encoder_2", "text_encoder_3"]:
            if hasattr(pipe, attr):
                module = getattr(pipe, attr)
                if module is not None:
                    try:
                        for p in module.parameters():
                            total_params += p.numel()
                    except Exception:
                        pass
        # float16 = 2 bytes per param
        return (total_params * 2) / (1024 ** 3)

    @staticmethod
    def _analyze_vae(pipe) -> Dict[str, Any]:
        """Анализирует VAE: наличие, dtype, device, slicing, tiling."""
        result = {
            "has_vae": False,
            "vae_dtype": None,
            "vae_device": None,
            "vae_slicing": False,
            "vae_tiling": False,
        }

        if not hasattr(pipe, "vae") or pipe.vae is None:
            return result

        result["has_vae"] = True
        try:
            result["vae_dtype"] = next(pipe.vae.parameters()).dtype
        except StopIteration:
            pass
        try:
            result["vae_device"] = str(next(pipe.vae.parameters()).device)
        except StopIteration:
            pass

        # Проверяем slicing / tiling
        if hasattr(pipe.vae, "enable_slicing"):
            # В diffusers slicing активируется через enable_slicing(),
            # но флаг состояния обычно не публичный. Проверим приватные атрибуты.
            result["vae_slicing"] = getattr(pipe.vae, "_slice_size", None) is not None
        if hasattr(pipe.vae, "enable_tiling"):
            result["vae_tiling"] = getattr(pipe.vae, "_tile_size", None) is not None or getattr(pipe.vae, "_use_tiling", False)

        return result

    @staticmethod
    def _get_scheduler_type(pipe) -> str:
        """Возвращает имя класса scheduler'а."""
        if hasattr(pipe, "scheduler") and pipe.scheduler is not None:
            return type(pipe.scheduler).__name__
        return "unknown"

    @staticmethod
    def _check_offload(pipe) -> Dict[str, Any]:
        """Проверяет, активен ли offload и какого типа."""
        result = {"is_offload": False, "offload_type": None}

        # Diffusers model_cpu_offload
        if hasattr(pipe, "_offload_device") and pipe._offload_device is not None:
            result["is_offload"] = True
            result["offload_type"] = "cpu"

        # accelerate hook
        if hasattr(pipe, "_hf_hook") and pipe._hf_hook is not None:
            result["is_offload"] = True
            hook_type = type(pipe._hf_hook).__name__.lower()
            if "cpu" in hook_type:
                result["offload_type"] = "cpu"
            elif "sequential" in hook_type:
                result["offload_type"] = "sequential"
            elif "disk" in hook_type:
                result["offload_type"] = "disk"
            else:
                result["offload_type"] = "cpu"

        # Явно выставленный флаг
        if hasattr(pipe, "model_cpu_offload"):
            if getattr(pipe, "model_cpu_offload", False):
                result["is_offload"] = True
                if result["offload_type"] is None:
                    result["offload_type"] = "cpu"

        return result

    @staticmethod
    def _check_embeddings_support(pipe, profile: ModelProfile) -> bool:
        """
        Определяет, можно ли безопасно использовать prompt_embeds.
        """
        # Offload ломает эмбеддинги
        if profile.is_offload:
            print("  [INSPECTOR] Embeddings disabled: model offload is active")
            return False

        # Flux не принимает prompt_embeds
        if profile.is_flux:
            print("  [INSPECTOR] Embeddings disabled: Flux uses strings only")
            return False

        # SDXL без второго энкодера
        if profile.is_sdxl and not profile.has_dual_encoder:
            print("  [INSPECTOR] Embeddings disabled: SDXL without second encoder")
            return False

        # FP32 с одним энкодером — потенциально проблемно
        if profile.encoder_count == 1 and profile.torch_dtype == torch.float32 and profile.is_sd15:
            print("  [INSPECTOR] Embeddings disabled: FP32 + single encoder may be unstable")
            return False

        return True
