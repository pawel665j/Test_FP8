import importlib
import logging
import os.path
import re
from functools import partial
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from backend.diffusion_engine.base import ForgeDiffusionEngine

import torch
import yaml
from transformers.modeling_utils import no_init_weights

import backend.args
from backend import memory_management, utils
from backend.diffusion_engine.anima import Anima
from backend.diffusion_engine.chroma import Chroma
from backend.diffusion_engine.ernie import ErnieImage
from backend.diffusion_engine.fibo import Fibo2
from backend.diffusion_engine.fibo1 import Fibo1
from backend.diffusion_engine.flux import Flux
from backend.diffusion_engine.flux2 import Flux2
from backend.diffusion_engine.flux2_dev import Flux2Dev
from backend.diffusion_engine.flux3 import Flux3
from backend.diffusion_engine.krea import Krea2
from backend.diffusion_engine.lumina import Lumina2
from backend.diffusion_engine.moss_image import MOSSImage
from backend.diffusion_engine.mugen import Mugen
from backend.diffusion_engine.pid import PiD
from backend.diffusion_engine.qwen import QwenImage
from backend.diffusion_engine.qwen21 import QwenImage21
from backend.diffusion_engine.sd15 import StableDiffusion
from backend.diffusion_engine.sd35 import StableDiffusion3
from backend.diffusion_engine.sdxl import StableDiffusionXL, StableDiffusionXLRefiner
from backend.diffusion_engine.wan import Wan
from backend.diffusion_engine.zimage import ZImage
from backend.logging import setup_logger
from backend.operations import using_forge_operations
from backend.state_dict import (
    convert_quantization,
    detect_quantization,
    load_state_dict,
    state_dict_prefix_replace,
    try_filter_state_dict,
)
from backend.utils import (
    beautiful_print_gguf_state_dict_statics,
    load_torch_file,
    read_arbitrary_config,
)
from modules_forge.packages.comfy.utils import convert_diffusers_mmdit
from remi.ui.errors import UnusableModel

possible_models: tuple["ForgeDiffusionEngine"] = (StableDiffusion, StableDiffusionXLRefiner, StableDiffusionXL, Mugen, Chroma, Flux, Flux2, Flux2Dev, Flux3, Wan, QwenImage, QwenImage21, Krea2, Lumina2, ZImage, Anima, ErnieImage, PiD, MOSSImage, Fibo2, Fibo1, StableDiffusion3)

logger = logging.getLogger("loader")
setup_logger(logger)

HF = os.path.join(os.path.dirname(__file__), "huggingface")


def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
    config_path = os.path.join(repo_path, component_name)

    if component_name in ["feature_extractor", "safety_checker"]:
        return None

    if lib_name in ["transformers", "diffusers"]:
        if component_name == "scheduler":
            cls = getattr(importlib.import_module(lib_name), cls_name)
            return cls.from_pretrained(os.path.join(repo_path, component_name))
        if component_name.startswith("tokenizer"):
            from backend.huggingface import ensure_tokenizer

            cls = getattr(importlib.import_module(lib_name), cls_name)
            comp = cls.from_pretrained(ensure_tokenizer(os.path.join(repo_path, component_name)))
            comp._eventual_warn_about_too_long_sequence = lambda *args, **kwargs: None
            return comp

        # region dtype

        state_dict_dtype = utils.weight_dtype(state_dict) if isinstance(state_dict, dict) else None

        def _detect_dtype(key: str, storage_dtype: torch.dtype, quant_config: dict = None) -> torch.dtype:
            if quant_config is not None:
                logger.info(f"Using {quant_config.pop('layout')} for {key}")
                return storage_dtype if state_dict_dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else state_dict_dtype
            elif state_dict_dtype in (torch.float8_e4m3fn, torch.float8_e5m2, "gguf"):
                _log = f"{state_dict_dtype}" + (" (pre-quant)" if state_dict_dtype == "gguf" else "")
                logger.info(f"Using Detected {key} Data Type: {_log}")
                if state_dict_dtype == "gguf":
                    beautiful_print_gguf_state_dict_statics(state_dict)
                return state_dict_dtype
            else:
                logger.info(f"Using Default {key} Data Type: {storage_dtype}")
                return storage_dtype

        # region VAE

        if cls_name == "PiDAutoVAE":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have VAE state dict!"
            _dim: int = state_dict.pop("_dim")

            if _dim == 4:
                cls_name = "AutoencoderKL"
                config_path = os.path.join(HF, "stabilityai", "stable-diffusion-xl-base-1.0", "vae_1_0")
            elif _dim == 128:
                cls_name = "AutoencoderKLFlux2"
                config_path = os.path.join(HF, "black-forest-labs", "FLUX.2-klein-9B", "vae")
            elif _dim == 16:
                if "decoder.middle.0.residual.0.gamma" in state_dict:
                    cls_name = "AutoencoderKLQwenImage"
                    config_path = os.path.join(HF, "Qwen", "Qwen-Image", "vae")
                else:
                    cls_name = "AutoencoderKL"
                    config_path = os.path.join(HF, "black-forest-labs", "FLUX.1-dev", "vae")
            else:
                raise NotImplementedError

        if cls_name == "AutoencoderKL":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have VAE state dict!"
            from backend.nn.vae import IntegratedAutoencoderKL

            config = IntegratedAutoencoderKL.load_config(config_path)

            with no_init_weights():
                with using_forge_operations(device=memory_management.cpu, dtype=memory_management.vae_dtype(), extra_dtype="vae"):
                    model = from_own_config(IntegratedAutoencoderKL, config)

            load_state_dict(model, state_dict, ignore_start="loss.")
            return model
        if cls_name == "AutoencoderKLFlux2":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have VAE state dict!"
            from backend.nn.vae import AutoencoderKLFlux2

            config = AutoencoderKLFlux2.load_config(config_path)

            if int(state_dict["decoder.conv_in.weight"].shape[0]) == 384:  # Small Decoder
                config["dch"] = 96

            with no_init_weights():
                with using_forge_operations(device=memory_management.cpu, dtype=memory_management.vae_dtype(), extra_dtype="vae"):
                    model = from_own_config(AutoencoderKLFlux2, config)

            load_state_dict(model, state_dict, ignore_start="loss.")
            return model
        if cls_name == "AutoencoderKLQwenImage21":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have VAE state dict!"
            from backend.nn.qwen21_vae import Wan22VAE

            config = Wan22VAE.load_config(config_path)

            config.update({"dim": int(state_dict["encoder.conv1.weight"].shape[0]), "dec_dim": int(state_dict["decoder.head.0.gamma"].shape[0]), "z_dim": 64, "dim_mult": [1, 2, 4, 8, 8], "num_res_blocks": 2, "attn_scales": [], "temporal_downsample": [False, True, True, True], "dropout": 0.0, "image_channels": int(state_dict["decoder.head.2.weight"].shape[0]), "patch_size": 1, "temporal_kernel": 1})

            dtype = memory_management.vae_dtype(allowed_dtypes=[torch.bfloat16, torch.float16, torch.float32])

            with no_init_weights():
                with using_forge_operations(device=memory_management.cpu, dtype=dtype, extra_dtype="vae"):
                    model = from_own_config(Wan22VAE, config)

            load_state_dict(model, state_dict, ignore_start="loss.")
            return model
        if cls_name == "AutoencoderKLWan" and read_arbitrary_config(config_path).get("z_dim") == 48:  # Remi: Bria FIBO, the Wan 2.2 VAE
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have VAE state dict!"
            from backend.nn.qwen21_diffusers import convert_diffusers_qwen21_vae, is_diffusers_qwen21_vae
            from backend.nn.qwen21_vae import Wan22VAE

            if is_diffusers_qwen21_vae(state_dict):
                state_dict = convert_diffusers_qwen21_vae(state_dict)
            config = read_arbitrary_config(config_path)
            patch = int(config.get("patch_size", 2))
            config = {"dim": int(config["base_dim"]), "dec_dim": int(config["decoder_base_dim"]), "z_dim": 48, "dim_mult": list(config["dim_mult"]), "num_res_blocks": int(config["num_res_blocks"]), "attn_scales": list(config["attn_scales"]), "temporal_downsample": list(config["temperal_downsample"]), "dropout": 0.0, "image_channels": int(config["in_channels"]) // (patch * patch), "patch_size": patch, "temporal_kernel": 3}
            dtype = memory_management.vae_dtype(allowed_dtypes=[torch.bfloat16, torch.float16, torch.float32])

            with no_init_weights():
                with using_forge_operations(device=memory_management.cpu, dtype=dtype, extra_dtype="vae"):
                    model = from_own_config(Wan22VAE, config)

            load_state_dict(model, state_dict, ignore_start="loss.")
            return model
        if cls_name in ["AutoencoderKLWan", "AutoencoderKLQwenImage"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have VAE state dict!"

            if "post_quant_conv.weight" in state_dict:  # 2D
                from backend.nn.wan_vae_2d import Qwen2DVAE as WanVAE

                config = {}
                dtype = memory_management.vae_dtype()

            else:
                from backend.nn.wan_vae import WanVAE

                config = WanVAE.load_config(config_path)
                config["image_channels"] = int(state_dict["encoder.conv1.weight"].shape[1])
                config["conv_out_channels"] = int(state_dict["decoder.head.2.weight"].shape[0])
                dtype = memory_management.vae_dtype(allowed_dtypes=[torch.bfloat16, torch.float16, torch.float32])

            with no_init_weights():
                with using_forge_operations(device=memory_management.cpu, dtype=dtype, extra_dtype="vae"):
                    model = from_own_config(WanVAE, config)

            load_state_dict(model, state_dict)
            return model

        # region Text Encoder

        if component_name.startswith("text_encoder") and cls_name in ["CLIPTextModel", "CLIPTextModelWithProjection"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have CLIP state dict!"

            from transformers import CLIPTextConfig, CLIPTextModel

            from backend.nn.clip import IntegratedCLIP

            config = CLIPTextConfig.from_pretrained(config_path)

            with no_init_weights():
                with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=True, sd_dtype=state_dict_dtype):
                    model = IntegratedCLIP(CLIPTextModel, config, add_text_projection=True)

            load_state_dict(model, state_dict, ignore_errors=["transformer.text_projection.weight", "transformer.text_model.embeddings.position_ids", "logit_scale"], log_name=cls_name)
            return model
        if cls_name == "Qwen2_5_VLForConditionalGeneration":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have Qwen 2.5 state dict!"

            from backend.nn.llm.llama import Qwen25_7BVLI

            config = read_arbitrary_config(config_path)

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("Qwen2.5", memory_management.text_encoder_dtype(), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=True, extra_dtype=storage_dtype):
                        model = Qwen25_7BVLI(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = Qwen25_7BVLI(config)

            load_state_dict(model, state_dict, log_name=cls_name, ignore_start="lm_head.")
            return model
        if cls_name == "Gemma2Model":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have Gemma2 state dict!"

            from backend.nn.llm.llama import Gemma2_2B

            config = read_arbitrary_config(config_path)

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("Gemma2", memory_management.text_encoder_dtype(), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=False, extra_dtype=storage_dtype):
                        model = Gemma2_2B(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = Gemma2_2B(config)

            load_state_dict(model, state_dict, log_name=cls_name, ignore_start="lm_head.")
            return model
        if cls_name == "SmolLM3ForCausalLM":  # Remi: Bria FIBO's text encoder
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have SmolLM3 state dict!"

            from backend.nn.llm.llama import SmolLM3_3B

            config = read_arbitrary_config(config_path)

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("SmolLM3", memory_management.text_encoder_dtype(), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=False, extra_dtype=storage_dtype):
                        model = SmolLM3_3B(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = SmolLM3_3B(config)

            load_state_dict(model, state_dict, log_name=cls_name, ignore_start="lm_head.")
            return model
        if cls_name == "Mistral3Model":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have Mistral3 state dict!"

            from backend.nn.llm.llama import Ministral3_3B

            config = read_arbitrary_config(config_path)

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("Mistral3", memory_management.text_encoder_dtype(), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=False, extra_dtype=storage_dtype):
                        model = Ministral3_3B(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = Ministral3_3B(config)

            load_state_dict(model, state_dict, log_name=cls_name)
            return model
        if cls_name == "Mistral3ForConditionalGeneration":  # Remi: FLUX.2 [dev]'s Mistral Small 3.x, layers 0..29
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have Mistral Small 3 state dict!"

            from backend.nn.llm.mistral3_small import Mistral3Small24B

            config = read_arbitrary_config(config_path)

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("Mistral3", memory_management.text_encoder_dtype(), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=False, extra_dtype=storage_dtype):
                        model = Mistral3Small24B(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = Mistral3Small24B(config)

            load_state_dict(model, state_dict, log_name=cls_name)
            return model
        if cls_name == "AnimaQwen35":  # Remi: Anima-3.8B's second text encoder (no config folder)
            from backend.nn.anima_qwen35 import AnimaQwen35, normalize_qwen35_4b_state_dict

            normalized, has_release_head = normalize_qwen35_4b_state_dict(state_dict)
            quant_config = detect_quantization(normalized)
            norm_dtype = utils.weight_dtype(normalized)
            compute_dtype = memory_management.text_encoder_dtype()

            if norm_dtype == "gguf":
                storage_dtype = _detect_dtype("AnimaQwen35", compute_dtype, quant_config)
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=compute_dtype, manual_cast_enabled=True, extra_dtype=storage_dtype):
                        model = AnimaQwen35(include_head=has_release_head)
                model.requires_grad_(False)
                expected = set(model.state_dict()) | {
                    f"{name}.weight" for name, module in model.named_modules() if getattr(module, "weight", True) is None
                }
                if missing := sorted(expected - normalized.keys()):
                    raise ValueError(f"Incomplete Qwen3.5 4B GGUF for Anima-3.8B: missing {len(missing)} keys ({missing[:5]})")
                load_state_dict(model, normalized, log_name=cls_name)
                memory_management.bake_gguf_model(model)
                model.compute_dtype = compute_dtype
                return model

            if quant_config is not None:
                storage_dtype = _detect_dtype("AnimaQwen35", compute_dtype, quant_config)
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=norm_dtype, extra_dtype=quant_config):
                        model = AnimaQwen35(include_head=has_release_head)
                model.requires_grad_(False)
                expected = set(model.state_dict())
                if missing := sorted(expected - normalized.keys()):
                    raise ValueError(f"Incomplete quantized Qwen3.5 4B for Anima-3.8B: missing {len(missing)} keys ({missing[:5]})")
                load_state_dict(model, normalized, log_name=cls_name)
                model.compute_dtype = compute_dtype
                return model

            dtypes = {t.dtype for t in normalized.values() if isinstance(t, torch.Tensor)}
            # The community release mixes FP8 linears with BF16 norms/embeddings: keep each
            # tensor's own dtype via assign=True. Uniform HF safetensors respect text_encoder_dtype().
            preserve_mixed = has_release_head or len(dtypes) > 1 or norm_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            if preserve_mixed:
                with no_init_weights():
                    with using_forge_operations(device=torch.device("meta"), dtype=compute_dtype, manual_cast_enabled=True):
                        model = AnimaQwen35(include_head=has_release_head)
                model.requires_grad_(False)
                expected = set(model.state_dict())
                missing, unexpected = sorted(expected - normalized.keys()), sorted(normalized.keys() - expected)
                if missing or unexpected:
                    raise ValueError(f"Not Anima-3.8B's Qwen3.5 4B: missing {missing[:5]}, unexpected {unexpected[:5]}")
                model.load_state_dict(normalized, strict=True, assign=True)
                embed_dtype = model.embed_tokens.weight.dtype
                model.compute_dtype = embed_dtype if embed_dtype in (torch.bfloat16, torch.float16, torch.float32) else compute_dtype
                logger.info(f"Anima-3.8B Qwen3.5 4B: {', '.join(sorted({str(t.dtype).removeprefix('torch.') for t in normalized.values()}))} weights")
                return model

            storage_dtype = _detect_dtype("AnimaQwen35", compute_dtype)
            with no_init_weights():
                with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=norm_dtype):
                    model = AnimaQwen35(include_head=has_release_head)
            model.requires_grad_(False)
            expected = set(model.state_dict())
            missing, unexpected = sorted(expected - normalized.keys()), sorted(normalized.keys() - expected)
            if missing or unexpected:
                raise ValueError(f"Not Anima-3.8B's Qwen3.5 4B: missing {missing[:5]}, unexpected {unexpected[:5]}")
            load_state_dict(model, normalized, log_name=cls_name)
            model.compute_dtype = compute_dtype
            logger.info(f"Anima-3.8B Qwen3.5 4B (HF): storage={storage_dtype}, compute={compute_dtype}")
            return model
        if cls_name in ["Qwen3Model", "Qwen3ForCausalLM", "Qwen3VLModel", "Qwen3VLForConditionalGeneration"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have Qwen3 state dict!"

            config = read_arbitrary_config(config_path)

            if cls_name == "Qwen3VLModel":
                from backend.nn.llm.llama import Qwen3VL

                QTE = partial(Qwen3VL, model_type="qwen3vl_4b")
            elif cls_name == "Qwen3VLForConditionalGeneration":
                from backend.nn.llm.llama import Qwen3VL

                QTE = partial(Qwen3VL, model_type="qwen3vl_8b")
            elif config["hidden_size"] == 4096:
                from backend.nn.llm.llama import Qwen3_8B as QTE
            elif config["hidden_size"] == 2560:
                from backend.nn.llm.llama import Qwen3_4B as QTE
            else:
                from backend.nn.llm.llama import Qwen3_06B as QTE

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("Qwen3", memory_management.text_encoder_dtype(), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=False, extra_dtype=storage_dtype):
                        model = QTE(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = QTE(config)

            if cls_name.startswith("Qwen3VL"):
                if storage_dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and quant_config is None:
                    precise_dtype = memory_management.text_encoder_dtype()
                    for module in model.modules():
                        keep_module = isinstance(module, (torch.nn.Embedding, torch.nn.LayerNorm, torch.nn.RMSNorm, torch.nn.Conv3d)) or type(module).__name__ == "RMSNorm"
                        for param_name, param in list(module.named_parameters(recurse=False)):
                            if param.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and (keep_module or param_name == "bias"):
                                setattr(module, param_name, torch.nn.Parameter(param.detach().to(precise_dtype), requires_grad=False))
                state_dict = state_dict_prefix_replace(
                    state_dict,
                    {
                        "model.language_model.": "model.",
                        "language_model.": "model.",
                        "model.visual.": "visual.",
                        "lm_head.": "model.lm_head.",
                    },
                )

            load_state_dict(model, state_dict, log_name=cls_name, ignore_start="lm_head.")
            return model
        if cls_name == "Qwen3_5Model":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have Qwen3.5 state dict!"

            config = read_arbitrary_config(config_path)

            from backend.nn.llm.llama import Qwen35_9B

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("Qwen3.5", memory_management.text_encoder_dtype(), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=True, extra_dtype=storage_dtype):
                        model = Qwen35_9B(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = Qwen35_9B(config)

            state_dict = state_dict_prefix_replace(
                state_dict,
                {
                    "model.language_model.": "model.",
                    "language_model.": "model.",
                    "model.visual.": "visual.",
                    "lm_head.": "model.lm_head.",
                },
            )
            has_vision = any(k.startswith("visual.") for k in state_dict)

            load_state_dict(model, state_dict, log_name=cls_name, ignore_start=["mtp", "model.lm_head"])
            if storage_dtype == "gguf":
                memory_management.bake_gguf_model(model)
            model.has_vision = has_vision
            return model
        if cls_name in ["T5EncoderModel", "UMT5EncoderModel"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have T5 state dict!"

            if filename := state_dict.get("transformer.filename", None):
                if memory_management.is_device_cpu(memory_management.text_encoder_device()):
                    raise SystemError("Nunchaku T5XXL does not support CPU!")

                from backend.nn.svdq import SVDQ_AVAILABLE, SVDQT5

                if not SVDQ_AVAILABLE:
                    raise UnsupportedModelError(f"{os.path.basename(filename)}: the Nunchaku (AWQ INT4) T5 needs the nunchaku package; relaunch with --nunchaku")

                logger.info("Using Nunchaku T5XXL")
                model = SVDQT5(filename)
                return model

            from backend.nn.t5 import IntegratedT5

            config = read_arbitrary_config(config_path)

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("T5XXL", memory_management.text_encoder_dtype(), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=False, extra_dtype=storage_dtype):
                        model = IntegratedT5(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = IntegratedT5(config)

            load_state_dict(model, state_dict, log_name=cls_name, ignore_errors=["transformer.encoder.embed_tokens.weight", "logit_scale"])
            return model

        # region UNet / DiT

        if cls_name in ["UNet2DConditionModel", "FluxTransformer2DModel", "Flux2Transformer2DModel", "Flux3Transformer2DModel", "ChromaTransformer2DModel", "WanTransformer3DModel", "QwenImageTransformer2DModel", "QwenImage21Transformer2DModel", "Lumina2Transformer2DModel", "ZImageTransformer2DModel", "CosmosTransformer3DModel", "ErnieImageTransformer2DModel", "PiDTransformer2DModel", "Krea2Transformer2DModel", "MOSSImageTransformer", "BriaFibo2Transformer2DModel", "BriaFiboTransformer2DModel", "SD3Transformer2DModel"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have model state dict!"
            pre_func: Callable[[torch.nn.Module], torch.nn.Module] = lambda mdl: mdl
            model_loader = None

            if cls_name == "UNet2DConditionModel":
                from backend.nn.unet import IntegratedUNet2DConditionModel

                model_loader = lambda c: IntegratedUNet2DConditionModel(**c)
            elif cls_name in ["FluxTransformer2DModel", "Flux2Transformer2DModel"]:
                if guess.nunchaku:
                    from backend.nn.svdq import SVDQFluxTransformer2DModel

                    model_loader = lambda c: SVDQFluxTransformer2DModel(c)
                else:
                    from backend.nn.flux import IntegratedFluxTransformer2DModel

                    model_loader = lambda c: IntegratedFluxTransformer2DModel(**c)
            elif cls_name == "ChromaTransformer2DModel":
                from backend.nn.chroma import IntegratedChromaTransformer2DModel

                model_loader = lambda c: IntegratedChromaTransformer2DModel(**c)
            elif cls_name == "WanTransformer3DModel":
                from backend.nn.wan import WanModel

                model_loader = lambda c: WanModel(**c)
            elif cls_name == "QwenImageTransformer2DModel":
                if guess.nunchaku:
                    guess.unet_config.pop("filename")
                    from backend.nn.svdq import NunchakuQwenImageTransformer2DModel

                    model_loader = lambda c: NunchakuQwenImageTransformer2DModel(**c)
                else:
                    from backend.nn.qwen import QwenImageTransformer2DModel

                    model_loader = lambda c: QwenImageTransformer2DModel(**c)
            elif cls_name == "QwenImage21Transformer2DModel":
                from backend.nn.qwen21 import QwenImage21Transformer2DModel

                model_loader = lambda c: QwenImage21Transformer2DModel(**c)
            elif cls_name in ("Lumina2Transformer2DModel", "ZImageTransformer2DModel"):
                if guess.nunchaku:
                    guess.unet_config.pop("filename")
                    precision = guess.unet_config.pop("precision")
                    rank = guess.unet_config.pop("rank")

                    from backend.nn.svdq import patch_nunchaku_zimage

                    pre_func = partial(patch_nunchaku_zimage, precision=precision, rank=rank)

                from backend.nn.lumina import NextDiT

                model_loader = lambda c: NextDiT(**c)
            elif cls_name == "CosmosTransformer3DModel":
                from backend.nn.anima import Anima

                model_loader = lambda c: Anima(**c)
            elif cls_name == "ErnieImageTransformer2DModel":
                from backend.nn.ernie import ErnieImageModel

                model_loader = lambda c: ErnieImageModel(**c)
            elif cls_name == "PiDTransformer2DModel":
                from backend.nn.pixeldit.pid import PidNet

                model_loader = lambda c: PidNet(**c)
            elif cls_name == "Krea2Transformer2DModel":
                from backend.nn.krea import SingleStreamDiT

                model_loader = lambda c: SingleStreamDiT(**c)
            elif cls_name == "BriaFibo2Transformer2DModel":
                from backend.nn.fibo2 import Fibo2Transformer

                model_loader = lambda c: Fibo2Transformer(**c)
            elif cls_name == "BriaFiboTransformer2DModel":  # Remi: Bria FIBO (v1)
                from backend.nn.fibo1 import Fibo1Transformer

                model_loader = lambda c: Fibo1Transformer(**c)
            elif cls_name == "SD3Transformer2DModel":  # Remi: Stable Diffusion 3 / 3.5
                from backend.nn.mmditx import MMDiTX

                model_loader = lambda c: MMDiTX(**c)
            elif cls_name == "Flux3Transformer2DModel":
                from backend.nn.flux3 import Flux3 as Flux3DiT

                model_loader = lambda c: Flux3DiT(**c)
            elif cls_name == "MOSSImageTransformer":
                from backend.nn.moss_image import MOSSImage as MOSSImageDiT

                model_loader = lambda c: MOSSImageDiT(**c)

            load_device = memory_management.get_torch_device()
            offload_device = memory_management.unet_offload_device()

            unet_config = guess.unet_config.copy()
            state_dict_parameters = utils.calculate_parameters(state_dict)
            quant_config = "nunchaku" if guess.nunchaku else detect_quantization(state_dict, is_unet=True)

            override_dtype = backend.args.dynamic_args.forge_unet_storage_dtype

            from backend.nn.anima_quant import keep_sensitive_weights_precise, quantize_on_load, should_keep_sensitive_weights_precise, should_quantize_on_load

            anima_quant = backend.args.dynamic_args.anima_quant
            if should_quantize_on_load(anima_quant, cls_name, quant_config, guess.nunchaku, state_dict_dtype):
                quantize_on_load(state_dict, anima_quant, load_device)
                quant_config = detect_quantization(state_dict, is_unet=True)
                state_dict_parameters = utils.calculate_parameters(state_dict)  # counted as for a pre-quantized checkpoint

            if guess.nunchaku:
                storage_dtype = torch.bfloat16
                logger.info(f"Using Nunchaku Model Data Type: {storage_dtype}")
            elif quant_config is not None:
                storage_dtype = torch.bfloat16
                logger.info(f"Using {quant_config.pop('layout')} for Model")
            elif state_dict_dtype in (torch.float8_e4m3fn, torch.float8_e5m2, "gguf"):
                storage_dtype = state_dict_dtype
                _log = f"{state_dict_dtype}" + (" (pre-quant)" if state_dict_dtype == "gguf" else "")
                logger.info(f"Using Detected Model Data Type: {_log}")
                if state_dict_dtype == "gguf":
                    beautiful_print_gguf_state_dict_statics(state_dict)
            else:
                if override_dtype is not None:
                    storage_dtype = override_dtype
                else:
                    storage_dtype = memory_management.unet_dtype(device=load_device, model_params=state_dict_parameters, supported_dtypes=guess.supported_inference_dtypes, weight_dtype=state_dict_dtype)
                if storage_dtype == state_dict_dtype:
                    logger.info(f"Using Default Model Data Type: {storage_dtype}")
                else:
                    logger.info(f"Using Override Model Data Type: {storage_dtype}")

            if guess.nunchaku:
                computation_dtype = storage_dtype
            else:
                computation_dtype = memory_management.inference_cast(weight_dtype=storage_dtype, inference_device=load_device, supported_dtypes=guess.supported_inference_dtypes)

            if storage_dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and not memory_management.supports_cast(load_device, storage_dtype):
                logger.warning(f"{storage_dtype} storage is not supported on {load_device}; falling back to {computation_dtype}")
                storage_dtype = computation_dtype

            backend.args.dynamic_args.ops = None

            if storage_dtype == "gguf":
                initial_device = memory_management.unet_initial_load_device(parameters=state_dict_parameters, dtype=computation_dtype)
                need_manual_cast = False
                to_args = dict(device=initial_device, dtype=computation_dtype)

                with no_init_weights():
                    with using_forge_operations(**to_args, manual_cast_enabled=need_manual_cast, extra_dtype=storage_dtype):
                        model = model_loader(unet_config)
            else:
                initial_device = memory_management.unet_initial_load_device(parameters=state_dict_parameters, dtype=storage_dtype)
                need_manual_cast = storage_dtype != computation_dtype
                to_args = dict(device=initial_device, dtype=storage_dtype)

                with no_init_weights():
                    with using_forge_operations(**to_args, manual_cast_enabled=need_manual_cast, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = model_loader(unet_config)

            model = pre_func(model)
            if should_keep_sensitive_weights_precise(cls_name, storage_dtype, state_dict_dtype):
                # On-the-fly FP8 storage: keep the registered DiT's embedders,
                # modulation, final layer and norms at full precision.
                from backend.nn.dit_registry import capability_for_dit_cls

                kept = keep_sensitive_weights_precise(model, computation_dtype)
                cap = capability_for_dit_cls(cls_name)
                label = cap.engine_label if cap is not None else "DiT"
                logger.info(f"{label}: kept {kept} precision-sensitive parameters in {computation_dtype}")
            if getattr(model, "anima_v2_connector", None) is not None:
                # Remi: a connector loaded with missing (zero-filled) weights would silently
                # do nothing; a quantized 3.8B that dropped it is refused instead
                from backend.nn.anima_connector import connector_state_keys

                expected = connector_state_keys(unet_config["semantic_connector"])
                if missing := sorted(expected - state_dict.keys()):
                    raise ValueError(f"Anima-3.8B checkpoint without its semantic connector weights: missing {len(missing)} ({', '.join(missing[:3])}...)")
            load_state_dict(model, state_dict)

            model.config = unet_config
            model.storage_dtype = storage_dtype
            model.computation_dtype = computation_dtype
            model.load_device = load_device
            model.initial_device = initial_device
            model.offload_device = offload_device

            return model

    logger.warning(f'Skipping "{component_name}" ({lib_name}.{cls_name})')
    return None


def replace_state_dict(sd: dict[str, torch.Tensor], asd: dict[str, torch.Tensor], metadata: dict, guess, path: os.PathLike):
    vae_key_prefix = guess.vae_key_prefix[0]
    text_encoder_key_prefix = guess.text_encoder_key_prefix[0]

    if str(path).lower().endswith(".gguf"):
        from backend.loader_gguf import gguf_remapping

        asd = gguf_remapping(asd, metadata)

    from backend.nn.anima_diffusers import convert_diffusers_wan_vae, is_diffusers_anima_text_conditioner, is_diffusers_wan_vae
    from backend.nn.anima_qwen35 import is_qwen35_4b_state_dict, qwen35_4b_needed_key
    from backend.nn.llm.mistral3_small import is_mistral3_small_state_dict, normalize_mistral3_small_key
    from backend.nn.qwen21_diffusers import convert_diffusers_qwen21_vae, is_diffusers_qwen21_vae

    #   flux 2
    if "decoder.post_quant_conv.weight" in asd:
        asd = state_dict_prefix_replace(asd, {"decoder.post_quant_conv.": "post_quant_conv.", "encoder.quant_conv.": "quant_conv."})

    #   diffusers Qwen-Image-2.1 4ch RGBA VAE (e.g. Qwen/Qwen-Image-2.1/vae)
    if is_diffusers_qwen21_vae(asd):
        asd = convert_diffusers_qwen21_vae(asd)
    #   diffusers Wan / QwenImage 3D VAE (e.g. circlestone-labs/Anima-Base-v1.0-Diffusers/vae)
    elif is_diffusers_wan_vae(asd):
        asd = convert_diffusers_wan_vae(asd)

    #   diffusers 2D VAE format
    if "decoder.up_blocks.0.resnets.0.norm1.weight" in asd:
        from modules_forge.packages.huggingface_guess.diffusers_convert import (
            convert_vae_state_dict,
        )

        asd = convert_vae_state_dict(asd)

    #   Anima-3.8B's v1 progressive adapter (Remi): the quality anchor of the DiT's connector
    from backend.nn.anima_connector import progressive_adapter_keys

    if (adapter := progressive_adapter_keys(asd, metadata)) is not None:
        unet_prefix = guess.unet_key_prefix[0]
        if any(k.startswith(f"{unet_prefix}anima_v2_connector.") for k in sd):
            logger.warning(f"{os.path.basename(os.fspath(path))} (the Anima-3.8B v1 adapter) is ignored: this checkpoint bundles its own Semantic Connector v2")
            return sd
        depth = len({k[len(unet_prefix) :].split(".")[1] for k in sd if k.startswith(f"{unet_prefix}blocks.")})
        if depth != 52:
            logger.warning(f"{os.path.basename(os.fspath(path))} was trained with the 52-block Anima-3.8B (v1), not this {depth}-block model")
        sd.update({f"{unet_prefix}{k}": v for k, v in adapter.items()})
        return sd

    #   diffusers Anima text_conditioner (LLMAdapter standalone file)
    if is_diffusers_anima_text_conditioner(asd):
        unet_prefix = guess.unet_key_prefix[0]
        for k, v in asd.items():
            target = k if k.startswith("llm_adapter.") else f"llm_adapter.{k}"
            sd[f"{unet_prefix}{target}"] = v
        return sd

    #   sd / sdxl / wan                  # wan
    if "decoder.conv_in.weight" in asd or "decoder.middle.0.residual.0.gamma" in asd:
        keys_to_delete = [k for k in sd if k.startswith(vae_key_prefix)]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            sd[vae_key_prefix + k] = v

    ##  identify model type
    flux_test_key = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.scale"
    flux_test_key_weight = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.weight"
    svdq_test_key = "model.diffusion_model.single_transformer_blocks.0.mlp_fc1.qweight"
    legacy_test_key = "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight"

    model_type = "-"
    if legacy_test_key in sd:
        match sd[legacy_test_key].shape[1]:
            case 768:
                model_type = "sd1"
            case 1280:
                model_type = "xlrf"  # sdxl refiner model
            case 2048:
                model_type = "sdxl"
    elif flux_test_key in sd or flux_test_key_weight in sd or svdq_test_key in sd:
        model_type = "flux"
    elif "model.diffusion_model.joint_blocks.0.context_block.attn.qkv.weight" in sd:
        model_type = "sd3"  # Remi: Stable Diffusion 3 / 3.5

    ##  prefixes used by various model types for CLIP-L
    prefix_L = {
        "-": None,
        "sd1": "cond_stage_model.transformer.",
        "xlrf": None,
        "sdxl": "conditioner.embedders.0.transformer.",
        "flux": "text_encoders.clip_l.transformer.",
        "sd3": "text_encoders.clip_l.transformer.",
    }
    ##  prefixes used by various model types for CLIP-G
    prefix_G = {
        "-": None,
        "sd1": None,
        "xlrf": "conditioner.embedders.0.model.transformer.",
        "sdxl": "conditioner.embedders.1.model.transformer.",
        "flux": None,
        "sd3": "text_encoders.clip_g.transformer.",
    }

    ##  VAE format 0 (extracted from model, could be sd1/sdxl)
    if "first_stage_model.decoder.conv_in.weight" in asd:
        if model_type in ("sd1", "xlrf", "sdxl"):
            assert asd["first_stage_model.decoder.conv_in.weight"].shape[1] == 4
            for k, v in asd.items():
                sd[k] = v
        elif model_type == "sd3" and asd["first_stage_model.decoder.conv_in.weight"].shape[1] == 16:
            for k, v in asd.items():
                if k.startswith("first_stage_model."):
                    sd[k] = v

    ##  CLIP-G
    CLIP_G = {"conditioner.embedders.1.model.transformer.resblocks.0.ln_1.bias": "conditioner.embedders.1.model.transformer.", "text_encoders.clip_g.transformer.text_model.encoder.layers.0.layer_norm1.bias": "text_encoders.clip_g.transformer.", "text_model.encoder.layers.0.layer_norm1.bias": "", "transformer.resblocks.0.ln_1.bias": "transformer."}  #   key to identify source model                                                old_prefix
    for CLIP_key in CLIP_G.keys():
        if CLIP_key in asd and asd[CLIP_key].shape[0] == 1280:
            new_prefix = prefix_G[model_type]
            old_prefix = CLIP_G[CLIP_key]

            if new_prefix is not None:
                if model_type == "sd3":  # Remi: SD3 keeps CLIP-G in the transformers layout
                    if "resblocks" in CLIP_key:
                        raise ValueError("Stable Diffusion 3 needs CLIP-G in the transformers layout (text_model.*), not OpenCLIP's resblocks")
                    for k, v in asd.items():
                        if k.startswith(old_prefix):
                            sd[new_prefix + k[len(old_prefix) :]] = v
                elif "resblocks" not in CLIP_key:  # need to convert

                    def convert_transformers(statedict, prefix_from, prefix_to, number):
                        keys_to_replace = {
                            "{}text_model.embeddings.position_embedding.weight": "{}positional_embedding",
                            "{}text_model.embeddings.token_embedding.weight": "{}token_embedding.weight",
                            "{}text_model.final_layer_norm.weight": "{}ln_final.weight",
                            "{}text_model.final_layer_norm.bias": "{}ln_final.bias",
                            "text_projection.weight": "{}text_projection",
                        }
                        resblock_to_replace = {
                            "layer_norm1": "ln_1",
                            "layer_norm2": "ln_2",
                            "mlp.fc1": "mlp.c_fc",
                            "mlp.fc2": "mlp.c_proj",
                            "self_attn.out_proj": "attn.out_proj",
                        }

                        for x in keys_to_replace:  #   remove trailing 'transformer.' from new prefix
                            k = x.format(prefix_from)
                            statedict[keys_to_replace[x].format(prefix_to[:-12])] = statedict.pop(k)

                        for resblock in range(number):
                            for y in ["weight", "bias"]:
                                for x in resblock_to_replace:
                                    k = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, x, y)
                                    k_to = "{}resblocks.{}.{}.{}".format(prefix_to, resblock, resblock_to_replace[x], y)
                                    statedict[k_to] = statedict.pop(k)

                                k_from = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, "self_attn.q_proj", y)
                                weightsQ = statedict.pop(k_from)
                                k_from = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, "self_attn.k_proj", y)
                                weightsK = statedict.pop(k_from)
                                k_from = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, "self_attn.v_proj", y)
                                weightsV = statedict.pop(k_from)

                                k_to = "{}resblocks.{}.attn.in_proj_{}".format(prefix_to, resblock, y)

                                statedict[k_to] = torch.cat((weightsQ, weightsK, weightsV))
                        return statedict

                    asd = convert_transformers(asd, old_prefix, new_prefix, 32)
                    for k, v in asd.items():
                        sd[k] = v

                elif old_prefix == "":
                    for k, v in asd.items():
                        new_k = new_prefix + k
                        sd[new_k] = v
                else:
                    for k, v in asd.items():
                        new_k = k.replace(old_prefix, new_prefix)
                        sd[new_k] = v

    ##  CLIP-L
    CLIP_L = {"cond_stage_model.transformer.text_model.encoder.layers.0.layer_norm1.bias": "cond_stage_model.transformer.", "conditioner.embedders.0.transformer.text_model.encoder.layers.0.layer_norm1.bias": "conditioner.embedders.0.transformer.", "text_encoders.clip_l.transformer.text_model.encoder.layers.0.layer_norm1.bias": "text_encoders.clip_l.transformer.", "text_model.encoder.layers.0.layer_norm1.bias": "", "transformer.resblocks.0.ln_1.bias": "transformer."}  #   key to identify source model                                                    old_prefix

    for CLIP_key in CLIP_L.keys():
        if CLIP_key in asd and asd[CLIP_key].shape[0] == 768:
            new_prefix = prefix_L[model_type]
            old_prefix = CLIP_L[CLIP_key]

            if new_prefix is not None:
                if "resblocks" in CLIP_key:  # need to convert

                    def transformers_convert(statedict, prefix_from, prefix_to, number):
                        keys_to_replace = {
                            "positional_embedding": "{}text_model.embeddings.position_embedding.weight",
                            "token_embedding.weight": "{}text_model.embeddings.token_embedding.weight",
                            "ln_final.weight": "{}text_model.final_layer_norm.weight",
                            "ln_final.bias": "{}text_model.final_layer_norm.bias",
                            "text_projection": "text_projection.weight",
                        }
                        resblock_to_replace = {
                            "ln_1": "layer_norm1",
                            "ln_2": "layer_norm2",
                            "mlp.c_fc": "mlp.fc1",
                            "mlp.c_proj": "mlp.fc2",
                            "attn.out_proj": "self_attn.out_proj",
                        }

                        for k in keys_to_replace:
                            statedict[keys_to_replace[k].format(prefix_to)] = statedict.pop(k)

                        for resblock in range(number):
                            for y in ["weight", "bias"]:
                                for x in resblock_to_replace:
                                    k = "{}resblocks.{}.{}.{}".format(prefix_from, resblock, x, y)
                                    k_to = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_to, resblock, resblock_to_replace[x], y)
                                    statedict[k_to] = statedict.pop(k)

                                k_from = "{}resblocks.{}.attn.in_proj_{}".format(prefix_from, resblock, y)
                                weights = statedict.pop(k_from)
                                shape_from = weights.shape[0] // 3
                                for x in range(3):
                                    p = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
                                    k_to = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_to, resblock, p[x], y)
                                    statedict[k_to] = weights[shape_from * x : shape_from * (x + 1)]
                        return statedict

                    asd = transformers_convert(asd, old_prefix, new_prefix, 12)
                    for k, v in asd.items():
                        sd[k] = v

                elif old_prefix == "":
                    for k, v in asd.items():
                        new_k = new_prefix + k
                        sd[new_k] = v
                else:
                    for k, v in asd.items():
                        new_k = k.replace(old_prefix, new_prefix)
                        sd[new_k] = v

    if "encoder.block.0.layer.0.SelfAttention.k.weight" in asd:
        _key = "umt5xxl" if asd["shared.weight"].size(0) == 256384 else "t5xxl"
        keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}{_key}.")]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            if k == "spiece_model":
                continue
            sd[f"{text_encoder_key_prefix}{_key}.transformer.{k}"] = v

    elif "encoder.block.0.layer.0.SelfAttention.k.qweight" in asd:
        keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}t5xxl.")]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}t5xxl.transformer.{k}"] = True
        sd[f"{text_encoder_key_prefix}t5xxl.transformer.filename"] = str(path)

    is_qwen35_9b = False
    is_qwen3vl = False
    if is_qwen35_4b_state_dict(asd):
        # Remi: Anima-3.8B's Qwen3.5 4B (release safetensors, HF Qwen/Qwen3.5-4B, or GGUF)
        keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}qwen35_4b.")]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            if qwen35_4b_needed_key(k):
                sd[f"{text_encoder_key_prefix}qwen35_4b.transformer.{k}"] = v

    elif any(f"{prefix}layers.0.linear_attn.A_log" in asd and f"{prefix}layers.0.input_layernorm.weight" in asd for prefix in ("model.language_model.", "language_model.")):
        # Qwen3.5-9B (Comfy-Org/HF "model.language_model.*" or OpenMOSS/Unsloth "language_model.*")
        from backend.nn.moss_diffusers import normalize_qwen35_9b_key

        prefix = "model.language_model." if "model.language_model.layers.0.input_layernorm.weight" in asd else "language_model."
        weight = asd[f"{prefix}layers.0.input_layernorm.weight"]
        assert weight.shape[0] == 4096
        is_qwen35_9b = True
        keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}qwen35_9b.")]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}qwen35_9b.transformer.{normalize_qwen35_9b_key(k)}"] = v

    elif "model.layers.0.post_feedforward_layernorm.weight" in asd:
        assert "model.layers.0.self_attn.q_norm.weight" not in asd
        for k, v in asd.items():
            if k == "spiece_model":
                continue
            sd[f"{text_encoder_key_prefix}gemma2_2b.{k}"] = v

    elif "model.visual.deepstack_merger_list.0.norm.weight" in asd or "visual.deepstack_merger_list.0.norm.weight" in asd:
        # Qwen3-VL 4B/8B (Comfy-Org/HF "model.language_model.*" + "model.visual.*" or official Krea-2/Unsloth "language_model.*" + "visual.*")
        from backend.nn.krea_diffusers import normalize_qwen3vl_key

        merger_w = asd.get("model.visual.merger.linear_fc2.weight", asd.get("visual.merger.linear_fc2.weight"))
        size: int = 4 if merger_w is not None and merger_w.shape[0] == 2560 else 8
        is_qwen3vl = True
        keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}qwen3vl_{size}b.")]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}qwen3vl_{size}b.transformer.{normalize_qwen3vl_key(k)}"] = v

    elif "model.layers.0.self_attn.k_proj.bias" in asd:
        weight = asd["model.layers.0.self_attn.k_proj.bias"]
        assert weight.shape[0] == 512
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}qwen25_7b.{k}"] = v

    elif "model.layers.0.post_attention_layernorm.weight" in asd and "model.layers.0.self_attn.q_norm.weight" in asd:
        weight: torch.Tensor = asd["model.layers.0.post_attention_layernorm.weight"]
        size: str = "06b" if weight.shape[0] == 1024 else ("4b" if weight.shape[0] == 2560 else "8b")
        keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}qwen3_{size}.")]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}qwen3_{size}.transformer.{k}"] = v

    elif "layers.0.post_attention_layernorm.weight" in asd and "layers.0.self_attn.q_norm.weight" in asd and "layers.0.linear_attn.A_log" not in asd:
        # Diffusers Qwen3 text_encoder (e.g. Anima-Base-v1.0-Diffusers/text_encoder/model.safetensors: no "model." prefix)
        weight: torch.Tensor = asd["layers.0.post_attention_layernorm.weight"]
        size: str = "06b" if weight.shape[0] == 1024 else ("4b" if weight.shape[0] == 2560 else "8b")
        keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}qwen3_{size}.")]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            target = k if k.startswith(("model.", "lm_head.")) else f"model.{k}"
            sd[f"{text_encoder_key_prefix}qwen3_{size}.transformer.{target}"] = v

    elif is_mistral3_small_state_dict(asd):
        # Remi: FLUX.2 [dev]'s Mistral Small 3.x (Comfy-Org repacks, Diffusers / HF layouts); only layers 0..29 are read
        keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}mistral3_24b.")]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            if (norm_k := normalize_mistral3_small_key(k)) is not None:
                sd[f"{text_encoder_key_prefix}mistral3_24b.transformer.{norm_k}"] = v

    elif guess.huggingface_repo == "briaai/FIBO" and any(k.endswith("layers.0.post_attention_layernorm.weight") for k in asd):
        # Remi: Bria FIBO's SmolLM3-3B (a transformers / Diffusers text_encoder, "model." prefixed or bare)
        keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}smollm3_3b.")]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            target = k if k.startswith(("model.", "lm_head.")) else f"model.{k}"
            sd[f"{text_encoder_key_prefix}smollm3_3b.transformer.{target}"] = v

    elif "model.layers.0.post_attention_layernorm.weight" in asd:
        weight: torch.Tensor = asd["model.layers.0.post_attention_layernorm.weight"]
        assert weight.shape[0] == 3072

        for k, v in asd.items():
            if not k.startswith("model"):
                continue
            sd[f"{text_encoder_key_prefix}ministral3_3b.transformer.{k}"] = v

    if not is_qwen35_9b and not is_qwen3vl and "visual.merger.linear_fc2.weight" in asd:
        for k, v in asd.items():
            if k.startswith("visual."):
                sd[f"{text_encoder_key_prefix}qwen35_9b.transformer.model.{k}"] = v
    elif not is_qwen35_9b and not is_qwen3vl and "visual.blocks.0.attn.proj.weight" in asd:
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}qwen25_7b.{k}"] = v

    return sd


def preprocess_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not any(k.startswith(("model.diffusion_model.", "net.")) for k in sd.keys()):
        sd = {f"model.diffusion_model.{k}": v for k, v in sd.items()}

    return sd


def process_anima(dit: dict[str, torch.Tensor], enc: dict[str, torch.Tensor], keep_in_dit: bool = False):
    # move LLMAdapter from transformer to text_encoder
    # (Remi: copy it with ``keep_in_dit``: Anima-3.8B's connector runs it at every step)

    keys = list(dit.keys())
    for k in keys:
        if k.startswith("llm_adapter"):
            value = dit[k] if keep_in_dit else dit.pop(k)
            # A GGUF DiT quantizes the adapter too; dequantize it (it is small)
            # so the text encoder is not switched to GGUF ops just for it.
            if hasattr(value, "dequantize_as_pytorch_parameter"):
                if keep_in_dit:
                    # Baking rewrites a GGUF tensor in place (its scales in the computation
                    # dtype of the moment): the DiT's copy must stay as stored
                    value = value.copy_with_data(value.data.clone())
                value = value.dequantize_as_pytorch_parameter()
            enc[k] = value


def from_own_config(cls, config: dict):
    """``cls.from_config`` without the config's ``_class_name``: for a name other than ``cls`` diffusers
    looks the class up in ``diffusers``, which imports its module, here inside ``using_forge_operations``.
    That module's ``nn.Conv3d`` subclasses (diffusers' ``WanCausalConv3d``) were then defined on Forge's
    Conv3d, which skips weight initialisation: every later diffusers Wan VAE had uninitialised weights."""
    return cls.from_config({k: v for k, v in config.items() if k != "_class_name"})


def refuse_anima_without_adapter(enc: dict[str, torch.Tensor], path) -> None:
    """Anima's DiT is Cosmos-Predict2's, so a DiT file without the LLM adapter (in it or in a selected
    module) is either Cosmos-Predict2 itself (ROADMAP.md) or an Anima DiT saved apart from its adapter;
    without it the text encoder's adapter would run uninitialized."""
    if not any(k.startswith("llm_adapter") for k in enc):
        raise UnsupportedModelError(
            f"{os.path.basename(os.path.normpath(os.fspath(path)))}: no Anima LLM adapter in this DiT or the selected modules. "
            "Cosmos-Predict2 checkpoints are not supported yet (see ROADMAP.md); for an Anima DiT saved without its adapter, "
            "also select its LLM adapter (text_conditioner) file"
        )


def process_pid(state_dict: dict[str, torch.Tensor]):
    pixel_dim = next(v for k, v in state_dict.items() if k.endswith("pixel_embedder.proj.weight")).shape[0]
    marker = ".adaLN_modulation.0."

    out = {}
    for k, v in state_dict.items():
        if k.startswith("_repa_projector") or k.startswith("net_ema."):
            continue
        if k.startswith("core."):
            k = k[len("core.") :]
        elif k.startswith("net."):
            k = k[len("net.") :]
        if "pixel_blocks." in k and marker in k:
            p2 = v.shape[0] // (6 * pixel_dim)
            trail = v.shape[1:]
            vv = v.view(p2, 6, pixel_dim, *trail)
            base, suffix = k.split(marker)
            out[f"{base}.adaLN_modulation_msa.{suffix}"] = vv[:, 0:3].reshape(3 * p2 * pixel_dim, *trail).contiguous()
            out[f"{base}.adaLN_modulation_mlp.{suffix}"] = vv[:, 3:6].reshape(3 * p2 * pixel_dim, *trail).contiguous()
        else:
            out[k] = v

    state_dict.clear()
    state_dict.update(out)


class UnsupportedModelError(UnusableModel):
    """A checkpoint this WebUI recognises but cannot run: said plainly, instead of a
    KeyError from whichever converter the keys happen to resemble. A ValueError
    (UnusableModel's base): every route answers it 422 with this message."""


_UNSUPPORTED_LAYOUTS: tuple[tuple[str, str], ...] = ()  # (key suffix, family name) of recognised layouts no loader runs


def _tensor_dim(tensor, axis: int) -> int | None:
    shape = getattr(tensor, "shape", None)  # a GGUF ParameterGGUF reports its logical shape
    try:
        return int(shape[axis])
    except (TypeError, IndexError, ValueError):
        return None


def _unsupported_wan_variant(sd) -> str | None:
    """The Wan variants the Wan 2.1 / 2.2 detection would read as plain text- or image-to-video
    (ROADMAP.md): VACE and Fun Camera by their extra blocks, the 5B family by its 48-channel
    latent, Fun Control by an input that is neither text- (16) nor image-to-video (36); Animate,
    S2V and Wan-Dancer by their pose / face, audio and music encoders."""
    prefix = next((key[: -len("head.modulation")] for key in sd if key.endswith("head.modulation")), None)
    if prefix is None:
        return None
    if any(key.startswith(prefix + "vace_") for key in sd):
        return "Wan VACE"
    if any(key.startswith(prefix + "control_adapter.") for key in sd):
        return "Wan Fun Camera"
    for marker, name in (("pose_patch_embedding.", "Wan Animate"), ("audio_injector.", "Wan S2V"), ("music_injector.", "Wan-Dancer")):
        if any(key.startswith(prefix + marker) for key in sd):
            return name
    head = _tensor_dim(sd.get(prefix + "head.head.weight"), 0)
    if head is not None and head // 4 == 48:
        return "Wan 2.2 TI2V-5B"
    in_dim = _tensor_dim(sd.get(prefix + "patch_embedding.weight"), 1)
    if in_dim is not None and in_dim not in (16, 36):
        return "Wan Fun Control"
    return None


_FLUX_STYLE_TEXT_WIDTHS = {3584: "LongCat-Image", 2048: "Ovis-Image"}  # txt_in input width: Qwen2.5-VL-7B, Ovis 2.5


def _unsupported_flux_variant(sd) -> str | None:
    """FLUX.1-layout DiTs with another text encoder than T5-XXL (ROADMAP.md), told by the width of
    `txt_in`: the detection reads them as FLUX.1 and pairs them with CLIP-L + T5. FLUX.2 and Chroma
    have keys of their own; Chroma1-Radiance (pixel space) would be read as Chroma."""
    prefix = next((key[: -len("double_blocks.0.img_attn.qkv.weight")] for key in sd if key.endswith("double_blocks.0.img_attn.qkv.weight")), None)
    if prefix is None or prefix + "double_stream_modulation_img.lin.weight" in sd:
        return None
    if any(key.startswith(prefix + "nerf_") for key in sd):
        return "Chroma1-Radiance"  # Chroma's blocks on pixels: nerf_* decoder in place of img_in
    if any(key.startswith(prefix + "distilled_guidance_layer") for key in sd):
        return None
    # only the known widths: a quantized txt_in (NF4, packed) reports another width for FLUX.1 itself
    return _FLUX_STYLE_TEXT_WIDTHS.get(_tensor_dim(sd.get(prefix + "txt_in.weight"), 1))


def _layout_prefix(sd, suffix: str) -> str | None:
    """The key prefix under which ``suffix`` is a whole key path (``model.diffusion_model.``, ``net.`` or none)."""
    return next((key[: -len(suffix)] for key in sd if key == suffix or key.endswith("." + suffix)), None)


_QWEN_IMAGE_STYLE_TEXT_WIDTHS = {2560: "Mage-Flow"}  # txt_norm width: Qwen3-VL-4B (Qwen-Image's Qwen2.5-VL-7B: 3584)


def _unsupported_qwen_image_variant(sd) -> str | None:
    """Qwen-Image-layout DiTs the detection reads as Qwen-Image (ROADMAP.md): Qwen-Image-Layered by its
    extra timestep embedding, Mage-Flow by the width of its text input (the 1-D ``txt_norm``, never packed)."""
    prefix = _layout_prefix(sd, "txt_norm.weight")
    if prefix is None or prefix + "img_in.weight" not in sd or any(key.startswith(prefix + "double_blocks.") for key in sd):
        return None
    if prefix + "time_text_embed.addition_t_embedding.weight" in sd:
        return "Qwen-Image-Layered"
    return _QWEN_IMAGE_STYLE_TEXT_WIDTHS.get(_tensor_dim(sd.get(prefix + "txt_norm.weight"), 0))


def _unsupported_lumina_variant(sd) -> str | None:
    """NewBie-Image: the Lumina 2 DiT the detection reads as Neta Lumina, plus a pooled Jina CLIP projection (ROADMAP.md)."""
    prefix = _layout_prefix(sd, "cap_embedder.1.weight")
    return "NewBie-Image" if prefix is not None and any(key.startswith(prefix + "clip_text_pooled_proj.") for key in sd) else None


def _unsupported_cosmos_variant(sd) -> str | None:
    """Cosmos-Predict2 files the Anima detection stopped on with a bare assertion, by their patch embedding
    (Anima: 2048 wide, 68 inputs): the 14B (5120 wide) and Video2World (72 inputs: a conditioning channel).
    The 2B Text2Image is refused later for its missing LLM adapter (refuse_anima_without_adapter)."""
    prefix = _layout_prefix(sd, "blocks.0.mlp.layer1.weight")
    if prefix is None or any(key.startswith(prefix + "llm_adapter.") for key in sd):
        return None
    x_embedder = sd.get(prefix + "x_embedder.proj.1.weight")
    return "Cosmos-Predict2" if _tensor_dim(x_embedder, 0) == 5120 or _tensor_dim(x_embedder, 1) == 72 else None


def _unsupported_zimage_variant(sd) -> str | None:
    """Ming-Image 0.1 / 0.2 Design: Z-Image's DiT (3840 wide) without its ``cap_pad_token`` and ``x_pad_token`` (it pads
    with masked zeros, ``alignment_padding_mode: zero_masked``). Checked on the Hub, 2026-12: every Z-Image DiT carries
    both tokens (Tongyi-MAI's, Comfy-Org's bf16 / int8 / nvfp4, Nunchaku SVDQ, GGUF, fp8 and fine-tunes); inclusionAI's
    and Comfy-Org's Ming Design files carry neither. Ming's Layer DiT keeps both, so only its metadata tells it."""
    prefix = _layout_prefix(sd, "cap_embedder.1.weight")
    if prefix is None or _tensor_dim(sd[prefix + "cap_embedder.1.weight"], 0) != 3840:
        return None
    return None if prefix + "cap_pad_token" in sd or prefix + "x_pad_token" in sd else "Ming-Image"


# value of ComfyUI's `config` metadata ({"transformer": {"image_model" / "model_type": ...}}) -> model
_UNSUPPORTED_CONFIG_MARKERS = {"ming_image": "Ming-Image", "animate2": "Wan Animate 2"}


def _unsupported_marked_model(metadata) -> str | None:
    """Models whose weights match a family Remi runs key for key (Ming-Image: a Z-Image DiT in the Diffusers
    layout; Wan Animate 2: Wan 2.1 I2V 14B), told by what the file says it is: ComfyUI's ``config``
    metadata or a GGUF's ``general.name``. A copy saved without either still loads as that family."""
    if not isinstance(metadata, dict):
        return None
    import json

    try:
        config = json.loads(metadata.get("config") or "{}")
    except (TypeError, ValueError):
        config = {}
    transformer = config.get("transformer") if isinstance(config, dict) else None
    if isinstance(transformer, dict):
        for key in ("image_model", "model_type"):
            if (name := _UNSUPPORTED_CONFIG_MARKERS.get(str(transformer.get(key)))) is not None:
                return name
    return "Ming-Image" if re.search(r"(?<![a-z0-9])ming[-_ ]?image", str(metadata.get("general.name") or ""), re.IGNORECASE) else None


# (key path, model): layouts no detection matches (they failed with "Failed to recognize model..."), named
# instead (ROADMAP.md); drop a row when its model is supported. A row goes before any whose key it shares (Boogu-Image
# extends OmniGen2's keys; LTX-2 and Sana have PixArt's adaln_single).
_UNRECOGNISED_LAYOUTS: tuple[tuple[str, str], ...] = (
    ("p_embedder.pooled_embedder.linear_1.weight", "HiDream-I1 / HiDream-E1"),
    ("llm_cond_proj.weight", "Ideogram 4"),
    ("adaln_t_table", "MiniMax-H3"),
    ("double_stream_layers.0.img_attn_norm.weight", "Boogu-Image"),
    ("ref_image_patch_embedder.weight", "OmniGen2"),
    ("txt_in.input_embedder.weight", "HunyuanImage 2.1 / HunyuanVideo"),
    ("pooled_text_embeddings.in_layer.weight", "Kandinsky 5"),
    ("audio_adaln_single.linear.weight", "LTX-2"),
    ("caption_norm.weight", "Sana"),
    ("adaln_single.linear.weight", "PixArt-Sigma"),
    ("cond_seq_linear.weight", "AuraFlow"),
    ("redux_down.weight", "FLUX.1 Redux"),
)


def _unrecognised_layout(sd) -> str | None:
    return next((name for suffix, name in _UNRECOGNISED_LAYOUTS if _layout_prefix(sd, suffix) is not None), None)


def refuse_unsupported_layouts(sd, path, metadata=None) -> None:
    for suffix, name in _UNSUPPORTED_LAYOUTS:
        if any(key == suffix or key.endswith("." + suffix) for key in sd):
            raise UnsupportedModelError(f"{os.path.basename(os.fspath(path))}: {name} checkpoints are not supported yet")
    name = (
        _unsupported_wan_variant(sd)
        or _unsupported_flux_variant(sd)
        or _unsupported_qwen_image_variant(sd)
        or _unsupported_lumina_variant(sd)
        or _unsupported_cosmos_variant(sd)
        or _unsupported_zimage_variant(sd)
        or _unsupported_marked_model(metadata)
        or _unrecognised_layout(sd)
    )
    if name is not None:
        raise UnsupportedModelError(f"{os.path.basename(os.fspath(path))}: {name} checkpoints are not supported yet (see ROADMAP.md)")
    refuse_broken_anima_gguf(sd, path)


def refuse_broken_anima_gguf(sd, path) -> None:
    """An Anima GGUF whose quantized tensors are twice as wide as the model (vanes430's
    Anima-2.9B GGUFs: the converter quantized the bf16 bytes as numbers) holds no usable
    weights; say so instead of a size mismatch in the text encoder."""
    embed = next((key for key in sd if key == "llm_adapter.embed.weight" or key.endswith(".llm_adapter.embed.weight")), None)
    if embed is None or getattr(sd[embed], "gguf_cls", None) is None:
        return
    norm = sd.get(embed.removesuffix("embed.weight") + "norm.weight")
    if norm is not None and len(norm.shape) == 1 and len(sd[embed].shape) == 2 and sd[embed].shape[1] == 2 * norm.shape[0]:
        raise UnsupportedModelError(
            f"{os.path.basename(os.fspath(path))}: a broken GGUF conversion (every quantized tensor is twice as wide as the model: the bf16 bytes were quantized as numbers); use another GGUF of this model or its safetensors"
        )


def nunchaku_install_hint() -> str:
    """What gets nunchaku installed for this PyTorch: "relaunch with --nunchaku" unless the launcher
    has no wheel for it (a cu126 PyTorch, where --nunchaku skips pip and a forced cu13.0 wheel
    cannot import), when it is the launcher's own explanation of what to change."""
    import sys

    try:
        from modules.launch_utils import _torch_version, nunchaku_wheel_problem, nvidia_driver_major

        version, cuda = _torch_version()
        problem = nunchaku_wheel_problem(cuda, version.rsplit(".", 1)[0], f"cp{sys.version_info.major}{sys.version_info.minor}", nvidia_driver_major())
    except Exception:  # noqa: BLE001 - the hint must never hide the refusal itself
        problem = None
    return problem or "relaunch with --nunchaku"


def refuse_unusable_svdq(path, metadata: dict | None, *, flux_engine: bool = False) -> None:
    """An SVDQuant (Nunchaku) checkpoint this install or GPU cannot run, said before any kernel does:
    without the package the loader failed on ``None.from_pretrained`` / ``No module named 'nunchaku'``,
    and an FP4 file on a GPU without FP4 kernels (anything but RTX 50, sm_120) left a sticky
    ``CUDA error: unspecified launch failure`` that broke every later job until a restart."""
    name = os.path.basename(os.fspath(path))
    try:
        from nunchaku.utils import get_precision
    except Exception as e:  # noqa: BLE001 - ImportError, or the extension failing to load
        raise UnsupportedModelError(f"{name}: SVDQuant (Nunchaku) checkpoints need the nunchaku package ({type(e).__name__}: {e}); {nunchaku_install_hint()}") from None
    if not torch.cuda.is_available():
        raise UnsupportedModelError(f"{name}: SVDQuant (Nunchaku) checkpoints need an NVIDIA GPU")
    import json

    try:
        config = json.loads((metadata or {}).get("quantization_config") or "{}")
    except ValueError:
        config = {}
    dtype = str(((config.get("weight") or {}) if isinstance(config, dict) else {}).get("dtype") or "")
    # Nunchaku ships FP4 kernels for sm_120 / sm_121 only (get_precision() says "fp4" there)
    if "fp4" in dtype and get_precision() != "fp4":
        raise UnsupportedModelError(f"{name}: an SVDQuant FP4 checkpoint cannot run on this GPU ({torch.cuda.get_device_name()}): FP4 files need an RTX 50-series GPU; use the INT4 file (svdq-int4_...)")
    # Nunchaku's C++ Flux engine refuses INT4 on sm_120 / sm_121 ("Please use "fp4" quantization for
    # Blackwell GPUs"), which reached the user as an internal server error; Z-Image / Qwen-Image INT4 run there
    if flux_engine and dtype == "int4" and get_precision() == "fp4":
        raise UnsupportedModelError(f"{name}: an SVDQuant INT4 Flux checkpoint cannot run on this GPU ({torch.cuda.get_device_name()}): Nunchaku's Flux engine needs the FP4 file (svdq-fp4_...) on RTX 50-series GPUs")


def refuse_unsupported_diffusers_dir(path) -> None:
    """A Diffusers folder no loader claimed: name its pipeline instead of failing to open a directory."""
    import json

    name = os.path.basename(os.path.normpath(os.fspath(path)))
    try:  # inclusionAI's Ming-Image folders: no model_index.json, a DiffusionTransformer with Ming's own padding
        with open(os.path.join(os.fspath(path), "transformer", "config.json"), "r", encoding="utf-8") as stream:
            transformer = json.load(stream) or {}
    except (OSError, ValueError):
        transformer = {}
    if isinstance(transformer, dict) and "alignment_padding_mode" in transformer:
        raise UnsupportedModelError(f"{name}: Ming-Image checkpoints are not supported yet (see ROADMAP.md)")
    index = os.path.join(os.fspath(path), "model_index.json")
    if not os.path.isfile(index):
        return

    with open(index, "r", encoding="utf-8") as stream:
        pipeline = (json.load(stream) or {}).get("_class_name") or "unknown"
    raise UnsupportedModelError(f"{name}: Diffusers pipeline {pipeline} is not supported")


def _load_unet(path: os.PathLike):
    import huggingface_guess

    sd, metadata = load_torch_file(path, return_metadata=True)
    refuse_unsupported_layouts(sd, path, metadata)
    sd, metadata = convert_quantization(sd, metadata)
    sd = preprocess_state_dict(sd)
    guess = huggingface_guess.guess(sd)

    return sd, metadata, guess


def _load_diffuser(path: os.PathLike):
    import huggingface_guess

    sd, metadata = load_torch_file(path, return_metadata=True)
    refuse_unsupported_layouts(sd, path, metadata)
    sd, metadata = convert_quantization(sd, metadata)
    if (sd := convert_diffusers_mmdit(sd, "")) is None:
        raise ModuleNotFoundError("Failed to recognize model...")
    # Standalone Anima Diffusers transformer file inside a Diffusers repo: pick up sibling text_conditioner.
    if "blocks.0.mlp.layer1.weight" in sd and not any(k.startswith("llm_adapter.") for k in sd):
        sibling = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(os.fspath(path)))), "text_conditioner")
        if os.path.isdir(sibling):
            from backend.nn.anima_diffusers import _load_component_sd

            cond_sd, _ = _load_component_sd(sibling)
            for k, v in cond_sd.items():
                sd[k if k.startswith("llm_adapter.") else f"llm_adapter.{k}"] = v
    sd = preprocess_state_dict(sd)
    guess = huggingface_guess.guess(sd)

    return sd, metadata, guess


def _load_diffusers_dir(path: os.PathLike):
    import huggingface_guess

    from backend.nn.dit_registry import load_diffusers_checkpoint_dir

    sd, metadata = load_diffusers_checkpoint_dir(path)
    refuse_unsupported_layouts(sd, os.path.normpath(os.fspath(path)), metadata)  # a folder of a refused model with a supported one's keys
    sd, metadata = convert_quantization(sd, metadata)
    guess = huggingface_guess.guess(sd)
    if metadata and metadata.get("qwen21_dynamic_shifting") == "false":
        guess.sampling_settings = dict(guess.sampling_settings)
        guess.sampling_settings["use_dynamic_shifting"] = False
    return sd, metadata, guess


def _additional_key_filter(path: os.PathLike, guess):
    """For Anima checkpoints, skip unused vision/MTP/layer-31-MLP shards when loading
    sharded HuggingFace ``Qwen/Qwen3.5-4B`` (keeps MOSS-Image's 9B vision weights intact)."""

    if "Anima" not in guess.huggingface_repo:
        return None
    from backend.nn.anima_diffusers import _read_json, find_sharded_index
    from backend.nn.anima_qwen35 import qwen35_4b_needed_key

    index_path = find_sharded_index(path)
    if index_path is None:
        return None
    index = _read_json(index_path)
    weight_map = index.get("weight_map") if index else None
    if isinstance(weight_map, dict) and any(k.endswith("layers.0.linear_attn.A_log") for k in weight_map):
        return qwen35_4b_needed_key
    return None


def split_state_dict(path: os.PathLike, additional_state_dicts: list[os.PathLike] = None):
    from backend.nn.dit_registry import is_diffusers_checkpoint_dir
    from backend.nn.model_capabilities import ensure_ext_capabilities_loaded

    ensure_ext_capabilities_loaded()

    try:
        if is_diffusers_checkpoint_dir(path):
            sd, metadata, guess = _load_diffusers_dir(path)
        elif os.path.isdir(path):
            refuse_unsupported_diffusers_dir(path)
            raise UnsupportedModelError(f"{os.path.basename(os.path.normpath(os.fspath(path)))}: not a model folder this WebUI can load")
        else:
            try:
                sd, metadata, guess = _load_unet(path)
            except ModuleNotFoundError:
                sd, metadata, guess = _load_diffuser(path)
    finally:
        memory_management.soft_empty_cache()

    if getattr(guess, "nunchaku", False):
        repo = str(getattr(guess, "huggingface_repo", "") or "")
        refuse_unusable_svdq(path, metadata, flux_engine=not ("Z-Image" in repo or "Qwen" in repo))
    if getattr(guess, "nunchaku", False) and ("Z-Image" in guess.huggingface_repo or "Qwen" in guess.huggingface_repo):
        import json

        from nunchaku.utils import get_precision_from_quantization_config

        quantization_config = json.loads(metadata["quantization_config"])
        guess.unet_config.update(
            {
                "precision": get_precision_from_quantization_config(quantization_config),
                "rank": quantization_config.get("rank", 32),
            }
        )

    mark_qwen_edit_2511_from_metadata(guess, metadata)

    if isinstance(additional_state_dicts, list):
        for asd in additional_state_dicts:
            _asd, _meta = load_torch_file(asd, return_metadata=True, key_filter=_additional_key_filter(asd, guess))
            _asd, _meta = convert_quantization(_asd, _meta)
            sd = replace_state_dict(sd, _asd, _meta, guess, asd)
            del _asd

    guess.clip_target = guess.clip_target(sd)
    if "Anima" in guess.huggingface_repo and any(k.startswith(f"{guess.text_encoder_key_prefix[0]}qwen35_4b.") for k in sd):
        guess.clip_target["qwen35_4b.transformer"] = "text_encoder_2"  # Remi: Anima-3.8B's Qwen3.5 4B
    guess.model_type = guess.model_type(sd)
    guess.ztsnr = "ztsnr" in sd

    sd = guess.process_vae_state_dict(sd)

    state_dict = {guess.unet_target: try_filter_state_dict(sd, guess.unet_key_prefix), guess.vae_target: try_filter_state_dict(sd, guess.vae_key_prefix)}

    sd = guess.process_clip_state_dict(sd)

    for k, v in guess.clip_target.items():
        state_dict[v] = try_filter_state_dict(sd, [k + "."])

    state_dict["ignore"] = sd

    if "Anima" in guess.huggingface_repo:
        from backend.nn.anima_connector import connector_config

        # Remi: Anima-3.8B (a Semantic Connector v2 bundle) keeps its LLM adapter in the DiT too
        if connector := connector_config(state_dict["transformer"], metadata=metadata):
            guess.unet_config["semantic_connector"] = connector
        process_anima(state_dict["transformer"], state_dict["text_encoder"], keep_in_dit=connector is not None)
        refuse_anima_without_adapter(state_dict["text_encoder"], path)
    if "Z-Image" in guess.huggingface_repo:  # Remi: Turbo / Base / Omni / Edit share one repo config
        from backend.nn.zimage_variant import detect_zimage_variant

        guess.zimage_variant = detect_zimage_variant(state_dict["transformer"], path=path, metadata=metadata)
        meta = metadata or {}
        guess.zimage_siglip_dirs = (meta["zimage_siglip_dir"], meta["zimage_siglip_processor_dir"]) if meta.get("zimage_siglip_dir") else None
    if guess.huggingface_repo == "briaai/FIBO":  # Remi: FIBO / Fibo-lite / Fibo-Edit share one layout
        from backend.nn.fibo1 import detect_fibo1_variant, fibo1_max_references

        guess.fibo1_variant = detect_fibo1_variant(path, metadata, state_dict["transformer"])
        guess.fibo1_max_references = fibo1_max_references(path, metadata, state_dict["transformer"])
    if guess.huggingface_repo == "stabilityai/stable-diffusion-3.5-large":  # Remi: the four SD3 releases share one config
        from backend.nn.sd3 import detect_sd3_variant

        guess.sd3_variant = detect_sd3_variant(guess.unet_config, path=path, metadata=metadata)
    if "PiD" in guess.huggingface_repo:
        process_pid(state_dict["transformer"])
        state_dict["vae"]["_dim"] = guess.unet_config["lq_latent_channels"]

    print_dict = {k: len(v) for k, v in state_dict.items()}
    logger.debug(f"StateDict Keys: {print_dict}")

    del state_dict["ignore"]

    return state_dict, guess


_FIRST_QWEN_EDIT = re.compile(r"qwen ?image ?edit(?! ?(?:\d{4}|plus))")


def is_first_qwen_image_edit(path: os.PathLike) -> bool:
    """The first Qwen-Image-Edit (``qwen_image_edit_bf16``, ``Qwen_Image_Edit-Q4_K_M.gguf``, a
    ``QwenImageEditPipeline`` folder) rather than Edit 2509 / 2511 / a merge of those (Remi)."""
    name = os.path.basename(os.path.normpath(os.fspath(path)))
    if os.path.isdir(path):
        index = os.path.join(os.fspath(path), "model_index.json")
        if os.path.isfile(index):
            import json

            with open(index, "r", encoding="utf-8") as stream:
                return (json.load(stream) or {}).get("_class_name") == "QwenImageEditPipeline"
    return bool(_FIRST_QWEN_EDIT.search(re.sub(r"[-_. ]+", " ", name.lower())))


def mark_qwen_edit_2511_from_metadata(guess, metadata) -> bool:
    """Qwen-Image-Edit-2511 saved with its diffusers config in the safetensors metadata ("zero_cond_t": true in
    "config", as Nunchaku SVDQ files carry it): references at timestep 0 whatever the file is called (Remi)."""
    import json

    from backend.nn.qwen import TIMESTEP_ZERO

    if getattr(guess, "huggingface_repo", None) != "Qwen/Qwen-Image" or not isinstance(metadata, dict):
        return False
    for key in ("config", "quantization_config"):
        try:
            config = json.loads(metadata.get(key) or "{}")
        except (TypeError, ValueError):
            continue
        if isinstance(config, dict) and config.get("zero_cond_t"):
            guess.unet_config["default_ref_method"] = TIMESTEP_ZERO
            return True
    return False


def _set_qwen_edit_ref_method(path: os.PathLike, guess) -> None:
    """Qwen-Image-Edit-2511: the marker key (ComfyUI / GGUF / ComfyUI-saved merges), ``zero_cond_t`` in the
    metadata's config (Nunchaku, ``mark_qwen_edit_2511_from_metadata``) or, for files without either (lightx2v FP8
    and Lightning merges), "2511" in an edit checkpoint's file name (Remi). The first
    Qwen-Image-Edit is prompted without "Picture N:" labels for one image (``dynamic_args.qwen_edit_single``)."""
    from backend.nn.qwen import TIMESTEP_ZERO
    from backend.nn.qwen_image_diffusers import is_qwen_image_edit_dir, pipeline_class

    if os.path.isdir(path) and pipeline_class(path) is not None:  # a Diffusers folder: its pipeline says, not its name
        backend.args.dynamic_args.edit = is_qwen_image_edit_dir(path)
        if guess.unet_config.get("default_ref_method") != TIMESTEP_ZERO:
            backend.args.dynamic_args.qwen_edit_single = backend.args.dynamic_args.edit and is_first_qwen_image_edit(path)
            return
    backend.args.dynamic_args.qwen_edit_single = backend.args.dynamic_args.edit and guess.unet_config.get("default_ref_method") != TIMESTEP_ZERO and is_first_qwen_image_edit(path)
    if guess.unet_config.get("default_ref_method") == TIMESTEP_ZERO:
        backend.args.dynamic_args.edit = True  # only the edit model carries the marker (Rapid-AIO merges have no "edit" in the name)
    elif backend.args.dynamic_args.edit and "2511" in os.path.basename(os.path.normpath(os.fspath(path))):
        guess.unet_config["default_ref_method"] = TIMESTEP_ZERO
    else:
        return
    logger.info("Qwen-Image-Edit-2511: reference latents at timestep 0")


@torch.inference_mode()
def forge_loader(sd: os.PathLike, additional_state_dicts: list[os.PathLike] = None) -> "ForgeDiffusionEngine":
    state_dicts, estimated_config = split_state_dict(sd, additional_state_dicts=additional_state_dicts)
    repo_name: str = estimated_config.huggingface_repo

    backend.args.dynamic_args.reset()
    backend.args.dynamic_args.kontext = "kontext" in str(sd).lower()
    backend.args.dynamic_args.edit = "qwen" in str(sd).lower() and "edit" in str(sd).lower()
    backend.args.dynamic_args.qwen_edit_single = False
    if repo_name == "Qwen/Qwen-Image":  # Remi: Qwen-Image-Edit-2511 embeds its reference latents at timestep 0
        _set_qwen_edit_ref_method(sd, estimated_config)
    backend.args.dynamic_args.qwen21 = "Qwen-Image-2.1" in repo_name
    backend.args.dynamic_args.nunchaku = getattr(estimated_config, "nunchaku", False)
    backend.args.dynamic_args.klein = "klein" in repo_name or "FLUX.2-dev" in repo_name  # Remi: the FLUX.2 schedule for [dev] too
    backend.args.dynamic_args.wan = "Wan" in repo_name
    backend.args.dynamic_args.pid = "PiD" in repo_name
    backend.args.dynamic_args.anima = "Anima" in repo_name
    backend.args.dynamic_args.krea2 = "Krea-2" in repo_name
    backend.args.dynamic_args.moss = "MOSS-Image" in repo_name
    backend.args.dynamic_args.flux3 = "FLUX.3" in repo_name
    backend.args.dynamic_args.fibo = "Fibo-2.0" in repo_name
    backend.args.dynamic_args.zimage_omni = getattr(estimated_config, "zimage_variant", None) in ("omni", "edit")
    backend.args.dynamic_args.sd3 = repo_name == "stabilityai/stable-diffusion-3.5-large"
    backend.args.dynamic_args.fibo1_edit = getattr(estimated_config, "fibo1_variant", None) in ("edit", "edit-turbo")
    if "Fibo-2.0" in repo_name:  # Dev and Edit Turbo share one layout: the file or folder name tells them apart
        from backend.nn.fibo2 import is_fibo2_turbo_path

        estimated_config.unet_config["is_edit_turbo"] = is_fibo2_turbo_path(sd)

    if "xl" in repo_name and "rectified" in str(sd).lower():
        estimated_config.sampling_settings["RF"] = True

    if getattr(estimated_config, "nunchaku", False):
        estimated_config.unet_config["filename"] = str(sd)

    from diffusers import DiffusionPipeline

    local_path = os.path.join(HF, repo_name)
    config: dict = DiffusionPipeline.load_config(local_path)

    huggingface_components = {}
    for component_name, v in config.items():
        if isinstance(v, list) and len(v) == 2:
            lib_name, cls_name = v
            component_sd = state_dicts.pop(component_name, None)
            if not component_sd and component_name in getattr(estimated_config, "optional_components", ()):
                continue  # Remi: e.g. SD3 without T5-XXL
            component = load_huggingface_component(estimated_config, component_name, lib_name, cls_name, local_path, component_sd)
            if component_sd is not None:
                del component_sd
            if component is not None:
                huggingface_components[component_name] = component

    if "Anima" in repo_name and (qwen35 := state_dicts.pop("text_encoder_2", None)):
        # Remi: Anima-3.8B's Qwen3.5 4B, chosen with the other modules (not in Anima's model_index)
        huggingface_components["text_encoder_2"] = load_huggingface_component(estimated_config, "text_encoder_2", "transformers", "AnimaQwen35", local_path, qwen35)

    del state_dicts

    config_filename = os.path.splitext(sd)[0] + ".yaml"
    yaml_pred_type = None

    if os.path.isfile(config_filename):
        with open(config_filename, "r", encoding="utf-8") as stream:
            yaml_config: dict[str, dict] = yaml.safe_load(stream)

        _params: dict[str, dict] = yaml_config.get("model", {}).get("params", {})
        _pred_type: str = _params.get("parameterization", "") or _params.get("denoiser_config", {}).get("params", {}).get("scaling_config", {}).get("target", "")

        if _pred_type == "v" or _pred_type.endswith(".VScaling"):
            yaml_pred_type = "v_prediction"
        else:
            yaml_pred_type = None

    PRED_TYPES = {
        "EPS": "epsilon",
        "V_PREDICTION": "v_prediction",
        "FLUX": "const",
        "FLOW": "const",
    }

    if "prediction_type" in getattr(huggingface_components.get("scheduler", None), "config", {}):
        if yaml_pred_type:
            huggingface_components["scheduler"].config.prediction_type = yaml_pred_type
        elif estimated_config.model_type.name in PRED_TYPES:
            huggingface_components["scheduler"].config.prediction_type = PRED_TYPES[estimated_config.model_type.name]

    for M in possible_models:
        if any(type(estimated_config) is x for x in M.matched_guesses):
            return M(estimated_config=estimated_config, huggingface_components=huggingface_components)

    raise ModuleNotFoundError("Failed to recognize model...")
