"""HuggingFace Diffusers folders of Qwen-Image, Qwen-Image-Edit and Qwen-Image-Edit 2509 / 2511 (Remi).

``Qwen/Qwen-Image``, ``Qwen/Qwen-Image-Edit``, ``Qwen/Qwen-Image-Edit-2509`` and ``Qwen/Qwen-Image-Edit-2511``
(``QwenImagePipeline`` / ``QwenImageEditPipeline`` / ``QwenImageEditPlusPipeline``: ``model_index.json`` + sharded
``transformer/`` + sharded ``text_encoder/`` + ``vae/``), and standalone sharded ``QwenImageTransformer2DModel``
folders, load into the state dict of the ComfyUI single files:

- the transformer's keys are ComfyUI's (``model.diffusion_model.`` prefixed); ``zero_cond_t`` in its
  ``config.json`` (Edit 2511) becomes ComfyUI's empty ``__index_timestep_zero__`` marker;
- the Qwen2.5-VL ``text_encoder``'s keys are ComfyUI's ``qwen_2.5_vl_7b`` (``text_encoders.qwen25_7b.``);
- the ``AutoencoderKLQwenImage`` VAE is converted to the native Wan VAE (``convert_diffusers_wan_vae``).

Qwen-Image-Layered (also a ``QwenImageTransformer2DModel``) is not claimed.
"""

from __future__ import annotations

import os

import torch

from backend.nn.anima_diffusers import (
    _DIFFUSERS_INDEX_FILES,
    _dir_primary_safetensors,
    _load_component_sd,
    _read_json,
    convert_diffusers_wan_vae,
    diffusers_primary_file,
    is_diffusers_wan_vae,
)

TRANSFORMER_CLASS = "QwenImageTransformer2DModel"
PIPELINE_CLASSES = ("QwenImagePipeline", "QwenImageEditPipeline", "QwenImageEditPlusPipeline")
EDIT_PIPELINE_CLASSES = ("QwenImageEditPipeline", "QwenImageEditPlusPipeline")
TIMESTEP_ZERO_MARKER = "__index_timestep_zero__"
"""ComfyUI's marker key of Qwen-Image-Edit-2511 (``backend.nn.qwen.TIMESTEP_ZERO_MARKER``)"""
_LAYERED_KEYS = ("use_layer3d_rope", "use_additional_t_cond")

qwen_image_diffusers_primary_file = diffusers_primary_file


def pipeline_class(path: os.PathLike | str) -> str | None:
    """The ``_class_name`` of a Diffusers folder's ``model_index.json`` (None without one)."""

    for name in _DIFFUSERS_INDEX_FILES:
        index = _read_json(os.path.join(os.fspath(path), name))
        if index:
            return str(index.get("_class_name") or "") or None
    return None


def _is_qwen_image_transformer_config(cfg: dict | None) -> bool:
    return bool(cfg) and cfg.get("_class_name") == TRANSFORMER_CLASS and not any(cfg.get(key) for key in _LAYERED_KEYS)


def is_qwen_image_diffusers_dir(path: os.PathLike | str) -> bool:
    """A Qwen-Image / Qwen-Image-Edit (2509, 2511) Diffusers pipeline folder."""

    root = os.fspath(path)
    transformer_dir = os.path.join(root, "transformer")
    if not os.path.isdir(transformer_dir) or _dir_primary_safetensors(transformer_dir) is None:
        return False
    return pipeline_class(root) in PIPELINE_CLASSES and _is_qwen_image_transformer_config(_read_json(os.path.join(transformer_dir, "config.json")))


def is_sharded_qwen_image_transformer_dir(path: os.PathLike | str) -> bool:
    """A standalone (sharded) Qwen-Image ``transformer/`` folder."""

    root = os.fspath(path)
    if not os.path.isdir(root) or os.path.isdir(os.path.join(root, "transformer")) or _dir_primary_safetensors(root) is None:
        return False
    return _is_qwen_image_transformer_config(_read_json(os.path.join(root, "config.json")))


def is_qwen_image_checkpoint_dir(path: os.PathLike | str) -> bool:
    return is_qwen_image_diffusers_dir(path) or is_sharded_qwen_image_transformer_dir(path)


def is_qwen_image_edit_dir(path: os.PathLike | str) -> bool:
    """A Qwen-Image-Edit pipeline folder, by its ``model_index.json`` (the folder's name may not say "edit")."""

    return os.path.isdir(os.fspath(path)) and pipeline_class(path) in EDIT_PIPELINE_CLASSES


def load_qwen_image_diffusers_dir(directory: os.PathLike | str) -> tuple[dict[str, torch.Tensor], dict]:
    """Load a Qwen-Image(-Edit) Diffusers folder or standalone transformer folder into the ComfyUI layout."""

    root = os.fspath(directory)
    transformer_dir = os.path.join(root, "transformer")
    is_pipeline = os.path.isdir(transformer_dir)
    if not is_pipeline:
        transformer_dir = root

    raw, metadata = _load_component_sd(transformer_dir)
    if not raw:
        raise FileNotFoundError(f"Qwen-Image Diffusers directory has no transformer weights: {transformer_dir}")
    sd: dict[str, torch.Tensor] = {(k if k.startswith("model.diffusion_model.") else f"model.diffusion_model.{k}"): v for k, v in raw.items()}
    del raw
    cfg = _read_json(os.path.join(transformer_dir, "config.json")) or {}
    if cfg.get("zero_cond_t"):  # Qwen-Image-Edit-2511: references at timestep 0
        sd.setdefault(f"model.diffusion_model.{TIMESTEP_ZERO_MARKER}", torch.empty(0))
    metadata = dict(metadata or {})

    if not is_pipeline:
        return sd, metadata

    te_dir = os.path.join(root, "text_encoder")
    if os.path.isdir(te_dir):
        te_sd, _ = _load_component_sd(te_dir)
        for key, value in te_sd.items():
            sd[f"text_encoders.qwen25_7b.{key}"] = value
        del te_sd

    vae_dir = os.path.join(root, "vae")
    if os.path.isdir(vae_dir):
        vae_sd, _ = _load_component_sd(vae_dir)
        if is_diffusers_wan_vae(vae_sd):
            vae_sd = convert_diffusers_wan_vae(vae_sd)
        for key, value in vae_sd.items():
            sd[f"vae.{key}"] = value
        del vae_sd

    return sd, metadata
