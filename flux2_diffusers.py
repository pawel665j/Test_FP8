"""Diffusers layouts of FLUX.2 (Remi): ``Flux2Transformer2DModel`` weights and
``Flux2Pipeline`` / ``Flux2KleinPipeline`` folders.

The transformer is converted back to the BFL / Comfy names ``backend.nn.flux``
loads (``double_blocks.*``, ``single_blocks.*``, ...): the exact inverse of
diffusers ``convert_flux2_transformer_checkpoint_to_diffusers``. A pipeline
folder also brings its text encoder (FLUX.2 [dev]: Mistral Small 3.x; [klein]:
Qwen3 4B / 8B) and its VAE under the keys the single-file loader uses.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

import torch

from backend.nn.anima_diffusers import (
    _component_weight_source,
    _load_component_sd,
    diffusers_primary_file,
    is_pipeline_diffusers_dir,
    is_sharded_transformer_dir,
    load_sharded_safetensors,
)

DIFFUSERS_CLASS = "Flux2Transformer2DModel"
PIPELINE_CLASS_TOKENS = ("Flux2Pipeline", "Flux2KleinPipeline")

_RENAMES: tuple[tuple[str, str], ...] = (
    ("x_embedder.", "img_in."),
    ("context_embedder.", "txt_in."),
    ("time_guidance_embed.timestep_embedder.linear_1.", "time_in.in_layer."),
    ("time_guidance_embed.timestep_embedder.linear_2.", "time_in.out_layer."),
    ("time_guidance_embed.guidance_embedder.linear_1.", "guidance_in.in_layer."),
    ("time_guidance_embed.guidance_embedder.linear_2.", "guidance_in.out_layer."),
    ("double_stream_modulation_img.linear.", "double_stream_modulation_img.lin."),
    ("double_stream_modulation_txt.linear.", "double_stream_modulation_txt.lin."),
    ("single_stream_modulation.linear.", "single_stream_modulation.lin."),
    ("proj_out.", "final_layer.linear."),
)

_DOUBLE = {
    "attn.norm_q": "img_attn.norm.query_norm",
    "attn.norm_k": "img_attn.norm.key_norm",
    "attn.to_out.0": "img_attn.proj",
    "ff.linear_in": "img_mlp.0",
    "ff.linear_out": "img_mlp.2",
    "attn.norm_added_q": "txt_attn.norm.query_norm",
    "attn.norm_added_k": "txt_attn.norm.key_norm",
    "attn.to_add_out": "txt_attn.proj",
    "ff_context.linear_in": "txt_mlp.0",
    "ff_context.linear_out": "txt_mlp.2",
}
_DOUBLE_QKV = {"attn.to_q": ("img_attn.qkv", 0), "attn.to_k": ("img_attn.qkv", 1), "attn.to_v": ("img_attn.qkv", 2), "attn.add_q_proj": ("txt_attn.qkv", 0), "attn.add_k_proj": ("txt_attn.qkv", 1), "attn.add_v_proj": ("txt_attn.qkv", 2)}
_SINGLE = {
    "attn.to_qkv_mlp_proj": "linear1",
    "attn.to_out": "linear2",
    "attn.norm_q": "norm.query_norm",
    "attn.norm_k": "norm.key_norm",
}
_BLOCK_RE = re.compile(r"^(transformer_blocks|single_transformer_blocks)\.(\d+)\.(.+)\.([^.]+)$")


def _strip(key: str) -> str:
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def is_diffusers_flux2_transformer(sd: Mapping[str, torch.Tensor]) -> bool:
    """True for a Diffusers ``Flux2Transformer2DModel`` state dict ([dev] or [klein])."""

    keys = {_strip(k) for k in sd}
    return "double_stream_modulation_img.linear.weight" in keys and "x_embedder.weight" in keys


def _swap_scale_shift(weight: torch.Tensor) -> torch.Tensor:
    scale, shift = weight.chunk(2, dim=0)
    return torch.cat([shift, scale], dim=0)


def convert_diffusers_flux2_transformer(sd: Mapping[str, torch.Tensor], output_prefix: str = "") -> dict[str, torch.Tensor]:
    """Diffusers ``Flux2Transformer2DModel`` -> BFL / Comfy FLUX.2 names. Q / K / V
    projections are fused back; quantization sidecars (``weight_scale``,
    ``input_scale``, ``comfy_quant``) follow their weight."""

    out: dict[str, torch.Tensor] = {}
    qkv_parts: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
    for raw_key, value in sd.items():
        key = _strip(raw_key)
        if m := _BLOCK_RE.match(key):
            kind, index, module, param = m.groups()
            if param == "weight" and module.startswith("attn.norm"):
                param = "scale"
            if kind == "transformer_blocks":
                if module in _DOUBLE_QKV:
                    target, slot = _DOUBLE_QKV[module]
                    name = f"double_blocks.{index}.{target}.{param}"
                    if param in ("weight", "bias"):
                        qkv_parts.setdefault((name, param), {})[slot] = value
                        continue
                    out[output_prefix + name] = value  # a per-projection sidecar: kept as-is, the fused layer has none
                    continue
                name = f"double_blocks.{index}.{_DOUBLE[module]}.{param}"
            else:
                name = f"single_blocks.{index}.{_SINGLE[module]}.{param}"
            out[output_prefix + name] = value
            continue
        if key.startswith("norm_out.linear."):
            param = key[len("norm_out.linear.") :]
            out[output_prefix + f"final_layer.adaLN_modulation.1.{param}"] = _swap_scale_shift(value) if param in ("weight", "bias") else value
            continue
        for old, new in _RENAMES:
            if key.startswith(old):
                key = new + key[len(old) :]
                break
        out[output_prefix + key] = value
    for (name, _), parts in qkv_parts.items():
        if sorted(parts) != [0, 1, 2]:
            raise ValueError(f"FLUX.2 Diffusers transformer: {name} is missing one of its Q / K / V projections")
        out[output_prefix + name] = torch.cat([parts[0], parts[1], parts[2]], dim=0)
    return out


# region Diffusers folders

flux2_diffusers_primary_file = diffusers_primary_file


def is_flux2_diffusers_dir(path: os.PathLike | str) -> bool:
    """True for a local ``Flux2Pipeline`` ([dev]) or ``Flux2KleinPipeline`` folder."""

    return is_pipeline_diffusers_dir(path, class_tokens=PIPELINE_CLASS_TOKENS, transformer_class=DIFFUSERS_CLASS)


def is_sharded_flux2_transformer_dir(path: os.PathLike | str) -> bool:
    return is_sharded_transformer_dir(path, transformer_class=DIFFUSERS_CLASS, weight_map_pred=lambda wm: "double_stream_modulation_img.linear.weight" in wm and "x_embedder.weight" in wm)


def is_flux2_checkpoint_dir(path: os.PathLike | str) -> bool:
    return is_flux2_diffusers_dir(path) or is_sharded_flux2_transformer_dir(path)


def _load_text_encoder(te_dir: str) -> dict[str, torch.Tensor]:
    """The folder's text encoder under ``text_encoders.*``: Mistral Small 3.x (layers
    0..29 only, never reading the vision tower or the rest) or Qwen3 4B / 8B."""

    from backend.nn.llm.mistral3_small import normalize_mistral3_small_key

    source = _component_weight_source(te_dir)
    if source is None:
        return {}
    if source.lower().endswith(".safetensors.index.json"):
        from backend.nn.anima_diffusers import _read_json

        weight_map = (_read_json(source) or {}).get("weight_map") or {}
        if any("q_norm" in k for k in weight_map):
            te_sd, _ = load_sharded_safetensors(source, key_filter=lambda k: not k.startswith("lm_head."))
        else:
            te_sd, _ = load_sharded_safetensors(source, key_filter=lambda k: normalize_mistral3_small_key(k) is not None)
    else:
        te_sd, _ = _load_component_sd(te_dir)

    out: dict[str, torch.Tensor] = {}
    qwen_norm = te_sd.get("model.layers.0.post_attention_layernorm.weight") if "model.layers.0.self_attn.q_norm.weight" in te_sd else None
    if qwen_norm is not None:  # FLUX.2 [klein]: Qwen3ForCausalLM
        size = "4b" if qwen_norm.shape[0] == 2560 else "8b"
        for key, value in te_sd.items():
            if not key.startswith("lm_head."):
                out[f"text_encoders.qwen3_{size}.transformer.{key}"] = value
        return out
    for key, value in te_sd.items():
        if (norm_k := normalize_mistral3_small_key(key)) is not None:
            out[f"text_encoders.mistral3_24b.transformer.{norm_k}"] = value
    return out


def load_flux2_diffusers_dir(directory: os.PathLike | str) -> tuple[dict[str, torch.Tensor], dict]:
    """Load a FLUX.2 Diffusers pipeline folder (or a standalone sharded transformer
    folder) into Forge's unified checkpoint state dict."""

    root = os.fspath(directory)
    transformer_dir = os.path.join(root, "transformer")
    is_pipeline = os.path.isdir(transformer_dir)
    if not is_pipeline:
        transformer_dir = root

    raw, metadata = _load_component_sd(transformer_dir)
    if not raw:
        raise FileNotFoundError(f"FLUX.2 Diffusers directory has no transformer weights: {transformer_dir}")
    if is_diffusers_flux2_transformer(raw):
        raw = convert_diffusers_flux2_transformer(raw)
    sd: dict[str, torch.Tensor] = {f"model.diffusion_model.{_strip(k)}": v for k, v in raw.items()}
    del raw
    if not is_pipeline:
        return sd, metadata

    te_dir = os.path.join(root, "text_encoder")
    if os.path.isdir(te_dir):
        sd.update(_load_text_encoder(te_dir))

    vae_dir = os.path.join(root, "vae")
    if os.path.isdir(vae_dir):
        vae_sd, _ = _load_component_sd(vae_dir)
        if "decoder.up_blocks.0.resnets.0.norm1.weight" in vae_sd:
            from huggingface_guess.diffusers_convert import convert_vae_state_dict

            vae_sd = convert_vae_state_dict(vae_sd)
        for key, value in vae_sd.items():
            if key.startswith("decoder.post_quant_conv."):
                key = "post_quant_conv." + key[len("decoder.post_quant_conv.") :]
            elif key.startswith("encoder.quant_conv."):
                key = "quant_conv." + key[len("encoder.quant_conv.") :]
            sd[f"vae.{key}"] = value
        del vae_sd

    return sd, dict(metadata or {})


# endregion
