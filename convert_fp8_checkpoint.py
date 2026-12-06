"""
convert_fp8_checkpoint.py — Конвертирует FP8 Klein checkpoint в BF16 state_dict.

Исходник (KREA2/Forge FP8):
  double_blocks.N.img_attn.qkv.weight + .input_scale/.weight_scale
  double_blocks.N.img_attn.proj.weight
  double_blocks.N.img_attn.norm.key_norm.scale / query_norm.scale
  double_blocks.N.img_mlp.0.weight + scales
  double_blocks.N.img_mlp.2.weight + scales
  double_blocks.N.txt_attn.qkv.weight + scales
  double_blocks.N.txt_attn.proj.weight
  double_blocks.N.txt_mlp.0.weight + scales
  double_blocks.N.txt_mlp.2.weight + scales
  single_blocks.N.linear1.weight + scales
  single_blocks.N.linear2.weight + scales
  single_blocks.N.norm.query_norm.scale / key_norm.scale
  img_in.weight, txt_in.weight
  time_in.in_layer.weight, time_in.out_layer.weight
  double_stream_modulation_img.lin.weight
  double_stream_modulation_txt.lin.weight
  single_stream_modulation.lin.weight
  final_layer.adaLN_modulation.1.weight
  final_layer.linear.weight

Результат (diffusers Flux2Transformer2DModel):
  transformer_blocks.N.attn.to_q/k/v.weight
  transformer_blocks.N.attn.to_out.0.weight
  transformer_blocks.N.attn.norm_q/k.weight
  transformer_blocks.N.attn.norm_added_q/k.weight
  transformer_blocks.N.ff.linear_in/out.weight
  transformer_blocks.N.ff_context.linear_in/out.weight
  single_transformer_blocks.N.attn.to_qkv_mlp_proj.weight
  single_transformer_blocks.N.attn.to_out.0.weight
  single_transformer_blocks.N.attn.norm_q/k.weight
  x_embedder.weight, context_embedder.weight
  time_in.in_layer.weight, time_in.out_layer.weight
  ...
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors.torch import load_file as safe_load_file

logger = logging.getLogger(__name__)


def _dequant(
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """Де-квантовать FP8 → BF16: fp32 * weight_scale.

    input_scale — калиброванный scale активаций (для FP8-GEMM), НЕ применяется к весам.
    """
    w = weight.float()
    if weight_scale is not None:
        w = w * weight_scale.float()
    return w.to(torch.bfloat16)


def _dequant_if_scaled(
    weight: torch.Tensor,
    input_scale: torch.Tensor | None,
    weight_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Де-квантовать если есть scales, иначе просто float → BF16."""
    if input_scale is not None and weight_scale is not None:
        return _dequant(weight, input_scale, weight_scale)
    return weight.float().to(torch.bfloat16)


def _dequant_simple(weight: torch.Tensor) -> torch.Tensor:
    """Де-квантовать без scales (просто float → BF16)."""
    return weight.float().to(torch.bfloat16)


def _split_qkv(
    qkv: torch.Tensor, num_heads: int, head_dim: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split QKV concatenated tensor into separate Q, K, V."""
    # qkv shape: (3 * num_heads * head_dim, in_channels)
    qkv = qkv.view(3, num_heads, head_dim, -1)
    q = qkv[0].reshape(num_heads * head_dim, -1)
    k = qkv[1].reshape(num_heads * head_dim, -1)
    v = qkv[2].reshape(num_heads * head_dim, -1)
    return q, k, v


def convert_checkpoint(
    fp8_path: str | Path,
    output_path: str | Path | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Конвертировать FP8 Klein checkpoint в diffusers Flux2Transformer2DModel state_dict.

    Args:
        fp8_path: Путь к flux-2-klein-base-9b-fp8.safetensors
        output_path: Если указан — сохранить результат

    Returns:
        Dict с ключами diffusers формата
    """
    fp8_path = Path(fp8_path)
    if not fp8_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {fp8_path}")

    logger.info("Loading FP8 checkpoint: %s", fp8_path)
    sd = safe_load_file(str(fp8_path))
    logger.info("Loaded %d tensors", len(sd))

    # Определяем количество блоков динамически (не по //12 и //8)
    double_block_nums = set()
    single_block_nums = set()
    for k in sd.keys():
        if k.startswith("double_blocks."):
            parts = k.split(".")
            if len(parts) >= 2 and parts[1].isdigit():
                double_block_nums.add(int(parts[1]))
        elif k.startswith("single_blocks."):
            parts = k.split(".")
            if len(parts) >= 2 and parts[1].isdigit():
                single_block_nums.add(int(parts[1]))
    NUM_DOUBLE_BLOCKS = max(double_block_nums) + 1 if double_block_nums else 0
    NUM_SINGLE_BLOCKS = max(single_block_nums) + 1 if single_block_nums else 0
    NUM_HEADS = 32
    HEAD_DIM = 128

    logger.info("Detected: %d double_blocks, %d single_blocks", NUM_DOUBLE_BLOCKS, NUM_SINGLE_BLOCKS)

    result: Dict[str, torch.Tensor] = {}

    # ===== DOUBLE BLOCKS =====
    for i in range(NUM_DOUBLE_BLOCKS):
        prefix = f"double_blocks.{i}"
        diff_prefix = f"transformer_blocks.{i}"

        # --- img_attn.qkv → attn.to_q, attn.to_k, attn.to_v ---
        qkv_key = f"{prefix}.img_attn.qkv.weight"
        if qkv_key in sd:
            qkv = _dequant_if_scaled(
                sd[qkv_key],
                sd.get(f"{prefix}.img_attn.qkv.input_scale"),
                sd.get(f"{prefix}.img_attn.qkv.weight_scale"),
            )
            q, k, v = _split_qkv(qkv, NUM_HEADS, HEAD_DIM)
            result[f"{diff_prefix}.attn.to_q.weight"] = q
            result[f"{diff_prefix}.attn.to_k.weight"] = k
            result[f"{diff_prefix}.attn.to_v.weight"] = v

        # --- img_attn.proj → attn.to_out.0 ---
        proj_key = f"{prefix}.img_attn.proj.weight"
        if proj_key in sd:
            result[f"{diff_prefix}.attn.to_out.0.weight"] = _dequant_if_scaled(
                sd[proj_key],
                sd.get(f"{prefix}.img_attn.proj.input_scale"),
                sd.get(f"{prefix}.img_attn.proj.weight_scale"),
            )

        # --- img_attn.norm → attn.norm_q, attn.norm_k (image-поток) ---
        # txt_attn.norm → attn.norm_added_q, attn.norm_added_k (text-поток)
        # ОФИЦИАЛЬНЫЙ МАППИНГ (diffusers):
        #   norm_q / norm_k = image (img_attn)
        #   norm_added_q / norm_added_k = text (txt_attn)
        img_qn_key = f"{prefix}.img_attn.norm.query_norm.scale"
        if img_qn_key in sd:
            result[f"{diff_prefix}.attn.norm_q.weight"] = sd[img_qn_key]

        img_kn_key = f"{prefix}.img_attn.norm.key_norm.scale"
        if img_kn_key in sd:
            result[f"{diff_prefix}.attn.norm_k.weight"] = sd[img_kn_key]

        txt_qn_key = f"{prefix}.txt_attn.norm.query_norm.scale"
        if txt_qn_key in sd:
            result[f"{diff_prefix}.attn.norm_added_q.weight"] = sd[txt_qn_key]

        txt_kn_key = f"{prefix}.txt_attn.norm.key_norm.scale"
        if txt_kn_key in sd:
            result[f"{diff_prefix}.attn.norm_added_k.weight"] = sd[txt_kn_key]

        # --- img_mlp → ff.linear_in, ff.linear_out ---
        mlp0_key = f"{prefix}.img_mlp.0.weight"
        if mlp0_key in sd:
            result[f"{diff_prefix}.ff.linear_in.weight"] = _dequant_if_scaled(
                sd[mlp0_key],
                sd.get(f"{prefix}.img_mlp.0.input_scale"),
                sd.get(f"{prefix}.img_mlp.0.weight_scale"),
            )

        mlp2_key = f"{prefix}.img_mlp.2.weight"
        if mlp2_key in sd:
            result[f"{diff_prefix}.ff.linear_out.weight"] = _dequant_if_scaled(
                sd[mlp2_key],
                sd.get(f"{prefix}.img_mlp.2.input_scale"),
                sd.get(f"{prefix}.img_mlp.2.weight_scale"),
            )

        # --- txt_attn.qkv → attn.add_q_proj, add_k_proj, add_v_proj ---
        txt_qkv_key = f"{prefix}.txt_attn.qkv.weight"
        if txt_qkv_key in sd:
            qkv = _dequant_if_scaled(
                sd[txt_qkv_key],
                sd.get(f"{prefix}.txt_attn.qkv.input_scale"),
                sd.get(f"{prefix}.txt_attn.qkv.weight_scale"),
            )
            q, k, v = _split_qkv(qkv, NUM_HEADS, HEAD_DIM)
            result[f"{diff_prefix}.attn.add_q_proj.weight"] = q
            result[f"{diff_prefix}.attn.add_k_proj.weight"] = k
            result[f"{diff_prefix}.attn.add_v_proj.weight"] = v

        # --- txt_attn.proj → attn.to_add_out ---
        txt_proj_key = f"{prefix}.txt_attn.proj.weight"
        if txt_proj_key in sd:
            result[f"{diff_prefix}.attn.to_add_out.weight"] = _dequant_if_scaled(
                sd[txt_proj_key],
                sd.get(f"{prefix}.txt_attn.proj.input_scale"),
                sd.get(f"{prefix}.txt_attn.proj.weight_scale"),
            )



        # --- txt_mlp → ff_context.linear_in, ff_context.linear_out ---
        txt_mlp0_key = f"{prefix}.txt_mlp.0.weight"
        if txt_mlp0_key in sd:
            result[f"{diff_prefix}.ff_context.linear_in.weight"] = _dequant_if_scaled(
                sd[txt_mlp0_key],
                sd.get(f"{prefix}.txt_mlp.0.input_scale"),
                sd.get(f"{prefix}.txt_mlp.0.weight_scale"),
            )

        txt_mlp2_key = f"{prefix}.txt_mlp.2.weight"
        if txt_mlp2_key in sd:
            result[f"{diff_prefix}.ff_context.linear_out.weight"] = _dequant_if_scaled(
                sd[txt_mlp2_key],
                sd.get(f"{prefix}.txt_mlp.2.input_scale"),
                sd.get(f"{prefix}.txt_mlp.2.weight_scale"),
            )

    # ===== SINGLE BLOCKS =====
    for i in range(NUM_SINGLE_BLOCKS):
        prefix = f"single_blocks.{i}"
        diff_prefix = f"single_transformer_blocks.{i}"

        # --- linear1 → attn.to_qkv_mlp_proj (Q + KV concatenated) ---
        l1_key = f"{prefix}.linear1.weight"
        if l1_key in sd:
            result[f"{diff_prefix}.attn.to_qkv_mlp_proj.weight"] = _dequant_if_scaled(
                sd[l1_key],
                sd.get(f"{prefix}.linear1.input_scale"),
                sd.get(f"{prefix}.linear1.weight_scale"),
            )

        # --- linear2 → attn.to_out (без .0 для single_blocks) ---
        l2_key = f"{prefix}.linear2.weight"
        if l2_key in sd:
            result[f"{diff_prefix}.attn.to_out.weight"] = _dequant_if_scaled(
                sd[l2_key],
                sd.get(f"{prefix}.linear2.input_scale"),
                sd.get(f"{prefix}.linear2.weight_scale"),
            )

        # --- norm → norm_q, norm_k ---
        qn_key = f"{prefix}.norm.query_norm.scale"
        if qn_key in sd:
            result[f"{diff_prefix}.attn.norm_q.weight"] = sd[qn_key]

        kn_key = f"{prefix}.norm.key_norm.scale"
        if kn_key in sd:
            result[f"{diff_prefix}.attn.norm_k.weight"] = sd[kn_key]

    # ===== GLOBAL LAYERS =====
    # Input projections
    if "img_in.weight" in sd:
        result["x_embedder.weight"] = _dequant_simple(sd["img_in.weight"])
    if "txt_in.weight" in sd:
        result["context_embedder.weight"] = _dequant_simple(sd["txt_in.weight"])

    # Time embedding → time_guidance_embed (HF naming)
    if "time_in.in_layer.weight" in sd:
        result["time_guidance_embed.timestep_embedder.linear_1.weight"] = sd[
            "time_in.in_layer.weight"
        ].to(torch.bfloat16)
    if "time_in.out_layer.weight" in sd:
        result["time_guidance_embed.timestep_embedder.linear_2.weight"] = sd[
            "time_in.out_layer.weight"
        ].to(torch.bfloat16)

    # Modulation layers
    if "double_stream_modulation_img.lin.weight" in sd:
        result["double_stream_modulation_img.linear.weight"] = sd[
            "double_stream_modulation_img.lin.weight"
        ].to(torch.bfloat16)
    if "double_stream_modulation_txt.lin.weight" in sd:
        result["double_stream_modulation_txt.linear.weight"] = sd[
            "double_stream_modulation_txt.lin.weight"
        ].to(torch.bfloat16)
    if "single_stream_modulation.lin.weight" in sd:
        result["single_stream_modulation.linear.weight"] = sd[
            "single_stream_modulation.lin.weight"
        ].to(torch.bfloat16)

    # Output layers
    # BFL хранит (shift, scale), diffusers читает (scale, shift) → swap
    if "final_layer.adaLN_modulation.1.weight" in sd:
        w = sd["final_layer.adaLN_modulation.1.weight"].float()
        shift, scale = w.chunk(2, dim=0)
        result["norm_out.linear.weight"] = torch.cat([scale, shift], dim=0).to(torch.bfloat16)
    if "final_layer.linear.weight" in sd:
        result["proj_out.weight"] = sd["final_layer.linear.weight"].to(torch.bfloat16)

    logger.info("Converted %d keys", len(result))
    return result


def verify_conversion(result: Dict[str, torch.Tensor], hf_keys: List[str]) -> None:
    """Проверить сколько ключей совпало с HF-репо."""
    result_keys = set(result.keys())
    hf_set = set(hf_keys)
    matched = result_keys & hf_set
    missing = hf_set - result_keys
    extra = result_keys - hf_set

    logger.info("=== CONVERSION VERIFICATION ===")
    logger.info("Result keys: %d", len(result_keys))
    logger.info("Matched:     %d", len(matched))
    logger.info("Missing:    %d", len(missing))
    if missing:
        logger.info("Missing keys (first 10):")
        for k in sorted(missing)[:10]:
            logger.info("  - %s", k)
    logger.info("Extra:      %d", len(extra))
    if extra:
        logger.info("Extra keys (first 10):")
        for k in sorted(extra)[:10]:
            logger.info("  - %s", k)


def main():
    import sys

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if len(sys.argv) < 2:
        print("Usage: python convert_fp8_checkpoint.py <fp8.safetensors> [output.safetensors]")
        sys.exit(1)

    fp8_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None

    result = convert_checkpoint(fp8_path, output_path)

    if output_path:
        from safetensors.torch import save_file
        save_file(result, str(output_path))
        size_mb = sum(t.numel() * t.element_size() for t in result.values()) / 1e6
        logger.info("Saved %d tensors (%.1f MB) → %s", len(result), size_mb, output_path)
    else:
        print(f"Converted {len(result)} keys (provide output path to save)")


if __name__ == "__main__":
    main()
