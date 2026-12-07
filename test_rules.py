#!/usr/bin/env python3
"""Тест правил детекции — без имён файлов, только ключи."""
from model_probe import fingerprint, detect_from_fingerprint

# Tест: ключи Krea2-чекпоинта (из реального probe)
test_krea2_keys = [
    'txtfusion.layerwise_blocks.0.attn.wq.weight',
    'txtfusion.layerwise_blocks.0.attn.wk.weight',
    'txtfusion.layerwise_blocks.0.attn.wv.weight',
    'txtfusion.layerwise_blocks.0.attn.wo.weight',
    'last.modulation.lin.weight',
    'last.norm.scale.weight',
    'first.weight', 'first.bias',
    'last.linear.weight', 'last.linear.bias',
    'blocks.0.attn.wq.weight',
    'blocks.0.attn.wk.weight',
]

# Tест: ключи FLUX2 FP8 (BFL формат)
test_flux2_keys = [
    'double_stream_modulation_img.lin.weight',
    'double_stream_modulation_txt.lin.weight',
    'single_stream_modulation.lin.weight',
    'double_blocks.0.img_attn.qkv.weight',
    'double_blocks.0.img_mlp.0.weight',
    'single_blocks.0.attn.to_q.weight',
    'img_in.weight', 'txt_in.weight',
    'time_in.in_layer.weight',
]

# Tест: ключи FLUX.1 (dev)
test_flux_keys = [
    'double_blocks.0.img_mod.lin.weight',
    'double_blocks.0.txt_mod.lin.weight',
    'single_blocks.0.modulation.lin.weight',
    'double_blocks.0.img_attn.qkv.weight',
    'guidance_in.in_layer.weight',
]

# Tест: ключи FLUX2 diffusers
test_flux2_diffusers_keys = [
    'transformer_blocks.0.attn.to_q.weight',
    'single_transformer_blocks.0.attn.to_q.weight',
    'double_stream_modulation_img.linear.weight',
    'double_stream_modulation_txt.linear.weight',
    'single_stream_modulation.linear.weight',
    'img_in.weight', 'txt_in.weight',
    'context_embedder.weight',
]

def test_keys(name, keys):
    hdr = {k: {'dtype': 'BF16', 'data_offsets': [0, 4], 'shape': [64]} for k in keys}
    suffixes, shapes = fingerprint(hdr)
    mt = detect_from_fingerprint(suffixes, shapes)
    mod_suffixes = [s for s in suffixes if any(x in s for x in ['txtfusion', 'modulation', 'guidance', 'img_mod', 'txt_mod', 'mod.', 'context_embedder'])]
    print(f"{name:25s} -> {mt:10s}  mod_keys={mod_suffixes[:5]}")

test_keys("KREA2 checkpoint", test_krea2_keys)
test_keys("FLUX2 FP8 (BFL)", test_flux2_keys)
test_keys("FLUX.1 (dev)", test_flux_keys)
test_keys("FLUX2 diffusers", test_flux2_diffusers_keys)
