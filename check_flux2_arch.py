"""Совпадает ли архитектура из конфига с весами чекпоинта? (meta device, 0 ГБ)"""
import json
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from diffusers import Flux2Transformer2DModel

CFG = Path("S:/test/models/FLUX.2-klein-9B/transformer/config.json")
CKPT = Path("S:/test/models/checkpoints/flux-2-klein-base-9b-fp8.safetensors")

cfg = {k: v for k, v in json.loads(CFG.read_text("utf-8")).items() if not k.startswith("_")}
with torch.device("meta"):
    model = Flux2Transformer2DModel.from_config(cfg)

want = Counter(tuple(v.shape) for k, v in model.state_dict().items() if k.endswith(".weight"))
with safe_open(str(CKPT), framework="pt") as f:
    have = Counter(tuple(f.get_slice(k).get_shape())
                   for k in f.keys() if k.endswith(".weight"))

print("конфиг:", sum(want.values()), "тензоров | чекпоинт:", sum(have.values()))
print("только в конфиге:  ", (want - have) or "нет")
print("только в чекпоинте:", (have - want) or "нет")
