import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path
import torch
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler
from transformers import AutoConfig, AutoTokenizer

root = Path("S:/test/models/Krea-2-Turbo-Diffusers")

print(f"Loading from: {root}")
print(f"  model_index.json exists: { (root / 'model_index.json').exists() }")
print(f"  vae/ exists: { (root / 'vae').is_dir() }")
print(f"  text_encoder/ exists: { (root / 'text_encoder').is_dir() }")
print(f"  tokenizer/ exists: { (root / 'tokenizer').is_dir() }")
print(f"  scheduler/ exists: { (root / 'scheduler').is_dir() }")

vae = AutoencoderKLQwenImage.from_pretrained(root, subfolder="vae",
                                            torch_dtype=torch.bfloat16, local_files_only=True)
print(f"  VAE OK: {type(vae).__name__}")

tok = AutoTokenizer.from_pretrained(root, subfolder="tokenizer", local_files_only=True)
print(f"  Tokenizer OK: {type(tok).__name__}")

sch = FlowMatchEulerDiscreteScheduler.from_pretrained(root, subfolder="scheduler", local_files_only=True)
print(f"  Scheduler OK: {type(sch).__name__}")

cfg = AutoConfig.from_pretrained(root / "text_encoder", local_files_only=True)
print(f"  TextEncoder config OK: model_type={cfg.model_type}")

print("\n✅ ALL COMPONENTS LOADED OFFLINE — folder is self-sufficient")
