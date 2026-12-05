import torch
from typing import Optional, Dict, Any


def format_tensor_info(tensor: torch.Tensor) -> str:
    return f"shape={'x'.join(map(str, tensor.shape))}, dtype={tensor.dtype}, device={tensor.device}"


def log_embeddings_info(embeddings: Dict[str, torch.Tensor]) -> str:
    lines = ["Embeddings info:"]
    for k, v in embeddings.items():
        lines.append(f"  {k}: {format_tensor_info(v)}")
    return "\n".join(lines)


def get_encoder_device(encoder) -> torch.device:
    try:
        return next(encoder.parameters()).device
    except StopIteration:
        return torch.device("cpu")
