"""convert_diffusers_mmdit — local stub in S:\test, no forge dependency."""


def convert_diffusers_mmdit(state_dict, prefix=""):
    """Convert diffusers MMDIT state dict to forge format.
    
    If no matching keys found, returns None.
    """
    diffusers_keys = [
        "joint_attention_blocks",
        "single_attention_blocks",
        "context_embedder",
        "x_embedder",
        "y_embedder",
        "t_embedder",
        "final_layer",
    ]
    
    has_diffusers = any(k in state_dict for k in diffusers_keys)
    
    if not has_diffusers:
        return None
    
    converted = {}
    for k, v in state_dict.items():
        new_key = k
        if new_key.startswith("joint_attention_blocks"):
            new_key = new_key.replace("joint_attention_blocks", "double_transformer_blocks", 1)
        elif new_key.startswith("single_attention_blocks"):
            new_key = new_key.replace("single_attention_blocks", "single_transformer_blocks", 1)
        converted[new_key] = v
    
    return converted
