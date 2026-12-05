try:
    from krea2_edit import (DEFAULT_POSITION, current, fitted_for,
                            ref_position_ids, ref_attn_bias)
except Exception:
    DEFAULT_POSITION = "aligned"
    def current(*a, **k): raise NotImplementedError("txt2img only")
    def fitted_for(*a, **k): return None
    def ref_position_ids(*a, **k): raise NotImplementedError("txt2img only")
    def ref_attn_bias(*a, **k): return None
