class _DynamicArgs:
    def __init__(self):
        self.ref_latents = []
        self.krea2 = False
    def get(self, k, d=None):
        return getattr(self, k, d)
dynamic_args = _DynamicArgs()
