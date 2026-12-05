def repeat_kv_for_gqa(k, v, heads, dim=1):
    n_kv = k.shape[dim]
    if n_kv == heads:
        return k, v
    n_rep = heads // n_kv
    def rep(x):
        shape = list(x.shape)
        e = x.unsqueeze(dim + 1)
        exp = list(e.shape)
        exp[dim + 1] = n_rep
        e = e.expand(exp)
        out = list(shape)
        out[dim] = heads
        return e.reshape(out)
    return rep(k), rep(v)
