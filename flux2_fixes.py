"""Фиксы Flux2KleinPipeline без правки site-packages. Вызывать после создания pipe."""
import torch

MIN_TXT = 512    # как в ComfyUI: min_length=512
MAX_TXT = 4096   # потолок вместо 512; 


def _qwen3_embeds_dynamic(text_encoder, tokenizer, prompt, dtype=None, device=None,
                          max_sequence_length=512, hidden_states_layers=(9, 18, 27)):
    cap = MAX_TXT if max_sequence_length <= MIN_TXT else max_sequence_length
    dtype = text_encoder.dtype if dtype is None else dtype
    device = text_encoder.device if device is None else device
    prompt = [prompt] if isinstance(prompt, str) else prompt

    encs = []
    for p in prompt:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        encs.append(tokenizer(text, return_tensors="pt", padding=False,
                              truncation=True, max_length=cap))

    target = max(MIN_TXT, max(e["input_ids"].shape[1] for e in encs))  # динамика, без_cut
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643
    left = getattr(tokenizer, "padding_side", "right") == "left"

    ids_all, mask_all = [], []
    for e in encs:
        ids, mask = e["input_ids"], e["attention_mask"]
        pad = target - ids.shape[1]
        if pad:
            pi, pm = ids.new_full((1, pad), pad_id), mask.new_zeros((1, pad))
            ids, mask = (torch.cat([pi, ids], 1), torch.cat([pm, mask], 1)) if left \
                   else (torch.cat([ids, pi], 1), torch.cat([mask, pm], 1))
        ids_all.append(ids); mask_all.append(mask)

    te_dev = next(text_encoder.parameters()).device
    out = text_encoder(input_ids=torch.cat(ids_all, 0).to(te_dev),
                       attention_mask=torch.cat(mask_all, 0).to(te_dev),
                       output_hidden_states=True, use_cache=False)
    out = torch.stack([out.hidden_states[k] for k in hidden_states_layers], 1)
    out = out.to(dtype=dtype, device=device)
    b, c, l, h = out.shape
    return out.permute(0, 2, 1, 3).reshape(b, l, c * h)


def apply_flux2_fixes(pipe, spy=True):
    pipe._get_qwen3_prompt_embeds = _qwen3_embeds_dynamic  # перекрывает staticmethod
    if spy:
        _chat = pipe.tokenizer.apply_chat_template
        def _spy(*a, **kw):
            r = _chat(*a, **kw)
            if isinstance(r, str):
                print("[PROMPT → TE]", repr(r))
            return r
        pipe.tokenizer.apply_chat_template = _spy
    print(f"[flux2_fixes] 512-cut OFF: min {MIN_TXT} / cap {MAX_TXT}, spy={spy}")
