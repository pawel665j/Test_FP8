import torch
import re
from typing import Dict, Tuple
from .tokenizer import count_tokens

def _clean_prompt(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'\(([^():]+):[\d.]+\)', r'\1', text)
    text = re.sub(r'\(+([^()]+)\)+', r'\1', text)
    text = re.sub(r'\[([^\]]+)\]', r'\1', text)
    return ' '.join(text.split())

def _split_for_dual_encoder(text: str, tokenizer, max_tokens: int = 77) -> Tuple[str, str]:
    """
    Разбивает текст для SDXL dual encoder.
    
    SDXL имеет два энкодера:
    - text_encoder (CLIP-L): 77 токенов
    - text_encoder_2 (CLIP-G): 77 токенов
    
    Логика:
    - ≤77 токенов: оба энкодера получают ВЕСЬ промпт
    - >77 токенов: CLIP-L получает первые 77, CLIP-G получает следующие 77 (макс 154)
    - >154 токенов: обрезаем до 154, CLIP-L = первые 77, CLIP-G = следующие 77
    
    Returns:
        (prompt_for_clip_l, prompt_for_clip_g)
    """
    if not text:
        return "", ""
    
    tokens = tokenizer.encode(text, add_special_tokens=False)
    total = len(tokens)
    
    if total <= max_tokens:
        # Короткий промпт — оба энкодера получают всё
        return text, ""
    
    # Длинный промпт — разбиваем на две части по 77
    first_tokens = tokens[:max_tokens]
    first_part = tokenizer.decode(first_tokens, skip_special_tokens=True)
    
    second_tokens = tokens[max_tokens:max_tokens * 2]
    second_part = tokenizer.decode(second_tokens, skip_special_tokens=True) if second_tokens else ""
    
    return first_part, second_part

def create_sdxl_embeddings(prompt, negative_prompt, text_encoder1, text_encoder2,
                           tokenizer1, tokenizer2, dtype, clip_skip, do_cfg):
    from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import StableDiffusionXLPipeline

    prompt = _clean_prompt(prompt)
    negative_prompt = _clean_prompt(negative_prompt)

    # Разбиваем для CLIP-L (tokenizer1)
    prompt_clip_l, prompt_clip_g = _split_for_dual_encoder(prompt, tokenizer1, 77)
    
    # Если промпт короткий (≤77) — prompt_clip_g пустой, используем prompt_clip_l для обоих
    if not prompt_clip_g:
        prompt_clip_g = prompt_clip_l
    
    # Проверяем tokenizer2 (CLIP-G) — если он токенизирует иначе, разбиваем отдельно
    tokens_t2_total = count_tokens(tokenizer2, prompt)
    if tokens_t2_total > 77:
        # CLIP-G видит промпт иначе — разбиваем отдельно для него
        _, prompt_clip_g_t2 = _split_for_dual_encoder(prompt, tokenizer2, 77)
        if prompt_clip_g_t2:
            prompt_clip_g = prompt_clip_g_t2
    
    print(f"  [SDXL] CLIP-L: '{prompt_clip_l[:50]}...' ({count_tokens(tokenizer1, prompt_clip_l)} tokens)")
    print(f"  [SDXL] CLIP-G: '{prompt_clip_g[:50]}...' ({count_tokens(tokenizer2, prompt_clip_g)} tokens)")

    # Негативный промпт
    neg_clip_l, neg_clip_g = "", ""
    if do_cfg and negative_prompt:
        neg_clip_l, neg_clip_g = _split_for_dual_encoder(negative_prompt, tokenizer1, 77)
        if not neg_clip_g:
            neg_clip_g = neg_clip_l
        
        # Проверяем tokenizer2 для негатива
        neg_tokens_t2 = count_tokens(tokenizer2, negative_prompt)
        if neg_tokens_t2 > 77:
            _, neg_clip_g_t2 = _split_for_dual_encoder(negative_prompt, tokenizer2, 77)
            if neg_clip_g_t2:
                neg_clip_g = neg_clip_g_t2
        
        print(f"  [SDXL] Neg CLIP-L: '{neg_clip_l[:40]}...' ({count_tokens(tokenizer1, neg_clip_l)} tokens)")
        print(f"  [SDXL] Neg CLIP-G: '{neg_clip_g[:40]}...' ({count_tokens(tokenizer2, neg_clip_g)} tokens)")

    class FakePipe:
        def __init__(self, te1, te2, tok1, tok2, device):
            self.text_encoder = te1
            self.text_encoder_2 = te2
            self.tokenizer = tok1
            self.tokenizer_2 = tok2
            self.device = device
            self.text_encoder_1 = te1

    device = next(text_encoder1.parameters()).device
    fake_pipe = FakePipe(text_encoder1, text_encoder2, tokenizer1, tokenizer2, device)

    with torch.no_grad():
        prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds = \
            StableDiffusionXLPipeline.encode_prompt(
                fake_pipe,
                prompt=prompt_clip_l,
                prompt_2=prompt_clip_g,
                negative_prompt=neg_clip_l if do_cfg else "",
                negative_prompt_2=neg_clip_g if do_cfg else "",
                device=device,
                num_images_per_prompt=1,
            )
    result = {
        "prompt_embeds": prompt_embeds.to(dtype),
        "pooled_prompt_embeds": pooled_prompt_embeds.to(dtype),
    }
    if do_cfg and negative_prompt:
        result["negative_prompt_embeds"] = negative_prompt_embeds.to(dtype)
        result["negative_pooled_prompt_embeds"] = negative_pooled_prompt_embeds.to(dtype)
    return result
