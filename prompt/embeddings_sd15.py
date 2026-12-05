"""
Создание эмбеддингов для SD 1.5 с поддержкой длинных промптов (до 154+ токенов).

Логика:
- ≤75 контентных токенов: возвращаем строки (pipe сам сделает embeddings)
- >75 контентных токенов: разбиваем на чанки по 75, weighted averaging embeddings

Важно: НЕ создаём embeddings для коротких промптов — это лишняя работа.
Важно: НЕ усредняем embeddings пустых чанков.
"""
import torch
import re
from typing import Dict, List
from .tokenizer import count_tokens, SD15_MAX_LENGTH
from .chunking import chunk_prompt
from .averaging import weighted_average_embeddings, calculate_chunk_weights
from .utils import get_encoder_device


def _clean_webui_weights(text: str) -> str:
    """Убирает WebUI-веса (word:1.4), [word], ((word)) перед токенизацией."""
    if not text:
        return text
    text = re.sub(r'\(([^():]+):[\d.]+\)', r'\1', text)
    text = re.sub(r'\(+([^()]+)\)+', r'\1', text)
    text = re.sub(r'\[([^\]]+)\]', r'\1', text)
    text = ' '.join(text.split())
    return text


def create_sd15_embeddings(prompt: str, negative_prompt: str, text_encoder, tokenizer,
                           dtype: torch.dtype, clip_skip: int, do_cfg: bool) -> Dict[str, torch.Tensor]:
    """
    Создаёт embeddings для SD 1.5.
    
    Returns:
        Dict с prompt_embeds и negative_prompt_embeds (тензоры).
        Если промпт короткий — НЕ вызывай эту функцию, передавай строки напрямую.
    """
    device = get_encoder_device(text_encoder)
    
    # Очищаем от WebUI-весов
    prompt = _clean_webui_weights(prompt)
    negative_prompt = _clean_webui_weights(negative_prompt)

    def _encode(text: str):
        token_count = count_tokens(tokenizer, text)
        max_content = SD15_MAX_LENGTH - 2  # 75
        
        if token_count <= max_content:
            # Короткий промпт — стандартная генерация (не должно сюда попадать при правильном routing)
            return _encode_chunk(text, text_encoder, tokenizer, device, dtype, clip_skip)
        
        # Длинный промпт — чанкинг + weighted averaging
        chunks = chunk_prompt(text, tokenizer, max_length=SD15_MAX_LENGTH, respect_break=True)
        
        # Фильтруем пустые чанки
        chunks = [c for c in chunks if c.strip()]
        
        if not chunks:
            # Fallback на пустой промпт
            return _encode_chunk("", text_encoder, tokenizer, device, dtype, clip_skip)
        
        if len(chunks) == 1:
            # Один чанк после разбиения — просто кодируем
            return _encode_chunk(chunks[0], text_encoder, tokenizer, device, dtype, clip_skip)
        
        print(f"  [SD15] Long prompt: {token_count} tokens -> {len(chunks)} chunk(s), weighted averaging")
        
        embeds_list = []
        for i, chunk in enumerate(chunks):
            emb = _encode_chunk(chunk, text_encoder, tokenizer, device, dtype, clip_skip)
            embeds_list.append(emb)
            print(f"    Chunk {i+1}/{len(chunks)}: {chunk[:60]}{'...' if len(chunk) > 60 else ''}")
        
        # Weighted averaging: первый чанк важнее (основное описание)
        weights = calculate_chunk_weights(len(chunks), strategy="weighted")
        averaged = weighted_average_embeddings(embeds_list, weights, dtype)
        print(f"  [SD15] Weighted averaged {len(embeds_list)} chunks -> {averaged.shape}")
        return averaged

    result = {"prompt_embeds": _encode(prompt)}
    if do_cfg and negative_prompt:
        result["negative_prompt_embeds"] = _encode(negative_prompt)
    return result


def _encode_chunk(text: str, text_encoder, tokenizer, device, dtype, clip_skip):
    """Кодирует один чанк в embeddings."""
    inputs = tokenizer(text, padding="max_length", max_length=SD15_MAX_LENGTH,
                       truncation=True, return_tensors="pt")
    ids = inputs.input_ids.to(device)
    mask = inputs.attention_mask.to(device)
    with torch.no_grad():
        outputs = text_encoder(ids, attention_mask=mask, output_hidden_states=True)
    if clip_skip > 1:
        hidden = outputs.hidden_states[-clip_skip]
        if hasattr(text_encoder, 'text_model') and hasattr(text_encoder.text_model, 'final_layer_norm'):
            hidden = text_encoder.text_model.final_layer_norm(hidden)
    else:
        hidden = outputs.last_hidden_state
    return hidden.to(dtype)
