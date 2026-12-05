import re
from .tokenizer import count_tokens


def truncate_prompt_smart(text: str, tokenizer, max_tokens: int = 77) -> tuple[str, bool]:
    """
    Обрезает промпт до max_tokens контентных токенов.
    Оставляет место для BOS/EOS (max_tokens включает их).
    
    Args:
        text: Исходный текст
        tokenizer: Токенизатор
        max_tokens: Максимум токенов ВКЛЮЧАЯ BOS/EOS (обычно 77)
        
    Returns:
        (truncated_text, was_truncated)
    """
    if not text:
        return text, False
    
    # Считаем контентные токены (без special)
    token_count = count_tokens(tokenizer, text)
    max_content = max_tokens - 2  # BOS + EOS
    
    if token_count <= max_content:
        return text, False
    
    # Более точный метод: обрезаем токены через токенизатор
    tokens = tokenizer.encode(text, add_special_tokens=False)
    truncated_tokens = tokens[:max_content]
    truncated_text = tokenizer.decode(truncated_tokens, skip_special_tokens=True)
    return truncated_text.strip(), True
