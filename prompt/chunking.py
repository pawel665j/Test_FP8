"""
Модуль разбиения промптов на чанки.
Разбивает длинные промпты на части, которые помещаются в лимит токенов.
Поддерживает BREAK маркеры и логические границы.
"""
from typing import List, Tuple
from .tokenizer import count_tokens


def chunk_prompt(
    prompt: str,
    tokenizer,
    max_length: int = 77,
    respect_break: bool = True
) -> List[str]:
    """
    Разбивает промпт на чанки по max_length токенов.
    
    Args:
        prompt: Исходный промпт
        tokenizer: CLIPTokenizer из diffusers/transformers
        max_length: Максимальное количество токенов (77 для SDXL, 77 для SD 1.5)
        respect_break: Учитывать BREAK маркеры как явные границы
        
    Returns:
        Список чанков (строк)
    """
    if not prompt or not tokenizer:
        return [""]
    
    # Шаг 1: Разбиваем по BREAK маркерам (если нужно)
    if respect_break:
        parts = split_by_break(prompt)
    else:
        parts = [prompt]
    
    # Шаг 2: Обрабатываем каждую часть
    chunks = []
    max_content_tokens = max_length - 2  # Вычитаем BOS/EOS
    
    for part in parts:
        part = part.strip()
        if not part:
            continue
        
        # Проверяем, помещается ли часть в лимит
        token_count = count_tokens(tokenizer, part)
        
        if token_count <= max_content_tokens:
            # Помещается целиком
            chunks.append(part)
        else:
            # Нужно разбить на подчанки
            sub_chunks = _split_long_text(part, tokenizer, max_content_tokens)
            chunks.extend(sub_chunks)
    
    return chunks if chunks else [""]


def _split_long_text(
    text: str,
    tokenizer,
    max_tokens: int
) -> List[str]:
    """
    Разбивает длинный текст на чанки, стараясь сохранять логические границы.
    
    Стратегия:
    1. Пробуем разбить по запятым
    2. Если не получается — по пробелам
    3. Если всё равно не получается — по токенам
    
    Args:
        text: Длинный текст
        tokenizer: CLIPTokenizer
        max_tokens: Максимум токенов на чанк
        
    Returns:
        Список чанков
    """
    chunks = []
    remaining = text
    
    while remaining.strip():
        remaining = remaining.strip()
        
        # Проверяем, помещается ли остаток
        if count_tokens(tokenizer, remaining) <= max_tokens:
            chunks.append(remaining)
            break
        
        # Пробуем разбить по запятым
        split_pos = _find_comma_split(remaining, tokenizer, max_tokens)
        
        if split_pos == -1:
            # Не нашли запятую — пробуем по пробелам
            split_pos = _find_space_split(remaining, tokenizer, max_tokens)
        
        if split_pos == -1:
            # Не нашли пробел — разбиваем по токенам
            split_pos = _find_token_split(remaining, tokenizer, max_tokens)
        
        if split_pos > 0:
            chunk = remaining[:split_pos].strip(" ,")
            if chunk:
                chunks.append(chunk)
            remaining = remaining[split_pos:].strip(" ,")
        else:
            # Не смогли разбить — берём весь текст (будет обрезан пайплайном)
            chunks.append(remaining)
            break
    
    return chunks if chunks else [text]


def _find_comma_split(
    text: str,
    tokenizer,
    max_tokens: int
) -> int:
    """
    Ищет позицию разбивки по запятой.
    Возвращает позицию после запятой, или -1 если не найдено.
    """
    # Ищем запятые с конца (чтобы взять максимально длинный чанк)
    last_comma = -1
    
    for i in range(len(text) - 1, -1, -1):
        if text[i] == ',':
            # Проверяем, помещается ли текст до этой запятой (включая запятую)
            candidate = text[:i + 1]
            if count_tokens(tokenizer, candidate) <= max_tokens:
                return i + 1  # Возвращаем позицию после запятой
            # Если не помещается — продолжаем искать запятые ближе к началу
    
    return last_comma


def _find_space_split(
    text: str,
    tokenizer,
    max_tokens: int
) -> int:
    """
    Ищет позицию разбивки по пробелу.
    Возвращает позицию после пробела, или -1 если не найдено.
    """
    last_space = -1
    
    for i in range(len(text) - 1, -1, -1):
        if text[i] == ' ':
            candidate = text[:i]
            if count_tokens(tokenizer, candidate) <= max_tokens:
                return i
            # Если не помещается — продолжаем искать пробелы ближе к началу
    
    return last_space


def _find_token_split(
    text: str,
    tokenizer,
    max_tokens: int
) -> int:
    """
    Разбивает по токенам (последний резерв).
    Возвращает позицию в тексте.
    """
    # Токенизируем
    tokens = tokenizer.encode(text, add_special_tokens=False)
    
    if len(tokens) <= max_tokens:
        return len(text)
    
    # Берём первые max_tokens токенов
    limited_tokens = tokens[:max_tokens]
    
    # Декодируем обратно в текст
    truncated_text = tokenizer.decode(limited_tokens, skip_special_tokens=True)
    
    return len(truncated_text)








def format_chunks_for_display(chunks: List[str]) -> str:
    """Форматирует чанки для отображения в логах."""
    if not chunks:
        return "  [No chunks]"
    
    lines = []
    for i, chunk in enumerate(chunks, 1):
        lines.append(f"  Chunk {i} ({len(chunk)} chars):")
        lines.append(f"    {chunk[:100]}{'...' if len(chunk) > 100 else ''}")
    
    return "\n".join(lines)
