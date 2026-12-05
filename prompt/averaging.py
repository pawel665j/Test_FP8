"""
Модуль усреднения эмбеддингов промптов.
Используется для обработки длинных промптов в SD 1.5 (chunking + averaging).
Также поддерживает weighted averaging для будущего weighting модуля.
"""
import torch
from typing import List, Optional, Tuple


def average_embeddings(
    embeddings_list: List[torch.Tensor],
    dtype: torch.dtype = torch.float16
) -> torch.Tensor:
    """
    Усредняет список эмбеддингов от чанков промпта.
    
    Используется для SD 1.5 с длинными промптами:
    1. Промпт разбивается на чанки по 75 токенов
    2. Каждый чанк кодируется в эмбеддинги
    3. Эмбеддинги усредняются
    
    Args:
        embeddings_list: Список тензоров shape: (1, 77, hidden_size)
        dtype: Целевой тип данных
        
    Returns:
        Усреднённые эмбеддинги shape: (1, 77, hidden_size)
        
    Raises:
        ValueError: Если список пуст
    """
    if not embeddings_list:
        raise ValueError("Список эмбеддингов пуст — нечего усреднять")
    
    if len(embeddings_list) == 1:
        return embeddings_list[0].to(dtype)
    
    # Проверяем, что все эмбеддинги одинаковой формы
    first_shape = embeddings_list[0].shape
    for i, emb in enumerate(embeddings_list[1:], 1):
        if emb.shape != first_shape:
            raise ValueError(
                f"Несовпадение форм эмбеддингов: "
                f"chunk[0]={first_shape}, chunk[{i}]={emb.shape}"
            )
    
    # Стек эмбеддингов: (N, 1, 77, hidden_size)
    stacked = torch.stack(embeddings_list, dim=0)
    
    # Усредняем по первому измерению (по чанкам)
    averaged = stacked.mean(dim=0)  # (1, 77, hidden_size)
    
    return averaged.to(dtype)


def weighted_average_embeddings(
    embeddings_list: List[torch.Tensor],
    weights: List[float],
    dtype: torch.dtype = torch.float16
) -> torch.Tensor:
    """
    Взвешенное усреднение эмбеддингов.
    
    Используется когда разные чанки имеют разную важность
    (например, первый чанк с основным описанием важнее второго).
    
    Args:
        embeddings_list: Список тензоров shape: (1, 77, hidden_size)
        weights: Веса для каждого чанка (должны быть > 0)
        dtype: Целевой тип данных
        
    Returns:
        Взвешенные усреднённые эмбеддинги shape: (1, 77, hidden_size)
        
    Raises:
        ValueError: Если список пуст или длины не совпадают
    """
    if not embeddings_list:
        raise ValueError("Список эмбеддингов пуст")
    
    if len(embeddings_list) != len(weights):
        raise ValueError(
            f"Несовпадение длин: {len(embeddings_list)} эмбеддингов, "
            f"{len(weights)} весов"
        )
    
    if len(embeddings_list) == 1:
        return embeddings_list[0].to(dtype)
    
    # Нормализуем веса (чтобы сумма = 1)
    total_weight = sum(weights)
    if total_weight == 0:
        raise ValueError("Сумма весов равна нулю")
    
    normalized_weights = [w / total_weight for w in weights]
    
    # Взвешенная сумма
    result = None
    for emb, weight in zip(embeddings_list, normalized_weights):
        weighted_emb = emb * weight
        if result is None:
            result = weighted_emb
        else:
            result = result + weighted_emb
    
    return result.to(dtype)


def get_averaging_strategy(model_type: str) -> str:
    """
    Возвращает стратегию усреднения для типа модели.
    
    Args:
        model_type: "sd15" или "sdxl"
        
    Returns:
        Название стратегии
    """
    if model_type == "sd15":
        return "mean"  # Простое усреднение для SD 1.5
    elif model_type == "sdxl":
        return "weighted"  # Взвешенное для SDXL (первый чанк важнее)
    else:
        return "mean"


def calculate_chunk_weights(
    num_chunks: int,
    strategy: str = "mean"
) -> List[float]:
    """
    Рассчитывает веса для чанков в зависимости от стратегии.
    
    Args:
        num_chunks: Количество чанков
        strategy: "mean" (равные веса) или "weighted" (убывающие)
        
    Returns:
        Список весов
    """
    if num_chunks <= 0:
        return []
    
    if strategy == "mean":
        # Равные веса
        return [1.0] * num_chunks
    
    elif strategy == "weighted":
        # Убывающие веса: первый чанк самый важный
        # Формула: weight[i] = 1.0 / (i + 1)
        weights = [1.0 / (i + 1) for i in range(num_chunks)]
        return weights
    
    else:
        return [1.0] * num_chunks


def validate_embeddings_for_averaging(
    embeddings_list: List[torch.Tensor]
) -> Tuple[bool, str]:
    """
    Проверяет, можно ли усреднить список эмбеддингов.
    
    Args:
        embeddings_list: Список тензоров
        
    Returns:
        Tuple: (is_valid, error_message)
    """
    if not embeddings_list:
        return False, "Список эмбеддингов пуст"
    
    first_shape = embeddings_list[0].shape
    
    for i, emb in enumerate(embeddings_list[1:], 1):
        if emb.shape != first_shape:
            return False, (
                f"Несовпадение форм: chunk[0]={first_shape}, "
                f"chunk[{i}]={emb.shape}"
            )
        
        # Проверяем на NaN и Inf
        if torch.isnan(emb).any():
            return False, f"chunk[{i}] содержит NaN"
        
        if torch.isinf(emb).any():
            return False, f"chunk[{i}] содержит Inf"
    
    return True, "OK"
