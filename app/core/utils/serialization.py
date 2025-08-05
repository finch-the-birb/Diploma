import json
import numpy as np
import pandas as pd
from typing import Any
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from statsmodels.discrete.discrete_model import L1MultinomialResultsWrapper, MultinomialResultsWrapper, MultinomialResults

class NpEncoder(json.JSONEncoder):
    """
    Кастомный JSON-энкодер для обработки типов NumPy, pandas и других объектов.
    
    Наследуется от `json.JSONEncoder` и переопределяет метод `default`
    для корректной сериализации типов, которые стандартный JSON-энкодер
    не поддерживает.
    """

    def default(self, o: Any) -> Any:
        """
        Переопределенный метод для обработки несериализуемых по умолчанию объектов.

        Args:
            o (Any): Объект для сериализации.

        Returns:
            Any: Сериализуемое представление объекта.
        """
        # Обработка числовых типов NumPy
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.floating): return float(o)
        # Обработка массивов NumPy
        if isinstance(o, np.ndarray): return o.tolist()
        # Обработка временных меток pandas
        if isinstance(o, pd.Timestamp): return o.isoformat()
        # Обработка пропущенных значений pandas
        if pd.isna(o): return None

        # Обработка несериализуемых объектов из sklearn и statsmodels.
        # Вместо того чтобы вызывать ошибку, мы заменяем их на строковую заглушку.
        # Это полезно при логировании или сохранении структуры артефактов,
        # где сами объекты не нужны, а только их наличие и тип.
        if isinstance(o, (StandardScaler, SimpleImputer, PCA, 
                           L1MultinomialResultsWrapper, MultinomialResultsWrapper, MultinomialResults)):
            return f"Object_{type(o).__name__}" # Placeholder для несериализуемых объектов
        
        # Для всех остальных типов используется стандартное поведение родительского класса.
        return super(NpEncoder, self).default(o)