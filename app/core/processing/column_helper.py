import pandas as pd # type: ignore
import re
from collections import defaultdict
from typing import Optional


def clean_col_name(col_name: str) -> str:
    """
    Очищает имя колонки для безопасного использования в patsy/statsmodels.

    Выполняет следующие шаги:
    1. Заменяет спецсимволы на '_'.
    2. Удаляет кавычки.
    3. Нормализует последовательные подчеркивания.
    4. Добавляет префикс 'C_', если имя начинается с цифры.
    5. Добавляет суффикс '_var', если имя совпадает с ключевым словом Python.
    6. Генерирует имя для пустых строк на основе хеша.
    7. Усекает слишком длинные имена, добавляя хеш-суффикс.

    Args:
        col_name (str): Исходное имя колонки.

    Returns:
        str: Очищенное имя колонки.
    """
    if not isinstance(col_name, str):
        col_name = str(col_name)

    # 1. Замена специальных символов
    cleaned = re.sub(r'[ \[\]\(\)\-\?%\/\.,:]', '_', str(col_name))    
    
    # 2. Удаление кавычек
    cleaned = cleaned.replace('\"', '').replace("\'", "")
    
    # 3. Нормализация подчеркиваний
    cleaned = re.sub(r'_+', '_', cleaned).strip('_')
    
    # 4. Обработка имен, начинающихся с цифры
    if cleaned and cleaned[0].isdigit():
        cleaned = 'C_' + cleaned
    
    # 5. Предотвращение конфликтов с ключевыми словами Python
    # Расширенный список ключевых слов, которые могут конфликтовать в patsy/statsmodels
    keywords = {
        'Intercept', 'True', 'False', 'None', 'if', 'else', 'for', 'while',
        'and', 'or', 'not', 'in', 'is', 'lambda', 'def', 'class', 'return',
        'yield', 'try', 'except', 'finally', 'with', 'as', 'import', 'from',
        'global', 'nonlocal', 'assert', 'del', 'pass', 'break', 'continue',
        'C', 'I', 'Q', ' группы', # 'C' также используется patsy для категориальных
    }
    if cleaned in keywords:
        cleaned += '_var'
        
    # 6. Обработка потенциально пустых имен
    if not cleaned:
        # Генерируем имя на основе хеша, если имя стало пустым
        cleaned = f'unnamed_col_{hash(col_name)}'
        
    # 7. Ограничение максимальной длины имени
    max_len = 100  # Максимальная желаемая длина имени
    if len(cleaned) > max_len:
        hash_part = str(hash(col_name))[-6:] # Берем последние 6 символов хеша
        # Обрезаем и добавляем хеш, оставляя место для '_' + hash_part
        cleaned = cleaned[:max_len - len(hash_part) - 1] + '_' + hash_part
        
    return cleaned
    



def identify_column_roles(
    df: pd.DataFrame,
    target_variable_name: str,
    shop_names_config_param: dict[str, str],
    popularity_pattern_re_param: str,
    trendiness_pattern_re_param: str,
    queue_pattern_re_param: str, # Позволяем передавать конфиг явно
    original_target_name: 'Optional[str]' = None,
    df_name: str = ""
) -> tuple:
    """
    Универсальная функция для идентификации ролей колонок в DataFrame.

    Сканирует все колонки и на основе регулярных выражений и имени в квадратных
    скобках `[ShopName]` классифицирует их как:
    - Прокси-переменные (популярность, трендовость, очереди).
    - Специфичные атрибуты кофейни (все остальное, связанное с кофейней).
    - Демографические признаки (все, что не связано с кофейней).

    Args:
        df (pd.DataFrame): Входной DataFrame.
        target_variable_name (str): Имя целевой переменной.
        shop_names_config_param (dict): Конфигурация имен кофеен.
        popularity_pattern_re_param (str): Регулярное выражение для популярности.
        trendiness_pattern_re_param (str): Регулярное выражение для трендовости.
        queue_pattern_re_param (str): Регулярное выражение для очередей.
        ...

    Returns:
        tuple: Кортеж, содержащий:
            - identified_shops_list: Список уникальных имен кофеен.
            - all_proxy_cols_list: Список всех прокси-колонок.
            - proxy_col_groups_dict: Словарь прокси по типу и кофейням.
            - shop_specific_attributes_dict: Словарь атрибутов по кофейням.
            - demographic_cols_list: Список демографических колонок.
    """

    cols_popularity = defaultdict(list)
    cols_trendiness = defaultdict(list)
    cols_queues = defaultdict(list)
    all_proxy_cols_list = []
    coffee_shops_found_from_cols = set()
    shop_specific_attributes_dict = defaultdict(list)
    demographic_cols_list = []

    if df is None or df.empty:
        return [], [], defaultdict(lambda: defaultdict(list)), defaultdict(list), []

    for col in df.columns:
        if col == target_variable_name or \
           (original_target_name and col == original_target_name):
            continue
        
        # Главная логика: ищем имя в квадратных скобках, чтобы понять, относится ли колонка к кофейне
        match_shop_in_col = re.search(r'\[(.*?)\]', col)
        shop_name_from_col = None
        is_shop_related_column = False

        if match_shop_in_col:
            is_shop_related_column = True
            shop_name_raw = match_shop_in_col.group(1).strip()
            for config_shop_key, config_shop_value in shop_names_config_param.items():
                if config_shop_key in shop_name_raw.lower() or \
                   config_shop_value == shop_name_raw:
                    shop_name_from_col = config_shop_value
                    break
        
        if shop_name_from_col:
            coffee_shops_found_from_cols.add(shop_name_from_col)
            is_proxy_col = False
            # Если нашли кофейню, проверяем, является ли колонка прокси-переменной
            if re.search(popularity_pattern_re_param, col, re.IGNORECASE):
                cols_popularity[shop_name_from_col].append(col)
                is_proxy_col = True
            elif re.search(trendiness_pattern_re_param, col, re.IGNORECASE):
                cols_trendiness[shop_name_from_col].append(col)
                is_proxy_col = True
            elif re.search(queue_pattern_re_param, col, re.IGNORECASE):
                cols_queues[shop_name_from_col].append(col)
                is_proxy_col = True

            if is_proxy_col:
                all_proxy_cols_list.append(col)
            else:
                # Если колонка относится к кофейне, но не является прокси, это специфичный атрибут
                shop_specific_attributes_dict[shop_name_from_col].append(col)
        
        elif not is_shop_related_column:
            # Если колонка не относится ни к одной кофейне, это демография
            demographic_cols_list.append(col)
            
    identified_shops_list = sorted(list(coffee_shops_found_from_cols))
    
    proxy_col_groups_dict = defaultdict(lambda: defaultdict(list))
    proxy_col_groups_dict['popularity'] = cols_popularity
    proxy_col_groups_dict['trendiness'] = cols_trendiness
    proxy_col_groups_dict['queues'] = cols_queues

    final_shop_specific_attributes_dict = defaultdict(list)
    for shop_name, attrs in shop_specific_attributes_dict.items():
        final_shop_specific_attributes_dict[shop_name] = [
            attr for attr in attrs if attr not in all_proxy_cols_list
        ]

    return (identified_shops_list, 
            all_proxy_cols_list, 
            proxy_col_groups_dict, 
            final_shop_specific_attributes_dict, 
            demographic_cols_list)
