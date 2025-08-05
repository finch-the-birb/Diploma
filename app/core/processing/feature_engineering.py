import pandas as pd
import numpy as np 
from collections import defaultdict
from typing import Optional, Union, Callable, Any, cast, List, Dict
from sklearn.preprocessing import OrdinalEncoder,OneHotEncoder


def calculate_price_index_pk(
    menu_data: dict[str, dict[str, list[tuple[int, int]]]],
    syrup_prices: dict[str, int]
) -> pd.DataFrame:
    """
    Рассчитывает ценовой индекс (pk) для каждой кофейни.

    Логика основана на усреднении цены за 100 мл по всем основным напиткам
    (американо, капучино, латте) и их вариантам с сиропом (для капучино и латте).

    Args:
        menu_data (dict): Словарь с меню. Ключи - id кофеен, значения - словарь
                          с типами напитков ('americano', 'cappuccino', 'latte'),
                          где каждый тип содержит список кортежей (объем, цена).
                          Пример: {'perehod': {'americano': [(250, 120), ...], ...}}
        syrup_prices (dict): Словарь с ценами на сироп. Ключи - id кофеен,
                             значения - цена сиропа.

    Returns:
        pd.DataFrame: DataFrame с одной колонкой 'pk' и индексами-id кофеен.
    """
    price_indices: dict[str, float] = {}
    for shop_key, drinks_for_shop in menu_data.items():
        if shop_key not in syrup_prices:
            price_indices[shop_key] = np.nan
            continue

        syrup_price = syrup_prices[shop_key]
        shop_avg_prices_100ml_for_all_drink_types: list[Union[float, np.floating[Any]]] = []


        for drink_type in ['americano', 'cappuccino', 'latte']:
            if drink_type in drinks_for_shop and drinks_for_shop[drink_type]:
                # 1. Цены без сиропа (для всех напитков)
                # Рассчитываем цену за 100мл для каждого варианта объема
                prices_clean = [
                    (price / volume) * 100
                    for volume, price in drinks_for_shop[drink_type] if volume > 0
                ]
                # Усредняем цены за 100мл для данного типа напитка
                if prices_clean:
                    shop_avg_prices_100ml_for_all_drink_types.append(np.mean(prices_clean))
                else:
                    shop_avg_prices_100ml_for_all_drink_types.append(np.nan)

                # 2. Цены с сиропом (только для капучино и латте)
                if drink_type in ['cappuccino', 'latte']:
                    prices_with_syrup = [
                        ((price + syrup_price) / volume) * 100
                        for volume, price in drinks_for_shop[drink_type] if volume > 0
                    ]
                    if prices_with_syrup:
                        shop_avg_prices_100ml_for_all_drink_types.append(np.mean(prices_with_syrup))
                    else:
                        shop_avg_prices_100ml_for_all_drink_types.append(np.nan)
            else:
                # Если напитка нет в меню, добавляем NaN, чтобы не искажать среднее
                shop_avg_prices_100ml_for_all_drink_types.append(np.nan)
                if drink_type in ['cappuccino', 'latte']: # И для его гипотетического варианта с сиропом
                    shop_avg_prices_100ml_for_all_drink_types.append(np.nan)

        # Финальный индекс (pk) - это среднее всех средних цен за 100мл, игнорируя пропуски
        arr = np.array(shop_avg_prices_100ml_for_all_drink_types, dtype=float)
        final_pk_index: float = np.nanmean(arr).item() if np.any(~np.isnan(arr)) else np.nan
        price_indices[shop_key] = final_pk_index

    return pd.DataFrame.from_dict(price_indices, orient='index', columns=['pk'])


def aggregate_popularity_cols(
    df: pd.DataFrame,
    cols_list: list[str],
    use_log_transform: bool = False,
    value_to_add_before_log: float = 1.0,
    min_val_for_log: float = 1e-6
) -> pd.Series:
    """
    Агрегирует (усредняет) значения из указанных колонок DataFrame.
    
    Опционально применяет логарифмическое преобразование, предварительно
    обрабатывая данные для численной стабильности (добавляет константу,
    сдвигает отрицательные значения). Пропуски в числовых колонках
    заполняются медианой перед усреднением.

    Args:
        df (pd.DataFrame): Входной DataFrame.
        cols_list (list[str]): Список имен колонок для агрегации.
        use_log_transform (bool): Если True, применить логарифмирование.
        value_to_add_before_log (float): Константа для добавления перед логарифмом.
        min_val_for_log (float): Минимальное значение для аргумента логарифма.

    Returns:
        pd.Series: Серия с агрегированными значениями.
    """
    if not cols_list:
        return pd.Series(np.nan, index=df.index, dtype=float)

    actual_cols_in_df = [col for col in cols_list if col in df.columns]
    if not actual_cols_in_df:
        return pd.Series(np.nan, index=df.index, dtype=float)

    # Копируем подмножество данных и приводим к числовому типу
    subset = df[actual_cols_in_df].copy()

    for col_iter in subset.columns:
        subset[col_iter] = pd.to_numeric(subset[col_iter], errors='coerce')

    # Заполнение пропусков медианой для каждой колонки индивидуально
    for col_iter in subset.columns:
        median_val = subset[col_iter].median()
        if pd.isna(median_val):
            median_val = 0
        subset[col_iter] = subset[col_iter].fillna(median_val)

    # Усреднение по строкам (axis=1)
    aggregated_series = subset.mean(axis=1) # type: ignore

    if use_log_transform:
        if not isinstance(aggregated_series, (pd.Series, np.ndarray)):
            aggregated_series = pd.Series([aggregated_series] * len(df), index=df.index)
        min_current_agg_val = pd.Series(aggregated_series).min()
        if pd.notna(min_current_agg_val) and min_current_agg_val < 0:
            aggregated_series = aggregated_series - min_current_agg_val

        if value_to_add_before_log > 0:
            aggregated_series = aggregated_series + value_to_add_before_log

        aggregated_series = np.clip(aggregated_series, a_min=min_val_for_log, a_max=None)
        aggregated_series = np.log(aggregated_series)

    return pd.Series(aggregated_series, index=df.index)

def apply_aggregation_strategy(
    df_input: pd.DataFrame,
    proxy_groups_dict: dict[str, defaultdict[str, list[str]]],
    shop_names_to_aggregate: list[str],
    clean_name_func: Callable[[str], str],
    include_queues_in_popagg: bool,
    use_log_transform_pop: bool,
    log_addition_const_param: float,
    df_name: str = ""
) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Применяет стратегию агрегации для прокси-переменных для указанных кофеен.

    Эта функция-оркестратор. Она перебирает кофейни, собирает для каждой из них
    список прокси-переменных (популярность, трендовость и опционально очереди)
    и вызывает `aggregate_popularity_cols` для создания единого признака `PopAgg`.

    Args:
        df_input (pd.DataFrame): Входной DataFrame.
        proxy_groups_dict (dict): Словарь из `identify_column_roles` с группами прокси-колонок.
        shop_names_to_aggregate (list[str]): Список ОРИГИНАЛЬНЫХ имен кофеен для агрегации.
        clean_name_func (Callable[[str], str]): Функция для очистки имен.
        include_queues_in_popagg (bool): Включать ли переменные очередей в PopAgg.
        use_log_transform_pop (bool): Применять ли логарифм к PopAgg.
        log_addition_const_param (float): Константа для добавления перед логарифмом.
        df_name (str, optional): Имя DataFrame для отладочных сообщений.

    Returns:
        tuple:
            - pd.DataFrame: DataFrame с добавленными агрегированными колонками.
            - dict: Карта {оригинальное имя кофейни: имя агрегированной колонки}.
    """
    if df_input is None or df_input.empty:
        return df_input, {}

    df_processed = df_input.copy()
    aggregated_cols_map: dict[str, str] = {}

    if not shop_names_to_aggregate:
        return df_processed, aggregated_cols_map

    cols_pop = proxy_groups_dict.get('popularity', defaultdict(list))
    cols_trend = proxy_groups_dict.get('trendiness', defaultdict(list))
    cols_q = proxy_groups_dict.get('queues', defaultdict(list))

    for shop_original_name in shop_names_to_aggregate:
        current_shop_proxy_columns: list[str] = []

        # Собираем все прокси-колонки для текущей кофейни
        current_shop_proxy_columns.extend(cols_pop.get(shop_original_name, []))
        current_shop_proxy_columns.extend(cols_trend.get(shop_original_name, []))

        if include_queues_in_popagg:
            current_shop_proxy_columns.extend(cols_q.get(shop_original_name, []))

        current_shop_proxy_columns = sorted(list(set(current_shop_proxy_columns)))
        current_shop_proxy_columns = [
            col for col in current_shop_proxy_columns if col in df_processed.columns
        ]

        # Формируем имя для новой агрегированной колонки
        cleaned_shop_name_for_col = clean_name_func(shop_original_name)
        agg_col_name_prefix = "Log" if use_log_transform_pop else ""
        agg_col_name_final = f"{agg_col_name_prefix}PopAgg_{cleaned_shop_name_for_col}"

        aggregated_cols_map[shop_original_name] = agg_col_name_final

        # Вызываем функцию агрегации для собранного списка колонок
        if current_shop_proxy_columns:
            df_processed[agg_col_name_final] = aggregate_popularity_cols(
                df=df_processed,
                cols_list=current_shop_proxy_columns,
                use_log_transform=use_log_transform_pop,
                value_to_add_before_log=log_addition_const_param
            )
        else:
            df_processed[agg_col_name_final] = np.nan

    return df_processed, aggregated_cols_map


def create_queue_level_features(
    df: pd.DataFrame,
    proxy_groups_dict: dict[str, defaultdict[str, list[str]]],
    shop_names_config: dict[str, str],
    clean_name_func: Callable[[str], str],
    df_train_for_median: Optional[pd.DataFrame] = None
) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Создает колонки уровня очередей (QueueLevel_<ShopName>) для каждой кофейни.

    Заполняет пропуски в данных об очередях. Ключевая особенность - при обработке
    валидационного/тестового набора (`df_train_for_median` не None), пропуски
    заполняются медианой, рассчитанной на *обучающем* наборе, чтобы избежать
    утечки данных (data leakage).

    Args:
        df (pd.DataFrame): Входной DataFrame (трейн или валидация).
        proxy_groups_dict (dict): Словарь из `identify_column_roles`, содержащий 'queues'.
        shop_names_config (dict): Конфигурация имен кофеен.
        clean_name_func (Callable[[str], str]): Функция для очистки имен.
        df_train_for_median (pd.DataFrame, optional): Тренировочный DataFrame для взятия медианы.
                                                     Если None, медиана берется из текущего `df`.

    Returns:
        tuple:
            - pd.DataFrame: DataFrame с добавленными колонками уровня очередей.
            - dict: Карта {имя кофейни: имя созданной колонки}.
    """
    df_processed = df.copy()
    queue_level_cols_map: dict[str, str] = {}
    cols_q = proxy_groups_dict.get('queues', defaultdict(list))

    # Логика определения медианы для заполнения пропусков
    for shop_config_key, shop_display_name in shop_names_config.items():
        original_queue_cols_for_shop = cols_q.get(shop_display_name, [])
        if not original_queue_cols_for_shop:
            continue

        # Предполагаем, что для каждой кофейни используется первая найденная колонка очередей
        original_queue_col = original_queue_cols_for_shop[0]
        if original_queue_col not in df_processed.columns:
            continue # Пропускаем, если колонка отсутствует в текущем DataFrame

        new_queue_col_name = f"QueueLevel_{clean_name_func(shop_display_name)}"
        queue_level_cols_map[shop_display_name] = new_queue_col_name

        # Преобразуем в числовой формат
        series_to_fill = pd.Series(pd.to_numeric(df_processed[original_queue_col], errors='coerce'))
        
        # Определяем медиану для заполнения пропусков
        median_to_use: Union[float, np.floating[Any]]
        if df_train_for_median is not None and original_queue_col in df_train_for_median.columns:
            # Используем медиану из трейна (оригинальной колонки)
            median_to_use = pd.Series(pd.to_numeric(df_train_for_median[original_queue_col], errors='coerce')).median()
        else:
            # Используем медиану из текущей колонки
            median_to_use = series_to_fill.median()

        # Fallback, если медиана не может быть вычислена
        if pd.isna(median_to_use):
            median_to_use = 0.0

        df_processed[new_queue_col_name] = series_to_fill.fillna(median_to_use).astype('float64')

    return df_processed, queue_level_cols_map


def prepare_target_variable(
    target_series: pd.Series,
    small_categories_to_merge: Optional[list[str]] = None,
    new_merged_category_name: Optional[str] = None,
    categories_to_exclude: Optional[list[str]] = None
) -> pd.Series:
    """
    Подготавливает целевую переменную: объединяет мелкие и/или исключает заданные категории.

    Args:
        target_series (pd.Series): Исходная серия с целевой переменной.
        small_categories_to_merge (list[str], optional): Список имен категорий для объединения.
        new_merged_category_name (str, optional): Имя для новой объединенной категории.
        categories_to_exclude (list[str], optional): Список категорий для полного исключения из данных.

    Returns:
        pd.Series: Обработанная серия целевой переменной.
    """
    if target_series.empty:
        return target_series.copy()

    y_processed = target_series.copy().astype(str)

    if small_categories_to_merge and new_merged_category_name:
        actual_small_cats_in_y = [cat for cat in small_categories_to_merge if cat in y_processed.unique()]
        if actual_small_cats_in_y:
            y_processed.replace(dict.fromkeys(actual_small_cats_in_y, new_merged_category_name), inplace=True)

    if categories_to_exclude:
        mask_exclude = ~y_processed.isin(categories_to_exclude)
        y_processed = y_processed[mask_exclude]

    return y_processed.reset_index(drop=True)


def encode_demographics(
    df_main: pd.DataFrame,
    ordinal_cols: List[str],
    ohe_cols: List[str],
    clean_name_func: Callable[[str], str],
    missing_value_placeholder_param: str,
    df_secondary: Optional[pd.DataFrame] = None,
    encoders_ref: Optional[Dict[str, Dict[str, Any]]] = None,
    ohe_min_frequency: Optional[Union[int, float]] = None,
    ohe_handle_unknown: str = 'ignore'
) -> tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Dict[str, Any]]]:
    """
    Кодирует демографические признаки, используя OrdinalEncoder и OneHotEncoder.

    Работает в двух режимах:
    1. Обучение (если `encoders_ref` не предоставлен): Обучает энкодеры на `df_main`
       и применяет их. Сохраняет обученные энкодеры.
    2. Применение (если `encoders_ref` предоставлен): Использует заранее обученные
       энкодеры для трансформации `df_main` (и `df_secondary`).

    Args:
        df_main (pd.DataFrame): Основной DataFrame (например, трейн).
        ordinal_cols (List[str]): Список колонок для Ordinal Encoding.
        ohe_cols (List[str]): Список колонок для One-Hot Encoding.
        clean_name_func (Callable[[str], str]): Функция для очистки имен.
        missing_value_placeholder_param (str): Значение для заполнения NaN перед кодированием.
        df_secondary (pd.DataFrame, optional): Вторичный DataFrame (например, валидация).
        encoders_ref (dict, optional): Предварительно обученные энкодеры. Если None,
                                       энкодеры будут обучаться на `df_main`.
        ohe_min_frequency (Union[int, float], optional): min_frequency для OneHotEncoder.
        ohe_handle_unknown (str, optional): handle_unknown для OneHotEncoder.

    Returns:
        tuple:
            - pd.DataFrame: df_main с добавленными кодированными колонками.
            - pd.DataFrame or None: df_secondary (если был предоставлен) с добавленными
                                   кодированными колонками.
            - dict: Словарь с обученными энкодерами.
    """
    df_main_processed = df_main.copy()
    df_secondary_processed = df_secondary.copy() if df_secondary is not None else None
    
    fitted_encoders: Dict[str, Dict[str, Any]] = {'ordinal': {}, 'ohe': {}}
    if encoders_ref:
        fitted_encoders['ordinal'] = encoders_ref.get('ordinal', {})
        fitted_encoders['ohe'] = encoders_ref.get('ohe', {})

    actual_ordinal_cols_main = [col for col in ordinal_cols if col in df_main_processed.columns]
    
    # --- Ordinal Encoding ---
    # Режим обучения для OrdinalEncoder (если encoders_ref не предоставлен)
    if not encoders_ref or not encoders_ref.get('ordinal'):
        for col_name in actual_ordinal_cols_main:
            encoded_col_name = f"enc_ord_{clean_name_func(col_name)}"
            if encoded_col_name in df_main_processed.columns:
                df_main_processed = df_main_processed.drop(columns=[encoded_col_name])

            temp_col_data = df_main_processed[col_name].astype(str).fillna(missing_value_placeholder_param)
            
            # handle_unknown='use_encoded_value' и unknown_value=np.nan важны для
            # обработки новых категорий в валидационных/тестовых данных.
            encoder = OrdinalEncoder(
                handle_unknown='use_encoded_value', 
                unknown_value=np.nan,
                dtype=np.float64
            )
            try:
                encoded_values = encoder.fit_transform(np.array(temp_col_data).reshape(-1, 1))
                fitted_encoders['ordinal'][col_name] = encoder
                df_main_processed[encoded_col_name] = encoded_values.ravel()
            except Exception as e:
                print(f"Ошибка при Ordinal Encoding (fit) для колонки {col_name}: {e}")
                df_main_processed[encoded_col_name] = np.nan
    
    # Режим применения для OrdinalEncoder (для df_secondary)
    if df_secondary_processed is not None and fitted_encoders.get('ordinal'):
        actual_ordinal_cols_secondary = [col for col in ordinal_cols if col in df_secondary_processed.columns]
        for col_name in actual_ordinal_cols_secondary:
            encoded_col_name = f"enc_ord_{clean_name_func(col_name)}"
            if encoded_col_name in df_secondary_processed.columns:
                 df_secondary_processed = df_secondary_processed.drop(columns=[encoded_col_name])

            if col_name in fitted_encoders['ordinal']:
                encoder_to_apply = fitted_encoders['ordinal'][col_name]
                temp_col_data = df_secondary_processed[col_name].astype(str).fillna(missing_value_placeholder_param)
                try:
                    encoded_values = encoder_to_apply.transform(np.array(temp_col_data).reshape(-1, 1))
                    df_secondary_processed[encoded_col_name] = encoded_values.ravel()
                except Exception as e:
                    print(f"Ошибка при Ordinal Encoding (transform) для колонки {col_name} в df_secondary: {e}")
                    df_secondary_processed[encoded_col_name] = np.nan
            else:
                df_secondary_processed[encoded_col_name] = np.nan

    actual_ohe_cols_main = [col for col in ohe_cols if col in df_main_processed.columns]

    # --- One-Hot Encoding (аналогичная логика обучения и применения) ---
    if not encoders_ref or not encoders_ref.get('ohe'):
        for col_name in actual_ohe_cols_main:
            temp_col_data_main = df_main_processed[[col_name]].astype(str).fillna(missing_value_placeholder_param)
            
            ohe_params: Dict[str, Any] = {
                'handle_unknown': ohe_handle_unknown,
                'sparse_output': False,
                'dtype': np.uint8
            }
            if ohe_min_frequency is not None and ohe_handle_unknown == 'infrequent_if_exist':
                 ohe_params['min_frequency'] = ohe_min_frequency
            
            encoder = OneHotEncoder(**ohe_params)
            
            try:
                encoded_array_main = encoder.fit_transform(temp_col_data_main)
                fitted_encoders['ohe'][col_name] = encoder
                
                ohe_feature_names = encoder.get_feature_names_out([str(col_name)])
                cleaned_ohe_feature_names = [f"enc_ohe_{clean_name_func(name)}" for name in ohe_feature_names]

                for old_ohe_col in cleaned_ohe_feature_names:
                    if old_ohe_col in df_main_processed.columns:
                        df_main_processed = df_main_processed.drop(columns=[old_ohe_col])

                encoded_df_main = pd.DataFrame(encoded_array_main, columns=cleaned_ohe_feature_names, index=df_main_processed.index)
                df_main_processed = pd.concat([df_main_processed, encoded_df_main], axis=1)

            except Exception as e:
                print(f"Ошибка при One-Hot Encoding (fit) для колонки {col_name}: {e}")
    
    if df_secondary_processed is not None and fitted_encoders.get('ohe'):
        actual_ohe_cols_secondary = [col for col in ohe_cols if col in df_secondary_processed.columns]
        for col_name in actual_ohe_cols_secondary:
            if col_name in fitted_encoders['ohe']:
                encoder_to_apply = fitted_encoders['ohe'][col_name]
                temp_col_data_secondary = df_secondary_processed[[col_name]].astype(str).fillna(missing_value_placeholder_param)
                try:
                    encoded_array_secondary = encoder_to_apply.transform(temp_col_data_secondary)
                    ohe_feature_names = encoder_to_apply.get_feature_names_out([str(col_name)])
                    cleaned_ohe_feature_names = [f"enc_ohe_{clean_name_func(name)}" for name in ohe_feature_names]

                    for old_ohe_col in cleaned_ohe_feature_names:
                        if old_ohe_col in df_secondary_processed.columns:
                             df_secondary_processed = df_secondary_processed.drop(columns=[old_ohe_col])
                    
                    encoded_df_secondary = pd.DataFrame(encoded_array_secondary, columns=cleaned_ohe_feature_names, index=df_secondary_processed.index)
                    df_secondary_processed = pd.concat([df_secondary_processed, encoded_df_secondary], axis=1)
                except Exception as e:
                    print(f"Ошибка при One-Hot Encoding (transform) для колонки {col_name} в df_secondary: {e}")

    return df_main_processed, df_secondary_processed, fitted_encoders


def transform_price_index_for_modeling(
    price_indices_df: pd.DataFrame,
    shop_names_config: dict[str, str],
    clean_name_func: Callable[[str], str],
    wide_format: bool = True
) -> dict[str, float]:
    """
    Преобразует DataFrame с ценовыми индексами в словарь для использования в моделях.

    Args:
        price_indices_df (pd.DataFrame): DataFrame с колонкой 'pk' и id кофеен в индексе.
        shop_names_config (dict): Конфигурация имен кофеен (key_config: display_name).
        clean_name_func (Callable[[str], str]): Функция для очистки имен.
        wide_format (bool): Если True, ключи словаря будут 'pk_<CleanedShopDisplayName>'
                             (для MNLogit). Если False, ключи будут 'ShopDisplayName'
                             (для CLogit).

    Returns:
        dict: Словарь {имя_признака_цены: значение_ценового_индекса}.
    """
    pk_variables_for_model: dict[str, float] = {}
    if price_indices_df.empty:
        return pk_variables_for_model

    for shop_key_menu, row in price_indices_df.iterrows():
        pk_value = cast(float, row['pk'])
        if pd.isna(pk_value):
            continue

        # Находим отображаемое имя кофейни по ее ключу из конфига
        shop_display_name = shop_names_config.get(str(shop_key_menu))

        if shop_display_name:
            if wide_format:
                # Формат для MNLogit, где у каждой кофейни своя колонка
                cleaned_pk_col_name = f"pk_{clean_name_func(shop_display_name)}"
                pk_variables_for_model[cleaned_pk_col_name] = pk_value
            else:
                # Формат для CLogit, где имя альтернативы является ключом
                pk_variables_for_model[shop_display_name] = pk_value

    return pk_variables_for_model


 