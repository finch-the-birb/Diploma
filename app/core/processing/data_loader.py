import pandas as pd
from typing import Dict, Optional, Any, Dict
from .. import config as global_config
from .column_helper import identify_column_roles, clean_col_name
from ..processing import feature_engineering as fe

def load_data(
    filepath: str,
    target_column_original: str,
    target_column_new: str,
    marker_replacements_param: dict[str, Any],
    is_synthetic_set: bool = False,
    drop_timestamp: bool = True,
    backup_data_filepath: Optional[str] = None
) -> pd.DataFrame:
    """
    Загружает данные из CSV, удаляет 'Timestamp', заменяет маркеры,
    обрабатывает и переименовывает целевую колонку.

    Args:
        filepath (str): Путь к CSV файлу.
        target_column_original (str): Исходное имя целевой колонки в файле.
        target_column_new (str): Новое имя для целевой колонки.
        marker_replacements_param (dict): Словарь для замены значений в DataFrame.
        is_synthetic_set (bool): Флаг, указывающий, является ли набор синтетическим.
        drop_timestamp (bool): Удалять ли колонку 'Timestamp'.
        backup_data_filepath (str, optional): Путь к данным
            для восстановления структуры колонок, если файл отсутствует.

    Returns:
        pd.DataFrame: Загруженный и обработанный DataFrame.
    """
    # Обработка ошибок FileNotFoundError
    try:
        df = pd.read_csv(filepath, encoding='utf-8-sig')
    except FileNotFoundError:
        if is_synthetic_set:
            print(f"Предупреждение: файл {filepath} не найден.")
            if backup_data_filepath:
                try:
                    real_df_temp = pd.read_csv(backup_data_filepath, encoding='utf-8-sig')
                    cols_structure = list(real_df_temp.columns)
                    if drop_timestamp and 'Timestamp' in cols_structure:
                        cols_structure.remove('Timestamp')
                    if target_column_original in cols_structure:
                        cols_structure.remove(target_column_original)
                    if target_column_new not in cols_structure:
                         cols_structure.append(target_column_new)
                    return pd.DataFrame(columns=list(dict.fromkeys(cols_structure))) 
                except FileNotFoundError:
                    print(f"Предупреждение: Файл реальных данных {backup_data_filepath} для структуры также не найден.")
                    return pd.DataFrame(columns=[target_column_new] if target_column_new else []) 
                except Exception as e:
                    print(f"Ошибка при чтении файла для структуры {backup_data_filepath}: {e}")
                    return pd.DataFrame(columns=[target_column_new] if target_column_new else [])
            return pd.DataFrame(columns=[target_column_new] if target_column_new else [])
        else:
            print(f"Ошибка: Файл {filepath} не найден.")
            return pd.DataFrame() 

    if drop_timestamp and 'Timestamp' in df.columns:
        df = df.drop(columns=['Timestamp'])

    # Замена маркеров (например, 'нет ответа') на np.nan
    for marker, replacement in marker_replacements_param.items():
        df = df.replace(marker, replacement)

    # Переименование и приведение целевой колонки к строковому типу
    if target_column_original in df.columns:
        df[target_column_new] = df[target_column_original].astype(str)
        if target_column_original != target_column_new:
            df = df.drop(columns=[target_column_original])
    elif target_column_new in df.columns:
        df[target_column_new] = df[target_column_new].astype(str)
    else:
        print(f"Предупреждение: Целевая колонка ('{target_column_original}' или '{target_column_new}') не найдена в '{filepath}'.")

    # Удаление строк с NaN в целевой колонке
    if target_column_new in df.columns:
        initial_len = len(df)
        df = df[df[target_column_new].astype(str).str.lower() != 'nan']
        df = df[df[target_column_new].notna()]
        if len(df) < initial_len:
            print(f"  Из '{filepath}' удалено {initial_len - len(df)} строк с 'nan' или NaN в целевой колонке '{target_column_new}'.")

    return df.reset_index(drop=True)

def prepare_data(df_train: pd.DataFrame,
                 df_val: pd.DataFrame,
                 target_col: str,
                 experiment_config: dict[str, Any],
                 exp_type: Optional[str] = None, # 'clogit' или 'mnlogit'
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, Dict[str, Any]]:
    """
    Готовит данные для эксперимента. Включает feature engineering, кодирование
    демографии, обработку целевой переменной и создание словаря артефактов.

    Эта функция является главным оркестратором подготовки данных перед моделированием.
    Она последовательно вызывает все необходимые функции из `feature_engineering`
    и собирает результаты их работы (например, обученные энкодеры, карты колонок)
    в словарь `artifacts_for_prediction` для последующего использования при предсказании.

    Args:
        df_train (pd.DataFrame): Тренировочный датасет.
        df_val (pd.DataFrame): Валидационный датасет.
        target_col (str): Имя целевой колонки.
        experiment_config (dict): Словарь с конфигурацией эксперимента.
        exp_type (str, optional): Тип эксперимента ('clogit' или 'mnlogit'),
                                  влияет на некоторые шаги подготовки.

    Returns:
        tuple:
            - df_train_processed: Обработанный тренировочный DataFrame.
            - y_train: Обработанная целевая переменная для трейна.
            - df_val_processed: Обработанный валидационный DataFrame.
            - y_val: Обработанная целевая переменная для валидации.
            - artifacts_for_prediction: Словарь с артефактами для предсказания.
    """
    shop_names_cfg = experiment_config.get('SHOP_NAMES_CONFIG', global_config.SHOP_NAMES_CONFIG)
    pop_pattern = experiment_config.get('POPULARITY_PATTERN_RE', global_config.POPULARITY_PATTERN_RE)
    trend_pattern = experiment_config.get('TRENDINESS_PATTERN_RE', global_config.TRENDINESS_PATTERN_RE)
    queue_pattern = experiment_config.get('QUEUE_PATTERN_RE', global_config.QUEUE_PATTERN_RE)

    _, _, proxies_train_groups, _, demo_cols_train_raw_names = \
        identify_column_roles(df_train, target_col, shop_names_cfg, pop_pattern, trend_pattern, queue_pattern, df_name="Трейн")
    _, _, proxies_val_groups, _, demo_cols_val_raw_names = \
        identify_column_roles(df_val, target_col, shop_names_cfg, pop_pattern, trend_pattern, queue_pattern, df_name="Валидация")

    demo_cols_to_encode = demo_cols_train_raw_names

    df_train_processed = df_train.copy()
    df_val_processed = df_val.copy()
    artifacts_for_prediction: Dict[str, Any] = {}

    # 1. Агрегация прокси (PopAgg)
    df_train_processed, agg_cols_map_train = fe.apply_aggregation_strategy(
        df_train_processed, proxies_train_groups, list(shop_names_cfg.values()), clean_col_name,
        experiment_config.get('INCLUDE_QUEUES_IN_POPAGG', global_config.INCLUDE_QUEUES_IN_POPAGG),
        experiment_config.get('USE_LOG_TRANSFORM_FOR_POPBAGG', global_config.USE_LOG_TRANSFORM_FOR_POPBAGG),
        experiment_config.get('LOG_ADDITION_CONSTANT_FOR_POPBAGG', global_config.LOG_ADDITION_CONSTANT_FOR_POPBAGG)
    )
    df_val_processed, agg_cols_map_val = fe.apply_aggregation_strategy(
        df_val_processed, proxies_val_groups, list(shop_names_cfg.values()), clean_col_name,
        experiment_config.get('INCLUDE_QUEUES_IN_POPAGG', global_config.INCLUDE_QUEUES_IN_POPAGG),
        experiment_config.get('USE_LOG_TRANSFORM_FOR_POPBAGG', global_config.USE_LOG_TRANSFORM_FOR_POPBAGG),
        experiment_config.get('LOG_ADDITION_CONSTANT_FOR_POPBAGG', global_config.LOG_ADDITION_CONSTANT_FOR_POPBAGG)
    )
    artifacts_for_prediction[f'agg_cols_map_train_{exp_type}'] = agg_cols_map_train
    artifacts_for_prediction[f'agg_cols_map_val_{exp_type}'] = agg_cols_map_val

    # 2. Признаки очередей (QueueLevel)
    q_cols_map_train, q_cols_map_val = {}, {}
    if experiment_config.get('INCLUDE_QUEUES_SEPARATELY', global_config.INCLUDE_QUEUES_SEPARATELY):
        df_train_processed, q_cols_map_train = fe.create_queue_level_features(
            df_train_processed, proxies_train_groups, shop_names_cfg, clean_col_name
        )
        df_val_processed, q_cols_map_val = fe.create_queue_level_features(
            df_val_processed, proxies_val_groups, shop_names_cfg, clean_col_name,
            df_train_for_median=df_train_processed
        )
    artifacts_for_prediction[f'queue_level_cols_map_train_{exp_type}'] = q_cols_map_train
    artifacts_for_prediction[f'queue_level_cols_map_val_{exp_type}'] = q_cols_map_val

    # 3. Кодирование демографии
    ordinal_demo_cols_for_exp = experiment_config.get('DEMO_COLS_ORDINAL', global_config.DEMO_COLS_ORDINAL)
    ohe_demo_cols_for_exp = experiment_config.get('DEMO_COLS_OHE', global_config.DEMO_COLS_OHE)

    actual_ordinal_to_encode = [col for col in ordinal_demo_cols_for_exp if col in demo_cols_to_encode]
    actual_ohe_to_encode = [col for col in ohe_demo_cols_for_exp if col in demo_cols_to_encode]

    if not actual_ordinal_to_encode and not actual_ohe_to_encode and demo_cols_to_encode:
        print(f"Предупреждение для эксперимента типа '{exp_type}': Списки DEMO_COLS_ORDINAL/OHE не определены "
              f"или не содержат колонок из текущего набора ({len(demo_cols_to_encode)} демо-колонок найдено). "
              f"Все идентифицированные демо-колонки будут обработаны OrdinalEncoder.")
        actual_ordinal_to_encode = demo_cols_to_encode
        actual_ohe_to_encode = []


    ohe_min_freq = experiment_config.get('OHE_MIN_FREQUENCY_DEMO', global_config.OHE_MIN_FREQUENCY_DEMO)
    ohe_handle_unknown = experiment_config.get('OHE_HANDLE_UNKNOWN_DEMO', global_config.OHE_HANDLE_UNKNOWN_DEMO)

    df_train_processed, df_val_processed, demo_encoders = fe.encode_demographics(
        df_main=df_train_processed,
        ordinal_cols=actual_ordinal_to_encode,
        ohe_cols=actual_ohe_to_encode,
        clean_name_func=clean_col_name,
        missing_value_placeholder_param=global_config.DEFAULT_MISSING_ORDINAL_CATEGORY,
        df_secondary=df_val_processed,
        ohe_min_frequency=ohe_min_freq,
        ohe_handle_unknown=ohe_handle_unknown
    )
    artifacts_for_prediction[f'demo_encoders_{exp_type}'] = demo_encoders

    # 4. Ценовой индекс
    if exp_type is not None and exp_type == 'clogit':
        pk_vars = fe.transform_price_index_for_modeling(
            fe.calculate_price_index_pk(global_config.MENU_DATA, global_config.SYRUP_PRICES_CONFIG),
            shop_names_cfg, clean_col_name, wide_format=False
        )
    elif exp_type is not None and exp_type == 'mnlogit':
        pk_vars = fe.transform_price_index_for_modeling(
            fe.calculate_price_index_pk(global_config.MENU_DATA, global_config.SYRUP_PRICES_CONFIG),
            shop_names_cfg, clean_col_name, wide_format=True
        )
    else:
        pk_vars = {}
    artifacts_for_prediction[f'pk_variables_for_model_dict_{exp_type}'] = pk_vars

    # 5. Подготовка целевой переменной (y_train, y_val)
    y_train = fe.prepare_target_variable(
        df_train_processed[target_col],
        experiment_config.get('SMALL_CATEGORIES_TO_MERGE', global_config.SMALL_CATEGORIES_TO_MERGE),
        experiment_config.get('NEW_CATEGORY_NAME_FOR_SMALL', global_config.NEW_CATEGORY_NAME_FOR_SMALL),
        experiment_config.get('TARGETS_TO_EXCLUDE_AFTER_MERGE_AND_FILTERING', global_config.TARGETS_TO_EXCLUDE_AFTER_MERGE_AND_FILTERING)
    )
    df_train_processed = df_train_processed.loc[y_train.index].reset_index(drop=True)

    y_val = fe.prepare_target_variable(
        df_val_processed[target_col],
        experiment_config.get('SMALL_CATEGORIES_TO_MERGE', global_config.SMALL_CATEGORIES_TO_MERGE),
        experiment_config.get('NEW_CATEGORY_NAME_FOR_SMALL', global_config.NEW_CATEGORY_NAME_FOR_SMALL),
        experiment_config.get('TARGETS_TO_EXCLUDE_AFTER_MERGE_AND_FILTERING', global_config.TARGETS_TO_EXCLUDE_AFTER_MERGE_AND_FILTERING)
    )
    df_val_processed = df_val_processed.loc[y_val.index].reset_index(drop=True)

    all_shop_names_ordered_train = sorted(y_train.unique().tolist())
    all_shop_names_ordered_val = sorted(y_val.unique().tolist())

    if exp_type == 'clogit':
        base_shop_config_key = 'BASE_SHOP_FOR_CLOGIT_DISPLAY_NAME'
        default_base_shop = global_config.BASE_SHOP
    elif exp_type == 'mnlogit':
        base_shop_config_key = 'PREFERRED_BASE_CATEGORY_MNL_DISPLAY_NAME'
        default_base_shop = global_config.PREFERRED_BASE_CATEGORY_MNL_DISPLAY_NAME
    else:
        base_shop_config_key = 'BASE_SHOP'
        default_base_shop = global_config.BASE_SHOP

    base_shop = experiment_config.get(base_shop_config_key, default_base_shop)

    if base_shop not in all_shop_names_ordered_train:
        original_base_shop_requested = base_shop
        base_shop = all_shop_names_ordered_train[0] if all_shop_names_ordered_train else None
        print(f"Предупреждение: Базовая кофейня '{original_base_shop_requested}' для {exp_type or 'exp'} не найдена в y_train. Изменена на '{base_shop}'.")

    if not base_shop and all_shop_names_ordered_train:
        base_shop = all_shop_names_ordered_train[0]
        print(f"Предупреждение: Базовая кофейня для {exp_type or 'exp'} не была определена и установлена на '{base_shop}'.")

    artifacts_for_prediction[f'ALL_SHOP_NAMES_ORDERED_TRAIN_{exp_type}'] = all_shop_names_ordered_train
    artifacts_for_prediction[f'ALL_SHOP_NAMES_ORDERED_VAL_{exp_type}'] = all_shop_names_ordered_val
    artifacts_for_prediction[f'BASE_SHOP_FOR_{exp_type}'] = base_shop

    return (df_train_processed, y_train, df_val_processed, y_val, artifacts_for_prediction)


def align_datasets(
    df_train: pd.DataFrame,
    df_validation: pd.DataFrame,
    target_variable_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Приводит тренировочный и валидационный датасеты к общему набору признаков.

    Находит пересечение колонок между двумя наборами данных и оставляет только их,
    гарантируя, что у обоих DataFrame будет одинаковая структура перед моделированием.
    Это защищает от ошибок, если в одном из наборов отсутствуют какие-то колонки.

    Args:
        df_train (pd.DataFrame): Тренировочный DataFrame.
        df_validation (pd.DataFrame): Валидационный DataFrame.
        target_variable_name (str): Имя целевой переменной, которая сохраняется.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Выровненные датасеты.
    """
    if df_train.empty or df_validation.empty:
        print("Предупреждение: Один из датасетов для выравнивания пуст.")
        return df_train.copy().reset_index(drop=True), df_validation.copy().reset_index(drop=True)

    train_features = set(df_train.columns)
    val_features = set(df_validation.columns)

    if target_variable_name in train_features:
        train_features.remove(target_variable_name)
    if target_variable_name in val_features:
        val_features.remove(target_variable_name)

    # Находим общие признаки, исключая целевую переменную
    common_features = list(train_features.intersection(val_features))

    if not common_features:
        print("Предупреждение: Нет общих признаков между тренировочным и валидационным наборами (кроме, возможно, цели).")
        return df_train.copy().reset_index(drop=True), df_validation.copy().reset_index(drop=True)

    final_train_cols = common_features[:] 
    if target_variable_name in df_train.columns:
        final_train_cols.append(target_variable_name)
    else:
        print(f"Предупреждение: Целевая колонка '{target_variable_name}' отсутствует в тренировочном наборе при выравнивании.")

    final_val_cols = common_features[:] 
    if target_variable_name in df_validation.columns:
        final_val_cols.append(target_variable_name)
    else:
         print(f"Предупреждение: Целевая колонка '{target_variable_name}' отсутствует в валидационном наборе при выравнивании.")

    # Создаем новые DataFrame, содержащие только общие признаки и целевую переменную
    df_train_aligned = df_train[list(dict.fromkeys(final_train_cols))].copy()
    df_validation_aligned = df_validation[list(dict.fromkeys(final_val_cols))].copy()

    return df_train_aligned.reset_index(drop=True), df_validation_aligned.reset_index(drop=True)