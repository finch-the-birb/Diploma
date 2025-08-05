import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from typing import Optional, Callable


def _determine_n_components(
    X_scaled: np.ndarray,
    n_components_explicit: Optional[int] = None,
    target_variance_auto: Optional[float] = None,
    random_state: Optional[int] = None
) -> int:
    """
    Определяет количество компонент для PCA.

    Работает в иерархическом режиме:
    1. Если задано `n_components_explicit`, используется оно.
    2. Если задан `target_variance_auto`, вычисляется количество компонент,
       необходимое для достижения этой доли объясненной дисперсии.
    3. Иначе используется максимальное возможное количество компонент.

    Args:
        X_scaled (np.ndarray): Масштабированные данные.
        n_components_explicit (int, optional): Явное число компонент.
        target_variance_auto (float, optional): Целевая доля объясненной дисперсии (0.0 до 1.0).
        random_state (int, optional): random_state для PCA.

    Returns:
        int: Итоговое количество компонент.
    """
    max_possible_components = min(X_scaled.shape[0], X_scaled.shape[1])
    if max_possible_components == 0:
        return 0

    if n_components_explicit is not None:
        return min(n_components_explicit, max_possible_components)

    if target_variance_auto is not None:
        if X_scaled.shape[1] == 1:
            return 1
        pca_temp = PCA(random_state=random_state)
        if pca_temp.get_params()['n_components'] is None or pca_temp.get_params()['n_components'] > max_possible_components:
             pca_temp.set_params(n_components=max_possible_components)

        try:
            pca_temp.fit(X_scaled)
        except ValueError:
            return 1 # Fallback

        cumulative_variance = np.cumsum(pca_temp.explained_variance_ratio_)
        n_components_for_variance = np.searchsorted(cumulative_variance, target_variance_auto, side='left') + 1
        return min(int(n_components_for_variance), max_possible_components)

    return max_possible_components


def _apply_pca_to_features(
    df_features: pd.DataFrame,
    n_components_explicit: Optional[int] = None,
    target_variance_auto: Optional[float] = None,
    random_state: Optional[int] = None,
    fit_mode: bool = True,
    pca_obj_ref: Optional[PCA] = None,
    scaler_ref: Optional[StandardScaler] = None,
    imputer_ref: Optional[SimpleImputer] = None,
    component_prefix: str = "PC"
) -> tuple[pd.DataFrame, Optional[PCA], Optional[StandardScaler], Optional[SimpleImputer]]:
    """
    Основная логика применения PCA к набору признаков.

    Функция-ядро, которая инкапсулирует полный пайплайн:
    1. Заполнение пропусков (Imputation) с помощью SimpleImputer(strategy='median').
    2. Масштабирование (Scaling) с помощью StandardScaler.
    3. Применение PCA.
    Работает в двух режимах: обучения (`fit_mode=True`) и применения (`fit_mode=False`).

    Args:
        df_features (pd.DataFrame): DataFrame с атрибутами для PCA.
        n_components_explicit (Optional[int]): Явное число компонент.
        target_variance_auto (Optional[float]): Целевая доля объясненной дисперсии.
        random_state (Optional[int]): Random state для PCA.
        fit_mode (bool): True для обучения (fit_transform), False для применения (transform).
        pca_obj_ref (Optional[PCA]): Предобученный объект PCA для `fit_mode=False`.
        scaler_ref (Optional[StandardScaler]): Предобученный скейлер для `fit_mode=False`.
        imputer_ref (Optional[SimpleImputer]): Предобученный импьютер для `fit_mode=False`.
        component_prefix (str): Префикс для имен колонок главных компонент.

    Returns:
        tuple: Кортеж, содержащий:
            - pd.DataFrame: DataFrame с рассчитанными главными компонентами.
            - Optional[PCA]: Обученный или переданный объект PCA.
            - Optional[StandardScaler]: Обученный или переданный объект StandardScaler.
            - Optional[SimpleImputer]: Обученный или переданный объект SimpleImputer.
    """
    if df_features.empty:
        return pd.DataFrame(index=df_features.index), pca_obj_ref, scaler_ref, imputer_ref

    current_imputer = imputer_ref
    current_scaler = scaler_ref
    current_pca = pca_obj_ref
    X_transformed_values = np.array([[]])

    X_numeric = df_features.copy()

    for col in X_numeric.columns:
        X_numeric[col] = pd.to_numeric(X_numeric[col], errors='coerce')

    X_numeric.replace([np.inf, -np.inf], np.nan, inplace=True)


    if fit_mode:
        current_imputer = SimpleImputer(strategy='median')
        X_imputed_values = current_imputer.fit_transform(X_numeric)
        if X_imputed_values.shape[1] == 0:
            return pd.DataFrame(index=df_features.index), None, None, current_imputer

        current_scaler = StandardScaler()
        X_scaled_values = current_scaler.fit_transform(X_imputed_values)

        if X_scaled_values.shape[1] == 0:
            return pd.DataFrame(index=df_features.index), None, current_scaler, current_imputer

        n_comps = _determine_n_components(X_scaled_values, n_components_explicit, target_variance_auto, random_state)

        if n_comps == 0:
            return pd.DataFrame(index=df_features.index), None, current_scaler, current_imputer

        if n_comps == 1 and X_scaled_values.shape[1] == 1:
            current_pca = None
            X_transformed_values = X_scaled_values
        else:
            current_pca = PCA(n_components=n_comps, random_state=random_state, whiten=True)
            X_transformed_values = current_pca.fit_transform(X_scaled_values)

    else: # fit_mode == False (применение)
        if not current_imputer or not current_scaler:
            return pd.DataFrame(np.nan, index=df_features.index, columns=[f"{component_prefix}_ERROR_TRANSFORM"]), None, None, None

        X_imputed_values = current_imputer.transform(X_numeric)
        if X_imputed_values.shape[1] == 0:
             return pd.DataFrame(index=df_features.index), pca_obj_ref, scaler_ref, imputer_ref

        X_scaled_values = current_scaler.transform(X_imputed_values)
        if X_scaled_values.shape[1] == 0:
            return pd.DataFrame(index=df_features.index), pca_obj_ref, scaler_ref, imputer_ref


        if current_pca:
            if X_scaled_values.shape[1] != current_pca.n_features_in_:
                num_expected_components = current_pca.n_components_
                nan_cols = [f"{component_prefix}_{i+1}" for i in range(num_expected_components)]
                return pd.DataFrame(np.nan, index=df_features.index, columns=nan_cols), current_pca, current_scaler, current_imputer
            X_transformed_values = current_pca.transform(X_scaled_values)
        elif X_scaled_values.shape[1] == 1:
            X_transformed_values = X_scaled_values
        else:
            return pd.DataFrame(np.nan, index=df_features.index, columns=[f"{component_prefix}_ERROR_NO_PCA"]), current_pca, current_scaler, current_imputer


    X_transformed_values = np.asarray(X_transformed_values)
    if X_transformed_values.ndim == 1:
        X_transformed_values = X_transformed_values.reshape(-1,1)
    pca_cols = [f"{component_prefix}_{i+1}" for i in range(X_transformed_values.shape[1])]
    pca_df = pd.DataFrame(X_transformed_values, columns=pca_cols, index=df_features.index)

    return pca_df, current_pca, current_scaler, current_imputer


def run_per_shop_pca(
    df_full: pd.DataFrame,
    shop_specific_attributes_map: dict[str, list[str]],
    shop_names_config: dict[str, str], # shop_key_config: shop_display_name
    clean_name_func: Callable[[str], str],
    target_variance_pca_per_shop: Optional[float] = None,
    n_components_pca_per_shop: Optional[int] = None, # Альтернатива target_variance
    random_state: Optional[int] = None,
    fit_mode: bool = True,
    # Для fit_mode=False
    existing_shop_pca_objects: Optional[dict[str, Optional[PCA]]] = None,
    existing_shop_scalers: Optional[dict[str, StandardScaler]] = None,
    existing_shop_imputers: Optional[dict[str, SimpleImputer]] = None,
    existing_shop_attribute_names: Optional[dict[str, list[str]]] = None # Имена атрибутов, на которых обучался PCA
) -> tuple[pd.DataFrame, dict[str, Optional[PCA]], dict[str, Optional[StandardScaler]], dict[str, Optional[SimpleImputer]], dict[str, list[str]]]:
    """
    Применяет PCA отдельно к атрибутам каждой кофейни.

    Эта функция-оркестратор перебирает все кофейни из `shop_names_config`,
    для каждой из них собирает ее специфичные атрибуты из `shop_specific_attributes_map`
    и вызывает `_apply_pca_to_features` для этого набора атрибутов.
    Затем она собирает все полученные главные компоненты в один DataFrame
    и возвращает словари с обученными объектами (артефактами) для каждой кофейни.

    Args:
        df_full (pd.DataFrame): Полный DataFrame с данными.
        shop_specific_attributes_map (dict): Карта {отображаемое_имя_кофейни: [список_колонок_атрибутов]}.
        shop_names_config (dict): Конфигурация {ключ_кофейни: отображаемое_имя}.
        clean_name_func (Callable): Функция для очистки имен кофеен для использования в именах колонок.
        target_variance_pca_per_shop (float, optional): Целевая объясненная дисперсия для PCA.
        n_components_pca_per_shop (int, optional): Явное число компонент для PCA.
        random_state (int, optional): Random state для воспроизводимости.
        fit_mode (bool): True для режима обучения, False для режима применения.
        existing_shop_pca_objects (dict, optional): Артефакты из фазы обучения для `fit_mode=False`.
        existing_shop_scalers (dict, optional): Артефакты из фазы обучения для `fit_mode=False`.
        existing_shop_imputers (dict, optional): Артефакты из фазы обучения для `fit_mode=False`.
        existing_shop_attribute_names (dict, optional): Метаданные (имена атрибутов, на которых
                                                      обучался PCA) из фазы обучения.

    Returns:
        Tuple: Кортеж, содержащий:
            - all_shops_pca_df (pd.DataFrame): DataFrame со всеми PCA компонентами для всех кофеен.
            - fitted_shop_pca_objects_map (dict): Словарь {отображаемое_имя: PCA_object или None}.
            - fitted_shop_scalers_map (dict): Словарь {отображаемое_имя: Scaler_object}.
            - fitted_shop_imputers_map (dict): Словарь {отображаемое_имя: Imputer_object}.
            - actual_shop_attribute_names_used_map (dict): Словарь {отображаемое_имя: [список_атрибутов]}.
    """
    all_shop_pca_components_list: list[pd.DataFrame] = []
    fitted_shop_pca_objects_map: dict[str, Optional[PCA]] = {}
    fitted_shop_scalers_map: dict[str, Optional[StandardScaler]] = {}
    fitted_shop_imputers_map: dict[str, Optional[SimpleImputer]] = {}
    actual_shop_attribute_names_used_map: dict[str, list[str]] = {}

    for shop_display_name in shop_names_config.values():
        attribute_cols_for_this_shop: list[str] = []
        pca_obj_ref, scaler_ref, imputer_ref = None, None, None

        if fit_mode:
            attribute_cols_for_this_shop = [
                col for col in shop_specific_attributes_map.get(shop_display_name, [])
                if col in df_full.columns
            ]
        elif existing_shop_attribute_names:
            attribute_cols_for_this_shop = [
                col for col in existing_shop_attribute_names.get(shop_display_name, [])
                if col in df_full.columns
            ]
            if existing_shop_pca_objects: pca_obj_ref = existing_shop_pca_objects.get(shop_display_name)
            if existing_shop_scalers: scaler_ref = existing_shop_scalers.get(shop_display_name)
            if existing_shop_imputers: imputer_ref = existing_shop_imputers.get(shop_display_name)

        if not attribute_cols_for_this_shop:
            if not fit_mode and pca_obj_ref:
                 num_expected = pca_obj_ref.n_components_ if pca_obj_ref else 0
                 if num_expected > 0:
                    nan_cols = [f"PC{i+1}_{clean_name_func(shop_display_name)}" for i in range(num_expected)]
                    all_shop_pca_components_list.append(pd.DataFrame(np.nan, index=df_full.index, columns=nan_cols))
            actual_shop_attribute_names_used_map[shop_display_name] = []
            fitted_shop_pca_objects_map[shop_display_name] = None
            fitted_shop_scalers_map[shop_display_name] = None
            fitted_shop_imputers_map[shop_display_name] = None
            continue

        df_shop_features = df_full[attribute_cols_for_this_shop].copy()
        # Замена нулей на NaN может быть полезна, если 0 означает отсутствие данных, а не реальное значение
        df_shop_features.replace(0, np.nan, inplace=True)


        pca_df_shop, pca_obj, scaler_obj, imputer_obj = _apply_pca_to_features(
            df_features=df_shop_features,
            n_components_explicit=n_components_pca_per_shop,
            target_variance_auto=target_variance_pca_per_shop,
            random_state=random_state,
            fit_mode=fit_mode,
            pca_obj_ref=pca_obj_ref,
            scaler_ref=scaler_ref,
            imputer_ref=imputer_ref,
            component_prefix=f"PC_{clean_name_func(shop_display_name)}"
        )

        if not pca_df_shop.empty:
            all_shop_pca_components_list.append(pca_df_shop)

        if fit_mode: # Сохраняем только если обучали
            fitted_shop_pca_objects_map[shop_display_name] = pca_obj
            fitted_shop_scalers_map[shop_display_name] = scaler_obj
            fitted_shop_imputers_map[shop_display_name] = imputer_obj
        actual_shop_attribute_names_used_map[shop_display_name] = attribute_cols_for_this_shop


    all_shops_pca_df = pd.DataFrame(index=df_full.index)
    if all_shop_pca_components_list:
        all_shops_pca_df = pd.concat(all_shop_pca_components_list, axis=1)

    return (
        all_shops_pca_df,
        fitted_shop_pca_objects_map,
        fitted_shop_scalers_map,
        fitted_shop_imputers_map,
        actual_shop_attribute_names_used_map
    )


def run_general_pca(
    df_all_features: pd.DataFrame,
    target_variance_auto: Optional[float] = None,
    n_components_explicit: Optional[int] = None,
    random_state: Optional[int] = None,
    fit_mode: bool = True,
    # Для fit_mode=False
    pca_obj_ref: Optional[PCA] = None,
    scaler_ref: Optional[StandardScaler] = None,
    imputer_ref: Optional[SimpleImputer] = None,
    component_prefix: str = "PC_gen"
) -> tuple[pd.DataFrame, Optional[PCA], Optional[StandardScaler], Optional[SimpleImputer]]:
    """
    Применяет PCA к общему набору предоставленных признаков.

    Это обертка над `_apply_pca_to_features` для случая, когда PCA нужно
    применить не к атрибутам отдельных кофеен, а к единому набору признаков
    (например, к закодированной демографии или всем атрибутам магазинов вместе).

    Args:
        df_all_features (pd.DataFrame): DataFrame со всеми признаками для PCA.
                                        Предполагается, что категориальные
                                        признаки уже закодированы.
        target_variance_auto (float, optional): Целевая объясненная дисперсия.
        n_components_explicit (int, optional): Явное число компонент.
        random_state (int, optional): Random state для воспроизводимости.
        fit_mode (bool): True для режима обучения, False для режима применения.
        pca_obj_ref (Optional[PCA]): Предобученный объект PCA для `fit_mode=False`.
        scaler_ref (Optional[StandardScaler]): Предобученный скейлер для `fit_mode=False`.
        imputer_ref (Optional[SimpleImputer]): Предобученный импьютер для `fit_mode=False`.
        component_prefix (str): Префикс для имен колонок PCA.

    Returns:
        Tuple: Кортеж, содержащий:
            - pd.DataFrame: DataFrame с рассчитанными главными компонентами.
            - Optional[PCA]: Обученный или переданный объект PCA.
            - Optional[StandardScaler]: Обученный или переданный объект StandardScaler.
            - Optional[SimpleImputer]: Обученный или переданный объект SimpleImputer.
    """

    pca_components_df, pca_obj, scaler_obj, imputer_obj = _apply_pca_to_features(
        df_features=df_all_features,
        n_components_explicit=n_components_explicit,
        target_variance_auto=target_variance_auto,
        random_state=random_state,
        fit_mode=fit_mode,
        pca_obj_ref=pca_obj_ref,
        scaler_ref=scaler_ref,
        imputer_ref=imputer_ref,
        component_prefix=component_prefix
    )
    return pca_components_df, pca_obj, scaler_obj, imputer_obj


def interpret_pca_loadings(
    pca_object: Optional[PCA],
    feature_names: list[str],
    n_top_features: int = 5,
    component_prefix: str = "PC"
) -> dict[str, list[tuple[str, float]]]:
    """
    Интерпретирует главные компоненты PCA, возвращая словарь с топ-признаками.

    Для каждой главной компоненты эта функция определяет, какие из исходных
    признаков внесли в нее наибольший вклад (имеют наибольший вес или "нагрузку").
    Это помогает понять "смысл" каждой компоненты.

    Args:
        pca_object (PCA, optional): Обученный объект PCA.
        feature_names (list[str]): Список имен исходных признаков, которые
                                   подавались в PCA. Порядок должен соответствовать.
        n_top_features (int): Количество "главных" признаков для отображения
                              для каждой компоненты.
        component_prefix (str): Префикс для ключей компонент в итоговом словаре.

    Returns:
        dict: Словарь, где ключ - имя компоненты, а значение - список кортежей
              вида (имя_признака, вес_признака), отсортированный по убыванию
              абсолютного значения веса.
              Пример: {'PC_1': [('feature_A', 0.5), ('feature_B', -0.3)]}
    """
    interpretation: dict[str, list[tuple[str, float]]] = {}
    if pca_object is None or not feature_names:
        return interpretation
    if not hasattr(pca_object, 'components_'):
        if len(feature_names) == 1:
             interpretation[f"{component_prefix}_1"] = [(feature_names[0], 1.0)]
        return interpretation

    if len(feature_names) != pca_object.n_features_in_:
        print(f"Ошибка интерпретации PCA: несоответствие числа признаков ({len(feature_names)}) и ожидаемого PCA ({pca_object.n_features_in_}).")
        return interpretation

    for i, comp_loadings_array in enumerate(pca_object.components_):
        comp_name = f"{component_prefix}_{i+1}"
        # Составляем пары (признак, вес) и сортируем по убыванию модуля веса
        feature_weights = sorted(zip(feature_names, comp_loadings_array), key=lambda x: abs(x[1]), reverse=True)
        interpretation[comp_name] = [(feature, round(float(weight), 4)) for feature, weight in feature_weights[:n_top_features]]
    return interpretation
