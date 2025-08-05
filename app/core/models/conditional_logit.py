import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import L1MultinomialResultsWrapper, MultinomialResultsWrapper
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from typing import Any, Optional, Callable, cast, Union, Dict


from ..processing.column_helper import clean_col_name, identify_column_roles
from ..processing.feature_engineering import (
    apply_aggregation_strategy,
    create_queue_level_features,
    encode_demographics,
)
from ..processing.pca_processor import run_per_shop_pca
from .. import config as global_config

def prepare_long_format_for_clogit(
    df_wide_original_indexed: pd.DataFrame,
    y_series_wide: pd.Series,
    all_pca_components_wide_df: Optional[pd.DataFrame],
    all_popagg_wide_df: Optional[pd.DataFrame],
    all_queue_level_wide_df: Optional[pd.DataFrame],
    pk_vars_dict_wide: dict[str, float], 
    demographics_df_wide: Optional[pd.DataFrame],
    all_shop_names_in_y_order: list[str],
    base_shop_name_for_asc: str,
    config_params: Dict[str, Any],
    fit_objects: bool = True,
    scalers_ref_long_format: Optional[dict[str, StandardScaler]] = None,
    imputers_ref_long_format: Optional[dict[str, SimpleImputer]] = None,
    clean_name_func: Callable[[str], str] = clean_col_name
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, dict[str, StandardScaler], dict[str, SimpleImputer], list[str]]:
    """Преобразует данные из широкого в длинный формат для модели CLogit.

    В широком формате одна строка = одно наблюдение. В длинном формате одна строка =
    одна альтернатива для одного наблюдения. Эта функция перебирает каждое
    наблюдение и каждую доступную ему альтернативу, создавая строку в длинном
    формате. Атрибуты, специфичные для альтернативы (например, PCA-компоненты
    магазина), помещаются в "общие" (generic) столбцы.

    Args:
        df_wide_original_indexed: DataFrame с исходными данными в широком формате.
        y_series_wide: Серия с фактическим выбором для каждого наблюдения.
        all_pca_components_wide_df: DataFrame с PCA-компонентами для каждого магазина.
        all_popagg_wide_df: DataFrame с агрегированными показателями популярности.
        all_queue_level_wide_df: DataFrame с показателями очередей.
        pk_vars_dict_wide: Словарь с индексами цен.
        demographics_df_wide: DataFrame с закодированными демографическими признаками.
        all_shop_names_in_y_order: Список всех возможных альтернатив (магазинов).
        base_shop_name_for_asc: Название базового магазина (для него не создается ASC).
        config_params: Словарь с параметрами конфигурации.
        fit_objects: Если True, обучает новые импьютеры и скейлеры. Если False,
            применяет существующие (режим предсказания).
        scalers_ref_long_format: Существующие скейлеры для применения.
        imputers_ref_long_format: Существующие импьютеры для применения.
        clean_name_func: Функция для очистки имен столбцов.

    Returns:
        Кортеж, содержащий:
        - df_long: DataFrame в длинном формате.
        - y_long_series_out: Целевая переменная (dummy `chosen_alt_dummy`) в длинном формате.
        - X_long_final_df: Финальная матрица признаков X для модели.
        - current_scalers_long_dict: Словарь с обученными/использованными скейлерами.
        - current_imputers_long_dict: Словарь с обученными/использованными импьютерами.
        - predictor_names_for_X_long: Список имен всех предикторов.
    """
    # Код для определения префиксов и имен столбцов
    num_obs_wide = len(y_series_wide)
    alternatives_list = all_shop_names_in_y_order

    if not alternatives_list:
        return pd.DataFrame(), pd.Series(dtype=float), pd.DataFrame(), {}, {}, []

    generic_pca_col_prefix = config_params.get('GENERIC_PCA_ATTR_COL_PREFIX_LONG', global_config.GENERIC_PCA_ATTR_COL_PREFIX_LONG)
    generic_popagg_col_name = config_params.get('GENERIC_POPAGG_COL_NAME_LONG', global_config.GENERIC_POPAGG_COL_NAME_LONG)
    generic_queue_level_col_name = config_params.get('GENERIC_QUEUE_LEVEL_COL_NAME_LONG', global_config.GENERIC_QUEUE_LEVEL_COL_NAME_LONG)
    generic_popagg_x_thirdplace_col_name = config_params.get('GENERIC_POPAGG_X_THIRDPLACE_COL_NAME_LONG', global_config.GENERIC_POPAGG_X_THIRDPLACE_COL_NAME_LONG)
    generic_price_index_col_name = config_params.get('GENERIC_PRICE_INDEX_COL_NAME_LONG', global_config.GENERIC_PRICE_INDEX_COL_NAME_LONG)
    third_place_shops_list = config_params.get('THIRD_PLACE_SHOPS_DISPLAY_NAMES', global_config.THIRD_PLACE_SHOPS_DISPLAY_NAMES)
    include_queues_separately_flag = config_params.get('INCLUDE_QUEUES_SEPARATELY', global_config.INCLUDE_QUEUES_SEPARATELY)
    use_log_transform_popagg = config_params.get('USE_LOG_TRANSFORM_FOR_POPBAGG', global_config.USE_LOG_TRANSFORM_FOR_POPBAGG)
    include_price_index_clogit = config_params.get('INCLUDE_PRICE_INDEX_CLOGIT', global_config.INCLUDE_PRICE_INDEX_CLOGIT)


    long_data_rows: list[dict[str, Any]] = []
    max_pca_comps_per_shop = 0
    if all_pca_components_wide_df is not None and not all_pca_components_wide_df.empty:
        for shop_name_iter in alternatives_list:
            cleaned_shop_patsy_iter = clean_name_func(shop_name_iter)
            shop_pca_cols_iter = [
                col for col in all_pca_components_wide_df.columns if col.startswith(f"PC_{cleaned_shop_patsy_iter}_")
            ]
            max_pca_comps_per_shop = max(max_pca_comps_per_shop, len(shop_pca_cols_iter))

    generic_pca_col_names_long = [f"{generic_pca_col_prefix}_{k+1}" for k in range(max_pca_comps_per_shop)]
    predictor_names_for_X_long: list[str] = []

    for asc_shop_name in alternatives_list:
        if asc_shop_name != base_shop_name_for_asc:
            predictor_names_for_X_long.append(f"ASC_{clean_name_func(asc_shop_name)}")

    if max_pca_comps_per_shop > 0:
        predictor_names_for_X_long.extend(generic_pca_col_names_long)

    predictor_names_for_X_long.append(generic_popagg_col_name)
    predictor_names_for_X_long.append(generic_popagg_x_thirdplace_col_name)
    
    if include_price_index_clogit:
        predictor_names_for_X_long.append(generic_price_index_col_name)

    if include_queues_separately_flag:
        predictor_names_for_X_long.append(generic_queue_level_col_name)

    if demographics_df_wide is not None and not demographics_df_wide.empty:
        for demo_col_name_encoded_wide in demographics_df_wide.columns:
            for asc_shop_name_for_interaction in alternatives_list:
                if asc_shop_name_for_interaction != base_shop_name_for_asc:
                    predictor_names_for_X_long.append(f"{demo_col_name_encoded_wide}_X_ASC_{clean_name_func(asc_shop_name_for_interaction)}")
    
    predictor_names_for_X_long = sorted(list(set(predictor_names_for_X_long)))

    # Основной цикл: итерация по наблюдениям (внешний) и альтернативам (внутренний)
    for i in range(num_obs_wide):
        obs_idx_in_wide_df = df_wide_original_indexed.index[i]
        actual_choice_this_obs = y_series_wide.iloc[i] if y_series_wide is not None and i < len(y_series_wide) else None
        
        # Создание alternative-specific constants (ASC) - констант для каждой альтернативы
        # Базовая альтернатива не получает ASC для избежания мультиколлинеарности.
        for alt_idx, current_alt_name_iter in enumerate(alternatives_list):
            row_dict_long: dict[str, Any] = {
                'obs_id_original': obs_idx_in_wide_df, 'choice_id': i,
                'alt_id_in_choiceset': alt_idx, 'alt_name_text': current_alt_name_iter,
                'chosen_alt_dummy': 1 if actual_choice_this_obs == current_alt_name_iter else 0
            }
            for asc_shop_name in alternatives_list:
                if asc_shop_name != base_shop_name_for_asc:
                    row_dict_long[f"ASC_{clean_name_func(asc_shop_name)}"] = 1 if current_alt_name_iter == asc_shop_name else 0
            
            # Код для заполнения PCA, PopAgg, QueueLevel, PriceIndex)
            #
            # Ключевая логика здесь: значение атрибута, специфичного для current_alt_name_iter,
            # помещается в общий (generic) столбец. Например, значение из 'PC_ShopA_1'
            # попадает в столбец 'Generic_PC_Attr_1', когда current_alt_name_iter == 'ShopA'.
            
            # Создание интеракций (взаимодействий) между демографией и ASC.
            # Позволяет оценить, как демографические характеристики влияют на
            # базовое предпочтение того или иного магазина.
            cleaned_current_alt_patsy = clean_name_func(current_alt_name_iter)

            if all_pca_components_wide_df is not None and not all_pca_components_wide_df.empty and max_pca_comps_per_shop > 0:
                current_alt_pca_cols_in_wide_df = sorted([
                    col for col in all_pca_components_wide_df.columns if col.startswith(f"PC_{cleaned_current_alt_patsy}_")
                ])
                for k_pca in range(max_pca_comps_per_shop):
                    generic_pca_name = generic_pca_col_names_long[k_pca]
                    row_dict_long[generic_pca_name] = all_pca_components_wide_df.loc[obs_idx_in_wide_df, current_alt_pca_cols_in_wide_df[k_pca]] \
                        if k_pca < len(current_alt_pca_cols_in_wide_df) and current_alt_pca_cols_in_wide_df[k_pca] in all_pca_components_wide_df.columns \
                        else 0.0
            elif max_pca_comps_per_shop > 0: 
                for k_pca in range(max_pca_comps_per_shop): row_dict_long[generic_pca_col_names_long[k_pca]] = 0.0

            popagg_value_for_current_alt = 0.0
            if all_popagg_wide_df is not None and not all_popagg_wide_df.empty:
                popagg_col_prefix_wide = "LogPopAgg" if use_log_transform_popagg else "PopAgg"
                popagg_col_for_current_alt_in_wide_df = f"{popagg_col_prefix_wide}_{cleaned_current_alt_patsy}"
                if popagg_col_for_current_alt_in_wide_df in all_popagg_wide_df.columns:
                    popagg_value_for_current_alt = all_popagg_wide_df.loc[obs_idx_in_wide_df, popagg_col_for_current_alt_in_wide_df]
            
            numeric_popagg = pd.to_numeric(popagg_value_for_current_alt, errors='coerce')
            row_dict_long[generic_popagg_col_name] = numeric_popagg if pd.notna(numeric_popagg) else 0.0
            
            is_third_place_current_alt = 1 if current_alt_name_iter in third_place_shops_list else 0
            row_dict_long[generic_popagg_x_thirdplace_col_name] = (numeric_popagg if pd.notna(numeric_popagg) else 0.0) * is_third_place_current_alt
            
            if include_price_index_clogit:
                pk_value_for_current_alt = pk_vars_dict_wide.get(current_alt_name_iter, 0.0)
                row_dict_long[generic_price_index_col_name] = pk_value_for_current_alt if pd.notna(pk_value_for_current_alt) else 0.0


            if include_queues_separately_flag:
                queue_level_value_current_alt = 0.0
                if all_queue_level_wide_df is not None and not all_queue_level_wide_df.empty:
                    queue_col_for_current_alt_in_wide_df = f"QueueLevel_{cleaned_current_alt_patsy}"
                    if queue_col_for_current_alt_in_wide_df in all_queue_level_wide_df.columns:
                        queue_level_value_current_alt = all_queue_level_wide_df.loc[obs_idx_in_wide_df, queue_col_for_current_alt_in_wide_df]
                row_dict_long[generic_queue_level_col_name] = queue_level_value_current_alt if pd.notna(queue_level_value_current_alt) else 0.0

            if demographics_df_wide is not None and not demographics_df_wide.empty:
                for demo_col_name_encoded_wide in demographics_df_wide.columns:
                    demo_val_this_obs = demographics_df_wide.loc[obs_idx_in_wide_df, demo_col_name_encoded_wide]
                    for asc_shop_name_for_interaction in alternatives_list:
                        if asc_shop_name_for_interaction != base_shop_name_for_asc:
                            interaction_col_name = f"{demo_col_name_encoded_wide}_X_ASC_{clean_name_func(asc_shop_name_for_interaction)}"
                            row_dict_long[interaction_col_name] = demo_val_this_obs if (current_alt_name_iter == asc_shop_name_for_interaction and pd.notna(demo_val_this_obs)) else 0.0
            long_data_rows.append(row_dict_long)

    df_long = pd.DataFrame(long_data_rows)
    if df_long.empty:
        return pd.DataFrame(), pd.Series(dtype=float), pd.DataFrame(), {}, {}, []

    y_long_series_out = df_long['chosen_alt_dummy']
    for pred_name in predictor_names_for_X_long:
        if pred_name not in df_long.columns:
            df_long[pred_name] = 0.0
    X_long_unscaled_df = df_long[predictor_names_for_X_long].copy()

    # Разделение столбцов на те, которые нужно масштабировать, и те, которые не нужно (ASC, dummy)
    cols_to_scale_in_long = [
        col for col in predictor_names_for_X_long
        if not col.startswith("ASC_") and
           not col.startswith("enc_") and
           (not col.startswith("enc_") or "_X_ASC_" not in col) and
           col != generic_price_index_col_name
    ]
    
    actual_cols_to_scale_in_long_df = [col for col in cols_to_scale_in_long if col in X_long_unscaled_df.columns]
    
    X_to_scale_subset_unscaled = X_long_unscaled_df[actual_cols_to_scale_in_long_df].copy()
    X_not_to_scale_subset = X_long_unscaled_df.drop(columns=actual_cols_to_scale_in_long_df, errors='ignore').copy()

    current_scalers_long_dict = scalers_ref_long_format if scalers_ref_long_format is not None else {}
    current_imputers_long_dict = imputers_ref_long_format if imputers_ref_long_format is not None else {}
    X_to_scale_subset_scaled = X_to_scale_subset_unscaled.copy()

    if not X_to_scale_subset_scaled.empty:
        imputer_key = 'attributes_long' 

        # Логика обучения (fit_objects=True) или применения (fit_objects=False)
        # импьютеров и скейлеров. Это позволяет использовать функцию как для обучения,
        # так и для предсказания.
        if fit_objects:
            imputer_attr_long = SimpleImputer(strategy='median')
            X_to_scale_imputed_vals = imputer_attr_long.fit_transform(X_to_scale_subset_scaled)
            X_to_scale_subset_scaled = pd.DataFrame(data=X_to_scale_imputed_vals, columns=actual_cols_to_scale_in_long_df, index=X_to_scale_subset_scaled.index)
            current_imputers_long_dict[imputer_key] = imputer_attr_long

            scaler_attr_long = StandardScaler()
            X_to_scale_final_vals = scaler_attr_long.fit_transform(X_to_scale_subset_scaled)
            X_to_scale_subset_scaled = pd.DataFrame(X_to_scale_final_vals, columns=actual_cols_to_scale_in_long_df, index=X_to_scale_subset_scaled.index)
            current_scalers_long_dict[imputer_key] = scaler_attr_long
        else: 
            if imputer_key in current_imputers_long_dict and current_imputers_long_dict[imputer_key] is not None:
                imputer_to_apply = cast(SimpleImputer, current_imputers_long_dict[imputer_key])
                if list(X_to_scale_subset_scaled.columns) == list(getattr(imputer_to_apply, 'feature_names_in_', X_to_scale_subset_scaled.columns)):
                    X_to_scale_imputed_vals = imputer_to_apply.transform(X_to_scale_subset_scaled)
                    X_to_scale_subset_scaled = pd.DataFrame(data=np.asarray(X_to_scale_imputed_vals), columns=actual_cols_to_scale_in_long_df, index=X_to_scale_subset_scaled.index)
                else:
                    X_to_scale_subset_scaled = X_to_scale_subset_scaled.fillna(0) 
            else:
                X_to_scale_subset_scaled = X_to_scale_subset_scaled.fillna(0)

            if imputer_key in current_scalers_long_dict and current_scalers_long_dict[imputer_key] is not None:
                scaler_to_apply = cast(StandardScaler, current_scalers_long_dict[imputer_key])
                if list(X_to_scale_subset_scaled.columns) == list(getattr(scaler_to_apply, 'feature_names_in_', X_to_scale_subset_scaled.columns)): # type: ignore
                    X_to_scale_final_vals = scaler_to_apply.transform(X_to_scale_subset_scaled)
                    X_to_scale_subset_scaled = pd.DataFrame(X_to_scale_final_vals, columns=actual_cols_to_scale_in_long_df, index=X_to_scale_subset_scaled.index)
            X_to_scale_subset_scaled.fillna(0, inplace=True) 

    X_long_final_df = pd.DataFrame(index=X_long_unscaled_df.index)
    for col_name in predictor_names_for_X_long:
        if col_name in X_to_scale_subset_scaled.columns:
            X_long_final_df[col_name] = X_to_scale_subset_scaled[col_name]
        elif col_name in X_not_to_scale_subset.columns:
            X_long_final_df[col_name] = X_not_to_scale_subset[col_name]
        else:
            X_long_final_df[col_name] = 0.0 
    
    if X_long_final_df.isna().any().any(): X_long_final_df.fillna(0, inplace=True)
    
    return df_long, y_long_series_out, X_long_final_df, current_scalers_long_dict, current_imputers_long_dict, predictor_names_for_X_long


def fit_conditional_logit_l1(
    y_long_input: pd.Series,
    X_long_input: pd.DataFrame,
    alpha_l1_val: float = 0.1,
    verbose: bool = True
) -> tuple[Optional[Union[L1MultinomialResultsWrapper, MultinomialResultsWrapper]], bool, list[str], Optional[str]]:
    """Обучает модель CLogit, используя L1-регуляризацию с откатом к стандартному fit.

    Эта функция пытается обучить модель с L1-регуляризацией (`fit_regularized`),
    которая помогает в отборе признаков и борется с мультиколлинеарностью.
    Если L1-fit не сходится или вызывает ошибку (например, PerfectSeparationError),
    функция автоматически переключается на стандартный метод Ньютона (`fit`).

    Args:
        y_long_input: Целевая переменная в длинном формате.
        X_long_input: Матрица признаков в длинном формате.
        alpha_l1_val: Коэффициент L1-регуляризации.
        verbose: Флаг для вывода отладочной информации.

    Returns:
        Кортеж, содержащий:
        - clogit_results_obj: Объект с результатами модели от statsmodels или None.
        - fit_success: Флаг, указывающий на успешность обучения.
        - final_predictors_in_model: Список предикторов, вошедших в финальную модель.
        - fit_method_used: Строка, описывающая использованный метод ('l1', 'newton', код ошибки).
    """
    clogit_results_obj = None
    fit_success = False
    final_predictors_in_model: list[str] = []
    fit_method_used: Optional[str] = None

    if X_long_input.empty or y_long_input.empty or X_long_input.shape[0] != y_long_input.shape[0]:
        if verbose: print("  Fit CLogit Error: X_long or y_long is empty or mismatched.")
        return None, False, [], "input_error"

    X_for_fit = X_long_input.copy()
    if X_for_fit.isna().any().any():
        if verbose: print("  NaNs found in X_for_fit. Imputing with median for fitting.")
        for col in X_for_fit.columns[X_for_fit.isna().any()]:
            median_val = X_for_fit[col].median()
            X_for_fit[col].fillna(median_val if pd.notna(median_val) else 0, inplace=True)
        if X_for_fit.isna().any().any(): 
             if verbose: print("  Still NaNs after median imputation. Filling with 0.")
             X_for_fit.fillna(0, inplace=True)
    
    y_fit_input = y_long_input.squeeze().astype(int)

    try:
        # Первая попытка: обучение с L1-регуляризацией.
        if verbose: print(f"  Attempting L1 regularization with alpha={alpha_l1_val}...")
        model_obj_clogit_l1 = sm.MNLogit(y_fit_input, X_for_fit) 
        clogit_results_obj = model_obj_clogit_l1.fit_regularized(
            method='l1', alpha=alpha_l1_val, maxiter=1000, disp=False,
            trim_mode='auto', auto_trim_tol=1e-5, Pdynamic_tol=False
        )
        # Проверка на сходимость и валидность результатов L1-модели
        if not getattr(clogit_results_obj, 'mle_retvals', {}).get('converged', False) or \
           clogit_results_obj.params.isna().any().any() or \
           np.isnan(clogit_results_obj.llf):
            raise ValueError("L1 fit did not converge or produced invalid results.")
            
        fit_success, fit_method_used = True, 'l1'
        if verbose: print(f"  L1 fit successful. LLF: {clogit_results_obj.llf:.2f}")

    except PerfectSeparationError as e_pse:
        if verbose: print(f"  L1 fit error (PerfectSeparationError): {e_pse}. Trying standard fit...")
        fit_method_used = 'l1_perfect_separation_error'
    except Exception as e_l1_clogit_final:
        # Обработка исключений от L1-fit.
        if verbose: print(f"  L1 fit error: {type(e_l1_clogit_final).__name__} - {e_l1_clogit_final}. Trying standard fit...")
        fit_method_used = f'l1_exception_{type(e_l1_clogit_final).__name__}'
    
    # Если L1-fit не удался, пробуем стандартный метод.
    if not fit_success: 
        try:
            if verbose and fit_method_used: 
                print("    Fallback: Attempting standard MNLogit fit (Newton)...")
            elif verbose: 
                 print("  Attempting standard MNLogit fit (Newton)...")

            model_obj_clogit_std = sm.MNLogit(y_fit_input, X_for_fit)
            clogit_results_obj = model_obj_clogit_std.fit(method='newton', maxiter=500, disp=False)
            
            # Проверка на сходимость и валидность результатов стандартной модели
            if not getattr(clogit_results_obj, 'mle_retvals', {}).get('converged', False) or \
               clogit_results_obj.params.isna().any().any() or \
               np.isnan(clogit_results_obj.llf):
                raise ValueError("Standard fit did not converge or produced invalid results.")

            fit_success, fit_method_used = True, 'newton'
            if verbose: print(f"    Standard fit successful. LLF: {clogit_results_obj.llf:.2f}")
        except PerfectSeparationError as e_pse_std:
            if verbose: print(f"    Standard fit error (PerfectSeparationError): {e_pse_std}. Model estimation failed.")
            fit_success = False
            fit_method_used = fit_method_used + '_then_newton_pse' if fit_method_used else 'newton_perfect_separation_error'
        except Exception as e_std_fit_clogit:
            # Обработка исключений от стандартного fit.
            if verbose: print(f"    Standard fit error: {type(e_std_fit_clogit).__name__} - {e_std_fit_clogit}. Model estimation failed.")
            fit_success = False
            fit_method_used = fit_method_used + f'_then_newton_exception_{type(e_std_fit_clogit).__name__}' if fit_method_used else f'newton_exception_{type(e_std_fit_clogit).__name__}'

    # Если обучение прошло успешно, извлекаем итоговый список предикторов.
    if fit_success and clogit_results_obj is not None:
        params_object = clogit_results_obj.params
        if isinstance(params_object, pd.DataFrame): params_series = params_object.iloc[:,0]
        elif isinstance(params_object, pd.Series): params_series = params_object
        else: 
            if verbose: print("  Warning: Model parameters are not Series or DataFrame.")
            params_series = pd.Series()

        final_predictors_in_model = params_series.index[params_series.abs() > 1e-6].tolist()
        final_predictors_in_model = [p for p in final_predictors_in_model if p in X_for_fit.columns]
    
    return clogit_results_obj, fit_success, final_predictors_in_model, fit_method_used


def predict_clogit(
    df_wide_new_data: pd.DataFrame,
    clogit_model_results: Union[L1MultinomialResultsWrapper, MultinomialResultsWrapper],
    artifacts: Dict[str, Any], 
    config_params: Dict[str, Any]
) -> Optional[pd.DataFrame]:
    """Генерирует предсказания с помощью обученной модели CLogit на новых данных.

    Эта функция представляет собой конвейер (inference pipeline), который
    воспроизводит все шаги подготовки данных, использованные при обучении,
    но в режиме применения (используя сохраненные артефакты).

    Args:
        df_wide_new_data: Новый DataFrame в широком формате для предсказания.
        clogit_model_results: Обученный объект модели statsmodels.
        artifacts: Словарь с артефактами обучения (скейлеры, импьютеры, PCA-объекты,
                   энкодеры, списки альтернатив и т.д.).
        config_params: Словарь с параметрами конфигурации.

    Returns:
        DataFrame с вероятностями выбора каждой альтернативы и колонкой с
        предсказанным выбором (`predicted_choice_clogit`), или None в случае ошибки.
    """
    try:
        # 1. Извлечение всех необходимых артефактов из словаря.
        # Крайне важно, чтобы все объекты (скейлеры, PCA и т.д.) были теми же,
        # что использовались при обучении.
        shop_names_cfg = config_params.get('SHOP_NAMES_CONFIG', global_config.SHOP_NAMES_CONFIG)
        # PK и информация о модели из артефактов
        pk_vars_dict_wide = artifacts.get('pk_variables_for_model_dict_clogit') 
        all_alternatives = artifacts.get('ALL_SHOP_NAMES_ORDERED_TRAIN_clogit') 
        base_alternative_clogit = artifacts.get('BASE_SHOP_FOR_clogit')      
        
        # Артефакты PCA по магазинам
        shop_pca_objects = artifacts.get('shop_pca_objects_clogit')
        shop_scalers = artifacts.get('shop_scalers_clogit')
        shop_imputers = artifacts.get('shop_imputers_clogit')
        shop_pca_attribute_names_map = artifacts.get('shop_pca_feature_names_clogit')
        
        # Артефакты кодирования демографии (новая структура)
        # demo_encoders теперь {'ordinal': {...}, 'ohe': {...}}
        demo_encoders = artifacts.get('demo_encoders_clogit') 
        
        # Артефакты для long-формата
        scalers_long_format = artifacts.get('scalers_long_train_clogit')
        imputers_long_format = artifacts.get('imputers_long_train_clogit')

        # Проверка ключевых артефактов
        if not all_alternatives or base_alternative_clogit is None:
            print("Error predict_clogit: Missing key config/artifacts (alternatives, base_shop).")
            return None
        if not demo_encoders or (not demo_encoders.get('ordinal') and not demo_encoders.get('ohe')):
             print("Error predict_clogit: Missing demographic encoders (demo_encoders_clogit).")
             return None
        if not scalers_long_format or not imputers_long_format:
            print("Error predict_clogit: Missing scalers/imputers for long format transformation.")
            return None

        df_prepared = df_wide_new_data.copy()
        target_col_name = config_params.get('TARGET_COLUMN_NEW', global_config.TARGET_COLUMN_NEW)

        # 2. Воспроизведение всего пайплайна Feature Engineering на новых данных.
        # 2.1 Идентификация ролей колонок.
        _, _, proxy_groups_new, shop_specific_attrs_new, demo_cols_new_raw_names = identify_column_roles(
            df_prepared, target_col_name, shop_names_cfg,
            config_params.get('POPULARITY_PATTERN_RE', global_config.POPULARITY_PATTERN_RE),
            config_params.get('TRENDINESS_PATTERN_RE', global_config.TRENDINESS_PATTERN_RE),
            config_params.get('QUEUE_PATTERN_RE', global_config.QUEUE_PATTERN_RE)
        )
        
        # 2.2 Создание PopAgg и QueueLevel.
        df_fe = df_prepared.copy()
        agg_cols_map_new = {}
        if any(pg_key in proxy_groups_new for pg_key in ['popularity', 'trendiness']):
            df_fe, agg_cols_map_new = apply_aggregation_strategy(
                df_input=df_fe, proxy_groups_dict=proxy_groups_new,
                shop_names_to_aggregate=list(shop_names_cfg.values()),
                clean_name_func=clean_col_name,
                include_queues_in_popagg=config_params.get('INCLUDE_QUEUES_IN_POPAGG', global_config.INCLUDE_QUEUES_IN_POPAGG),
                use_log_transform_pop=config_params.get('USE_LOG_TRANSFORM_FOR_POPBAGG', global_config.USE_LOG_TRANSFORM_FOR_POPBAGG),
                log_addition_const_param=config_params.get('LOG_ADDITION_CONSTANT_FOR_POPBAGG', global_config.LOG_ADDITION_CONSTANT_FOR_POPBAGG)
            )
        all_popagg_wide_new = df_fe[[col for col in agg_cols_map_new.values() if col in df_fe.columns]] if agg_cols_map_new else pd.DataFrame(index=df_fe.index)

        queue_level_cols_map_new = {}
        if config_params.get('INCLUDE_QUEUES_SEPARATELY', global_config.INCLUDE_QUEUES_SEPARATELY) and 'queues' in proxy_groups_new:
            df_fe, queue_level_cols_map_new = create_queue_level_features(
                df=df_fe, proxy_groups_dict=proxy_groups_new,
                shop_names_config=shop_names_cfg, clean_name_func=clean_col_name,
                df_train_for_median=artifacts.get("df_train_raw_sample_for_queue_median_clogit")
            )
        all_queue_level_wide_new = df_fe[[col for col in queue_level_cols_map_new.values() if col in df_fe.columns]] if queue_level_cols_map_new else pd.DataFrame(index=df_fe.index)
        
        # 2.3 Применение обученных энкодеров для демографии.
        # Извлекаем списки колонок для Ordinal и OHE из config_params (они должны были быть использованы при обучении)
        ordinal_demo_cols_cfg = config_params.get('DEMO_COLS_ORDINAL', global_config.DEMO_COLS_ORDINAL)
        ohe_demo_cols_cfg = config_params.get('DEMO_COLS_OHE', global_config.DEMO_COLS_OHE)
        ohe_min_freq_cfg = config_params.get('OHE_MIN_FREQUENCY_DEMO', global_config.OHE_MIN_FREQUENCY_DEMO)
        ohe_handle_unknown_cfg = config_params.get('OHE_HANDLE_UNKNOWN_DEMO', global_config.OHE_HANDLE_UNKNOWN_DEMO)

        # Фильтруем по реально существующим демо-колонкам в новых данных
        actual_ordinal_cols_predict = [col for col in ordinal_demo_cols_cfg if col in demo_cols_new_raw_names]
        actual_ohe_cols_predict = [col for col in ohe_demo_cols_cfg if col in demo_cols_new_raw_names]
        
        # Если для CLogit не были явно заданы списки в конфиге, а демо-колонки есть, применяем Ordinal ко всем (старое поведение)
        if not actual_ordinal_cols_predict and not actual_ohe_cols_predict and demo_cols_new_raw_names:
            actual_ordinal_cols_predict = demo_cols_new_raw_names

        df_fe_with_encoded_demo, _, _ = encode_demographics(
            df_main=df_fe,
            ordinal_cols=actual_ordinal_cols_predict,
            ohe_cols=actual_ohe_cols_predict,
            clean_name_func=clean_col_name,
            missing_value_placeholder_param=global_config.DEFAULT_MISSING_ORDINAL_CATEGORY,
            encoders_ref=demo_encoders,
            ohe_min_frequency=ohe_min_freq_cfg,
            ohe_handle_unknown=ohe_handle_unknown_cfg
        )
        # Извлекаем все закодированные демо-колонки (enc_ord_* и enc_ohe_*)
        encoded_demographics_cols_new_names = [
            col for col in df_fe_with_encoded_demo.columns if col.startswith("enc_ord_") or col.startswith("enc_ohe_")
        ]
        encoded_demographics_df_new = df_fe_with_encoded_demo[encoded_demographics_cols_new_names].copy() if encoded_demographics_cols_new_names else pd.DataFrame(index=df_fe.index)
        
        # 2.4 Применение обученных PCA-объектов к атрибутам магазинов.
        all_shop_pca_components_new_df, _, _, _, _ = run_per_shop_pca(
            df_full=df_fe, # Исходные атрибуты для PCA (до добавления закодированной демографии)
            shop_specific_attributes_map=shop_specific_attrs_new,
            shop_names_config=shop_names_cfg,
            clean_name_func=clean_col_name,
            fit_mode=False, 
            existing_shop_pca_objects=shop_pca_objects,
            existing_shop_scalers=shop_scalers,
            existing_shop_imputers=shop_imputers,
            existing_shop_attribute_names=shop_pca_attribute_names_map
        )
        if all_shop_pca_components_new_df is None :
            all_shop_pca_components_new_df = pd.DataFrame(index=df_fe.index)

        dummy_y_series_new = pd.Series([all_alternatives[0]] * len(df_fe), index=df_fe.index)

        # 3. Преобразование новых данных в длинный формат.
        # Используется та же функция, что и при обучении, но с флагом fit_objects=False.
        df_long_new, _, X_long_new_processed, _, _, _ = prepare_long_format_for_clogit(
            df_wide_original_indexed=df_fe,
            y_series_wide=dummy_y_series_new,
            all_pca_components_wide_df=all_shop_pca_components_new_df,
            all_popagg_wide_df=all_popagg_wide_new,
            all_queue_level_wide_df=all_queue_level_wide_new,
            pk_vars_dict_wide=pk_vars_dict_wide if config_params.get('INCLUDE_PRICE_INDEX_CLOGIT', False) else {}, #type: ignore
            demographics_df_wide=encoded_demographics_df_new,
            all_shop_names_in_y_order=all_alternatives,
            base_shop_name_for_asc=base_alternative_clogit,
            config_params=config_params, 
            fit_objects=False, 
            scalers_ref_long_format=scalers_long_format,
            imputers_ref_long_format=imputers_long_format
        )

        if X_long_new_processed.empty:
            print("Error predict_clogit: X_long_new_processed is empty after preparation.")
            return None

        # 4. Выравнивание столбцов и предсказание.
        # Столбцы в X должны точно соответствовать тем, что ожидает модель.
        # .reindex() гарантирует это, заполняя недостающие столбцы нулями.
        expected_cols_for_predict = clogit_model_results.model.exog_names
        X_for_predict_final = X_long_new_processed.reindex(columns=expected_cols_for_predict, fill_value=0)
        
        if X_for_predict_final.isna().any().any():
            print("Warning predict_clogit: NaN found in X_for_predict_final. Filling with 0.")
            X_for_predict_final.fillna(0, inplace=True)

        pred_probs_long_new = clogit_model_results.predict(X_for_predict_final)
        
        if isinstance(pred_probs_long_new, pd.DataFrame):
            if pred_probs_long_new.shape[1] == 1:
                pred_utility_long_new = pred_probs_long_new.iloc[:, 0]
            elif pred_probs_long_new.shape[1] > 1 and 1 in pred_probs_long_new.columns: 
                pred_utility_long_new = pred_probs_long_new[1]
            else: 
                print(f"Warning predict_clogit: predict returned df shape {pred_probs_long_new.shape}. Using last column as utility.")
                pred_utility_long_new = pred_probs_long_new.iloc[:, -1]
        elif isinstance(pred_probs_long_new, np.ndarray) and pred_probs_long_new.ndim == 2 and pred_probs_long_new.shape[1] == 1:
            pred_utility_long_new = pd.Series(pred_probs_long_new.ravel(), index=df_long_new.index)
        elif isinstance(pred_probs_long_new, (pd.Series, np.ndarray)): 
            pred_utility_long_new = pd.Series(pred_probs_long_new.ravel(), index=df_long_new.index)
        else:
            print("Error predict_clogit: Unexpected format from model.predict().")
            return None

        # 5. Постобработка: находим выбор с максимальной "полезностью" и считаем вероятности.
        df_long_new['predicted_utility'] = pred_utility_long_new.values
        idx_max_utility_new = df_long_new.groupby('choice_id')['predicted_utility'].idxmax()
        predicted_choices_df_wide = df_long_new.loc[idx_max_utility_new].copy()
        
        obs_id_to_choice_id = pd.Series(range(len(df_wide_new_data)), index=df_wide_new_data.index)
        choice_id_to_obs_id = pd.Series(obs_id_to_choice_id.index, index=obs_id_to_choice_id.values)
        
        predicted_choices_df_wide['original_index'] = predicted_choices_df_wide['choice_id'].map(choice_id_to_obs_id)
        predicted_choices_series = predicted_choices_df_wide.set_index('original_index')['alt_name_text']
        predicted_choices_series.name = 'predicted_choice_clogit'
        
        final_predicted_choices = predicted_choices_series.reindex(df_wide_new_data.index)

        # Рассчитываем вероятности для каждой альтернативы через Softmax.
        # Вычитание максимума перед exp() - трюк для численной стабильности.
        df_long_new['predicted_probability'] = df_long_new.groupby('choice_id')['predicted_utility'].transform(
            lambda x: np.exp(x - x.max()) / np.sum(np.exp(x - x.max()))
        )
        
        # 6. Формирование итогового DataFrame в широком формате.
        probabilities_wide = df_long_new.pivot_table(
            index='choice_id', columns='alt_name_text', values='predicted_probability'
        )
        probabilities_wide.index = probabilities_wide.index.map(choice_id_to_obs_id) 
        probabilities_wide = probabilities_wide.reindex(df_wide_new_data.index) 

        result_df = probabilities_wide.copy()
        result_df['predicted_choice_clogit'] = final_predicted_choices
        
        return result_df

    except Exception as e:
        print(f"Error in predict_clogit: {type(e).__name__} - {e}")
        import traceback
        traceback.print_exc()
        return None