import pandas as pd
import numpy as np
import statsmodels.api as sm # type: ignore
from sklearn.preprocessing import StandardScaler
from typing import Any, Optional, Union, Dict
from statsmodels.discrete.discrete_model import MNLogit, MultinomialResults, L1MultinomialResultsWrapper, MultinomialResultsWrapper

from ..processing.column_helper import clean_col_name, identify_column_roles
from ..processing.feature_engineering import (
    apply_aggregation_strategy,
    create_queue_level_features,
    encode_demographics
)
from ..processing.pca_processor import run_general_pca
from .. import config as global_config


def _fit_mnlogit_model_iteration(
    X_to_scale_df_input: Optional[pd.DataFrame],
    X_pk_df_input: Optional[pd.DataFrame],
    y_target_input: pd.Series,
    base_category_for_y_check: Optional[str],
    alpha_l1_val: float = 0.1,
    p_value_threshold_fs: float = global_config.P_VALUE_THRESHOLD_MNLOGIT_FS,
    enable_feature_selection_bool: bool = False,
    verbose_fit_debug: bool = False,
    fit_scalers: bool = True,
    include_price_index_flag: bool = True
) -> tuple[Optional[Union[L1MultinomialResultsWrapper, MultinomialResultsWrapper]], bool, bool, Optional[pd.DataFrame], Optional[StandardScaler], list[str], list[str]]:
    """Внутренняя функция для итеративного обучения модели MNLogit.

    Реализует сложную логику обучения:
    - Может использовать L1-регуляризацию (если alpha > 0).
    - Может выполнять пошаговый отбор признаков "назад" (backward selection)
      на основе p-значений, если L1 не используется.
    - Внутри цикла отбора признаков на каждой итерации заново масштабирует
      данные, обучает модель и проверяет значимость предикторов.

    Args:
        X_to_scale_df_input: DataFrame с признаками, которые нужно масштабировать.
        X_pk_df_input: DataFrame с признаками индекса цен (не масштабируются).
        y_target_input: Целевая переменная (категориальная).
        alpha_l1_val: Значение альфа для L1-регуляризации.
        p_value_threshold_fs: Порог p-значения для отбора признаков.
        enable_feature_selection_bool: Включить отбор по p-значению.
        # ... (другие аргументы) ...

    Returns:
        Кортеж с результатами, включая объект модели, флаги успеха, финальный
        DataFrame X, обученный скейлер и списки использованных предикторов.
    """
    mnlogit_results_obj = None
    fit_success_flag = False 
    was_regularized_flag = False
    final_X_for_model_df_to_return: Optional[pd.DataFrame] = None
    alpha_l1_val = np.float64(alpha_l1_val)

    scaler_for_successful_fit: Optional[StandardScaler] = None
    final_selected_predictors_all_list: list[str] = []
    feature_names_for_fitted_scaler: list[str] = []

    if y_target_input is None or y_target_input.empty:
        if verbose_fit_debug: print("  MNL_fit_iter Error: y_target_input is empty.")
        return None, False, False, None, None, [], []
    
    y_target_input_str = y_target_input.astype(str)
    unique_y_cats = sorted(list(y_target_input_str.unique()))

    determined_base_for_info: Optional[str] = None
    if base_category_for_y_check and base_category_for_y_check in unique_y_cats:
        determined_base_for_info = base_category_for_y_check
        if verbose_fit_debug: print(f"  MNL_fit_iter Info: User-preferred base category '{determined_base_for_info}' is present in current y sample.")
    elif unique_y_cats and len(unique_y_cats) > 1:
        determined_base_for_info = unique_y_cats[0] 
        if verbose_fit_debug:
            pass

    if len(unique_y_cats) < 2:
         if verbose_fit_debug: print(f"  MNL_fit_iter Error: Not enough categories for MNLogit (found: {len(unique_y_cats)}).")
         return None, False, False, None, None, [], []

    if X_to_scale_df_input is not None and not X_to_scale_df_input.empty:
        valid_columns = X_to_scale_df_input.columns[X_to_scale_df_input.notna().any()]
        current_X_to_scale_df = X_to_scale_df_input[valid_columns].copy()
        for col in current_X_to_scale_df.columns:
            if current_X_to_scale_df[col].isnull().any():
                 median_val = current_X_to_scale_df[col].median()
                 current_X_to_scale_df[col].fillna(median_val if pd.notna(median_val) else 0, inplace=True)
        if current_X_to_scale_df.isnull().any().any():
            current_X_to_scale_df.fillna(0, inplace=True)
    else:
        current_X_to_scale_df = pd.DataFrame(index=y_target_input.index)

    current_X_pk_df = pd.DataFrame(index=y_target_input.index)
    if include_price_index_flag and X_pk_df_input is not None and not X_pk_df_input.empty:
        current_X_pk_df = X_pk_df_input.reindex(y_target_input.index).copy()
        current_X_pk_df.fillna(0, inplace=True)

    all_initial_predictors = []
    scaled_part_initial_names = []
    if not current_X_to_scale_df.empty:
        scaled_part_initial_names = sorted(list(current_X_to_scale_df.columns))
        all_initial_predictors.extend(scaled_part_initial_names)

    pk_part_initial_names = []
    if include_price_index_flag and not current_X_pk_df.empty:
        pk_part_initial_names = sorted(list(current_X_pk_df.columns))
        all_initial_predictors.extend(pk_part_initial_names)

    all_initial_predictors = sorted(list(set(all_initial_predictors)))
    current_loop_selected_predictors = all_initial_predictors[:]

    # Если включен отбор признаков, максимальное число итераций равно числу предикторов.
    max_fs_iterations = 1
    use_l1_regularization = alpha_l1_val > 1e-5 
    if enable_feature_selection_bool and not use_l1_regularization:
         max_fs_iterations = len(all_initial_predictors) + 1

    if verbose_fit_debug: print(f"  MNL_fit_iter Start: All_preds({len(current_loop_selected_predictors)}). Max_FS_iter: {max_fs_iterations}, L1_Alpha: {alpha_l1_val if use_l1_regularization else 'N/A'}")

    # Основной цикл отбора признаков. Прерывается, когда все предикторы значимы.
    for iteration_fs in range(max_fs_iterations):
        if verbose_fit_debug: print(f"  --- MNL_fit_iter FS Iter {iteration_fs + 1}/{max_fs_iterations} ---")
        if not current_loop_selected_predictors:
            if verbose_fit_debug: print("  MNL_fit_iter FS: No predictors left.")
            break

        current_loop_selected_scaled_part = [p for p in current_loop_selected_predictors if p in scaled_part_initial_names]
        current_loop_selected_pk_part = [p for p in current_loop_selected_predictors if p in pk_part_initial_names]

        X_iter_scaled_processed_df = pd.DataFrame(index=y_target_input.index)
        iter_loop_scaler_obj: Optional[StandardScaler] = None

        if current_loop_selected_scaled_part:
            X_iter_to_scale_unscaled_subset = current_X_to_scale_df[current_loop_selected_scaled_part].copy().astype(np.float64)
            if X_iter_to_scale_unscaled_subset.isnull().any().any():
                if verbose_fit_debug: print(f"  MNL_fit_iter WARNING: NaNs detected in X_iter_to_scale_unscaled_subset for FS iter {iteration_fs + 1} BEFORE scaling. Columns: {X_iter_to_scale_unscaled_subset.columns[X_iter_to_scale_unscaled_subset.isnull().any()].tolist()}. Filling with 0 for this iter.")
                X_iter_to_scale_unscaled_subset.fillna(0, inplace=True)

            iter_loop_scaler_obj = StandardScaler()
            X_clipped_for_scaling = np.clip(X_iter_to_scale_unscaled_subset.values, -10, 10) 
            X_iter_scaled_values = iter_loop_scaler_obj.fit_transform(X_clipped_for_scaling)
            X_iter_scaled_processed_df = pd.DataFrame(
                X_iter_scaled_values, columns=current_loop_selected_scaled_part, index=X_iter_to_scale_unscaled_subset.index
            )

        X_iter_pk_processed_df = pd.DataFrame(index=y_target_input.index)
        if include_price_index_flag and current_loop_selected_pk_part:
            X_iter_pk_processed_df = current_X_pk_df[current_loop_selected_pk_part].copy().astype(np.float64)
            X_iter_pk_processed_df = X_iter_pk_processed_df.clip(-10,10)

        dfs_for_logit_iter = []
        if not X_iter_scaled_processed_df.empty: dfs_for_logit_iter.append(X_iter_scaled_processed_df)
        if include_price_index_flag and not X_iter_pk_processed_df.empty: dfs_for_logit_iter.append(X_iter_pk_processed_df)

        X_for_logit_iter_unconst = pd.concat(dfs_for_logit_iter, axis=1) if dfs_for_logit_iter else pd.DataFrame(index=y_target_input.index)

        if X_for_logit_iter_unconst.empty:
            if verbose_fit_debug: print(f"  MNL_fit_iter: X_for_logit_iter_unconst is empty at FS iter {iteration_fs + 1}. Breaking FS loop.")
            break 

        X_for_logit_iter_unconst = X_for_logit_iter_unconst.clip(-25, 25)
        X_for_logit_iter_const = sm.add_constant(X_for_logit_iter_unconst, has_constant='add', prepend=True)
        if 'const' in X_for_logit_iter_const.columns: X_for_logit_iter_const['const'] = 1.0
        
        current_model_iter_results = None
        current_iter_fit_ok = False
        current_iter_regularized = False
        fit_exception_message = "No exception"

        try:
            model_iter = MNLogit(y_target_input_str, X_for_logit_iter_const, missing='drop')
            # Выбор метода обучения: L1-регуляризация или стандартный Ньютон
            if use_l1_regularization:
                if verbose_fit_debug: print(f"  MNL_fit_iter: Attempting L1 fit with alpha={alpha_l1_val}")
                current_model_iter_results = model_iter.fit_regularized(
                    method='l1', alpha=alpha_l1_val, maxiter=1000, disp=False, 
                    trim_mode='auto', auto_trim_tol=1e-4, Pdynamic_tol=False
                )
                current_iter_regularized = True
            else:
                if verbose_fit_debug: print(f"  MNL_fit_iter: Attempting Newton fit.")
                current_model_iter_results = model_iter.fit(method='newton', maxiter=500, disp=False)
            
            # Тщательная проверка на сходимость и валидность параметров
            if current_model_iter_results is None:
                if verbose_fit_debug: print("  MNL_fit_iter_check: Fit attempt returned None object.")
            else:
                converged = getattr(current_model_iter_results, 'mle_retvals', {}).get('converged', False)
                params_obj = current_model_iter_results.params
                params_are_valid = params_obj is not None
                if params_are_valid and isinstance(params_obj, pd.DataFrame):
                    params_are_valid = not params_obj.isna().any().any()
                elif params_are_valid and isinstance(params_obj, pd.Series):
                     params_are_valid = not params_obj.isna().any()
                
                llf_val = getattr(current_model_iter_results, 'llf', np.nan)
                llf_is_valid = not np.isnan(llf_val)

                if not converged:
                    if verbose_fit_debug: print(f"  MNL_fit_iter_check: NOT CONVERGED. Retvals: {getattr(current_model_iter_results, 'mle_retvals', {})}")
                if not params_are_valid:
                    if verbose_fit_debug: print(f"  MNL_fit_iter_check: PARAMS INVALID or NaN. Params head:\n{params_obj.head() if hasattr(params_obj, 'head') else 'N/A'}")
                if not llf_is_valid:
                    if verbose_fit_debug: print(f"  MNL_fit_iter_check: LLF INVALID or NaN. LLF: {llf_val}")

                if converged and params_are_valid and llf_is_valid:
                    current_iter_fit_ok = True
                    if verbose_fit_debug: print(f"  MNL_fit_iter_check: Fit SUCCESSFUL for this FS iter. LLF: {llf_val:.4f}")
                else:
                    if verbose_fit_debug: print("  MNL_fit_iter_check: One or more success conditions FAILED for this FS iter.")
        
        except Exception as e_fit:
            fit_exception_message = str(e_fit)
            if verbose_fit_debug: print(f"  MNL_fit_iter: EXCEPTION during model fit on FS iter {iteration_fs + 1}: {type(e_fit).__name__} - {e_fit}")
            current_iter_fit_ok = False
        
        if not current_iter_fit_ok and verbose_fit_debug:
            print(f"  MNL_fit_iter_summary: Fit FAILED for FS iter {iteration_fs + 1}. Regularized: {current_iter_regularized}. Alpha: {alpha_l1_val if use_l1_regularization else 'N/A'}. Exception: {fit_exception_message}")
            print(f"    X_for_logit_iter_const (shape {X_for_logit_iter_const.shape}, const NaNs: {X_for_logit_iter_const['const'].isna().sum() if 'const' in X_for_logit_iter_const else 'N/A'}):")
            print(f"      NaNs sum per column in X_unconst: {X_for_logit_iter_unconst.isna().sum().to_dict() if not X_for_logit_iter_unconst.empty else 'X_unconst_empty'}")
            print(f"    y_target_input_str (len {len(y_target_input_str)}, unique: {unique_y_cats}, NaNs: {pd.Series(y_target_input_str).isna().sum()})")

        if current_iter_fit_ok and current_model_iter_results is not None:
            fit_success_flag = True 
            mnlogit_results_obj = current_model_iter_results
            was_regularized_flag = current_iter_regularized
            final_X_for_model_df_to_return = X_for_logit_iter_const.copy() 
            
            scaler_for_successful_fit = iter_loop_scaler_obj 
            feature_names_for_fitted_scaler = current_loop_selected_scaled_part[:] 
            final_selected_predictors_all_list = list(X_for_logit_iter_unconst.columns) 

            # Если L1 не используется, но включен отбор признаков, проверяем p-значения.
            if not enable_feature_selection_bool or use_l1_regularization: 
                if verbose_fit_debug: print("  MNL_fit_iter FS: Stopping FS (FS disabled or L1 used).")
                break 

            pvals = mnlogit_results_obj.pvalues.drop('const', errors='ignore') 
            if pvals.empty:
                if verbose_fit_debug: print("  MNL_fit_iter FS: p-values DataFrame is empty. Stopping FS.")
                break

            # Находим минимальное p-значение для каждого предиктора по всем уравнениям модели.
            min_p_across_eqs = pvals.min(axis=1) 
            if min_p_across_eqs.empty:
                if verbose_fit_debug: print("  MNL_fit_iter FS: min_p_across_eqs is empty. Stopping FS.")
                break
            
            # Если максимальное из этих минимальных p-значений выше порога,
            # то удаляем этот "наименее значимый" предиктор.
            max_of_min_p = min_p_across_eqs.max()
            if max_of_min_p > p_value_threshold_fs:
                worst_predictor = min_p_across_eqs.idxmax()
                if worst_predictor in current_loop_selected_predictors:
                    current_loop_selected_predictors.remove(worst_predictor)
                    if verbose_fit_debug: print(f"  MNL_fit_iter FS: Removed predictor '{worst_predictor}' with max_min_p_value={max_of_min_p:.4f}")
                else: 
                    if verbose_fit_debug: print(f"  MNL_fit_iter FS: Worst predictor '{worst_predictor}' not found in current list. Stopping FS.")
                    break 
            else:
                if verbose_fit_debug: print(f"  MNL_fit_iter FS: All remaining predictors are significant (max_min_p_value={max_of_min_p:.4f} <= {p_value_threshold_fs}). Stopping FS.")
                break
        else: 
            if verbose_fit_debug: print(f"  MNL_fit_iter: Model did not pass checks or failed to fit in FS iter {iteration_fs + 1}. Breaking FS loop.")
            if iteration_fs == 0: 
                 fit_success_flag = False
            break 
    
    if fit_success_flag and mnlogit_results_obj:
        if verbose_fit_debug:
            print(f"\n  MNL_fit_iter COMPLETED SUCCESSFULLY. Final predictors (excl. const): {len(final_selected_predictors_all_list)}")
            print(f"    Scaled features in final model (used for scaler): {len(feature_names_for_fitted_scaler)}")
            if final_X_for_model_df_to_return is not None:
                print(f"    Columns in final_X_for_model_df_to_return: {list(final_X_for_model_df_to_return.columns)}")
    elif verbose_fit_debug:
        print(f"\n  MNL_fit_iter FAILED TO FIT a stable model after all FS iterations.")

    return (mnlogit_results_obj, fit_success_flag, was_regularized_flag,
            final_X_for_model_df_to_return, scaler_for_successful_fit,
            final_selected_predictors_all_list, feature_names_for_fitted_scaler)


def predict_mnlogit(
    df_new_data_wide: pd.DataFrame,
    mnlogit_model_results: Union[MultinomialResults, L1MultinomialResultsWrapper, MultinomialResultsWrapper],
    artifacts: Dict[str, Any],
    config_params: Dict[str, Any]
) -> Optional[pd.DataFrame]:
    """
    Генерирует предсказания с помощью обученной модели MNLogit на новых данных.

    Представляет собой конвейер (inference pipeline), который воспроизводит
    все шаги подготовки данных, использованные при обучении, в режиме применения
    (используя сохраненные артефакты).

    Args:
        df_new_data_wide: Новый DataFrame в широком формате для предсказания.
        mnlogit_model_results: Обученный объект модели statsmodels.
        artifacts: Словарь с артефактами обучения (скейлеры, PCA-объекты, энкодеры,
                   списки финальных предикторов и т.д.).
        config_params: Словарь с параметрами конфигурации.

    Returns:
        DataFrame с вероятностями выбора каждой категории и колонкой с
        предсказанным выбором (`predicted_choice_mnlogit`), или None в случае ошибки.
    """
    try:
        # 0. Извлечение конфигураций и артефактов
        include_pk_predict = config_params.get("INCLUDE_PRICE_INDEX_MNL", True)
        shop_names_cfg = config_params.get('SHOP_NAMES_CONFIG', global_config.SHOP_NAMES_CONFIG)
        pk_vars_dict_wide = artifacts.get('pk_variables_for_model_dict_mnlogit') # Для MNLogit ожидается {'pk_ShopName': val}
        
        # Артефакты для Общего PCA
        general_pca_object = artifacts.get('general_pca_object_mnl')
        general_pca_scaler = artifacts.get('general_pca_scaler_mnl')
        general_pca_imputer = artifacts.get('general_pca_imputer_mnl')
        general_pca_input_feature_names = artifacts.get('general_pca_input_feature_names_mnl') # Имена, на которых Общий PCA обучался

        # Артефакты для Демографического PCA (если он был)
        demo_pca_object = artifacts.get('demo_pca_object_mnl') # Может быть None
        demo_pca_scaler = artifacts.get('demo_pca_scaler_mnl')
        demo_pca_imputer = artifacts.get('demo_pca_imputer_mnl')
        demo_pca_input_feature_names = artifacts.get('demo_pca_input_feature_names_mnl') # Имена enc_* фичей, пошедших в Демо-PCA
        
        # Энкодеры для демографии (Ordinal/OHE), которые применялись ДО Демо-PCA или если Демо-PCA не было
        # general_model_demo_encoders_mnl это {'ordinal': {...}, 'ohe': {...}}
        trained_demo_encoders = artifacts.get('general_model_demo_encoders_mnl')
        
        # Артефакты для финального масштабирования перед моделью
        final_model_X_to_scale_scaler = artifacts.get('final_model_X_to_scale_scaler_mnl')
        feature_names_X_to_scale_scaler_was_fit_on = artifacts.get('feature_names_X_to_scale_scaler_was_fit_on_mnl')
        
        # Имена предикторов, которые ожидает модель (с константой)
        final_model_input_feature_names_from_artifact = artifacts.get('final_model_input_feature_names_mnl')
        
        # Упорядоченный список категорий из обучающих данных
        artifact_model_categories_ordered = artifacts.get('model_categories_ordered_mnl')

        # Ссылка на трейн-данные для медиан очередей
        df_train_for_queue_median_ref = artifacts.get('df_train_raw_sample_for_queue_median_mnl')


        # Проверки критических артефактов
        if not artifact_model_categories_ordered:
            print("Критическая ошибка predict_mnlogit: Артефакт 'model_categories_ordered_mnl' отсутствует.")
            return None
        if not final_model_input_feature_names_from_artifact:
            print("Критическая ошибка predict_mnlogit: Артефакт 'final_model_input_feature_names_mnl' отсутствует.")
            return None
        expected_model_predictors_no_const = [
            name for name in final_model_input_feature_names_from_artifact if name != 'const'
        ]
        if not expected_model_predictors_no_const: # Если только константа, то что-то не так
             print("Критическая ошибка predict_mnlogit: Список ожидаемых неконстантных предикторов пуст.")
             return None
        if not final_model_X_to_scale_scaler or not feature_names_X_to_scale_scaler_was_fit_on:
             print("Критическая ошибка predict_mnlogit: Отсутствуют артефакты для масштабирования X_to_scale (scaler или feature_names).")
             return None
        if not trained_demo_encoders: # Проверяем наличие хоть каких-то демо-энкодеров
             print("Критическая ошибка predict_mnlogit: Артефакт 'general_model_demo_encoders_mnl' отсутствует.")
             return None


        df_prepared_new = df_new_data_wide.copy()

        # 1. Идентификация ролей колонок
        pop_pattern = config_params.get('POPULARITY_PATTERN_RE', global_config.POPULARITY_PATTERN_RE)
        trend_pattern = config_params.get('TRENDINESS_PATTERN_RE', global_config.TRENDINESS_PATTERN_RE)
        queue_pattern = config_params.get('QUEUE_PATTERN_RE', global_config.QUEUE_PATTERN_RE)
        target_col_name = config_params.get('TARGET_COLUMN_NEW', global_config.TARGET_COLUMN_NEW)

        _, _, proxy_groups_new, shop_specific_attrs_new_dict, demo_cols_new_raw_names = identify_column_roles(
            df_prepared_new, target_col_name, shop_names_cfg, pop_pattern, trend_pattern, queue_pattern
        )
        general_attribute_cols_new = [col for sublist in shop_specific_attrs_new_dict.values() for col in sublist]

        # 2. Feature Engineering (PopAgg, QueueLevel)
        df_fe_new = df_prepared_new.copy()
        agg_cols_map_new = {}
        if any(pg_key in proxy_groups_new for pg_key in ['popularity', 'trendiness']):
            df_fe_new, agg_cols_map_new = apply_aggregation_strategy(
                df_input=df_fe_new, proxy_groups_dict=proxy_groups_new,
                shop_names_to_aggregate=list(shop_names_cfg.values()), clean_name_func=clean_col_name,
                include_queues_in_popagg=config_params.get('INCLUDE_QUEUES_IN_POPAGG', global_config.INCLUDE_QUEUES_IN_POPAGG),
                use_log_transform_pop=config_params.get('USE_LOG_TRANSFORM_FOR_POPBAGG', global_config.USE_LOG_TRANSFORM_FOR_POPBAGG),
                log_addition_const_param=config_params.get('LOG_ADDITION_CONSTANT_FOR_POPBAGG', global_config.LOG_ADDITION_CONSTANT_FOR_POPBAGG),
            )
        popagg_cols_new_names = [col for col in agg_cols_map_new.values() if col in df_fe_new.columns]
        popagg_df_new_wide = df_fe_new[popagg_cols_new_names].copy() if popagg_cols_new_names else pd.DataFrame(index=df_fe_new.index)

        queue_level_cols_map_new = {}
        if config_params.get('INCLUDE_QUEUES_SEPARATELY', global_config.INCLUDE_QUEUES_SEPARATELY) and 'queues' in proxy_groups_new:
            df_fe_new, queue_level_cols_map_new = create_queue_level_features(
                df=df_fe_new, proxy_groups_dict=proxy_groups_new, shop_names_config=shop_names_cfg,
                clean_name_func=clean_col_name,
                df_train_for_median=df_train_for_queue_median_ref 
            )
        queue_level_cols_new_names = [col for col in queue_level_cols_map_new.values() if col in df_fe_new.columns]
        queue_level_df_new_wide = df_fe_new[queue_level_cols_new_names].copy() if queue_level_cols_new_names else pd.DataFrame(index=df_fe_new.index)

        # 3. Кодирование Демографии (с использованием обновленной encode_demographics)
        # Извлекаем списки колонок для Ordinal и OHE из config_params (они должны были быть использованы при обучении)
        ordinal_demo_cols_cfg = config_params.get('DEMO_COLS_ORDINAL', global_config.DEMO_COLS_ORDINAL)
        ohe_demo_cols_cfg = config_params.get('DEMO_COLS_OHE', global_config.DEMO_COLS_OHE)
        ohe_min_freq_cfg = config_params.get('OHE_MIN_FREQUENCY_DEMO', global_config.OHE_MIN_FREQUENCY_DEMO)
        ohe_handle_unknown_cfg = config_params.get('OHE_HANDLE_UNKNOWN_DEMO', global_config.OHE_HANDLE_UNKNOWN_DEMO)

        actual_ordinal_cols_predict = [col for col in ordinal_demo_cols_cfg if col in demo_cols_new_raw_names]
        actual_ohe_cols_predict = [col for col in ohe_demo_cols_cfg if col in demo_cols_new_raw_names]
        
        # Если ни один из списков не определен, а демо-колонки есть - по умолчанию все в Ordinal
        if not actual_ordinal_cols_predict and not actual_ohe_cols_predict and demo_cols_new_raw_names:
            actual_ordinal_cols_predict = demo_cols_new_raw_names

        df_fe_new_with_encoded_demo, _, _ = encode_demographics(
            df_main=df_fe_new.copy(),
            ordinal_cols=actual_ordinal_cols_predict,
            ohe_cols=actual_ohe_cols_predict,
            clean_name_func=clean_col_name,
            missing_value_placeholder_param=global_config.DEFAULT_MISSING_ORDINAL_CATEGORY,
            encoders_ref=trained_demo_encoders,
            ohe_min_frequency=ohe_min_freq_cfg,
            ohe_handle_unknown=ohe_handle_unknown_cfg
        )
        encoded_demo_cols_new_names = [
            col for col in df_fe_new_with_encoded_demo.columns if col.startswith("enc_ord_") or col.startswith("enc_ohe_")
        ]
        encoded_demographics_new_df = df_fe_new_with_encoded_demo[encoded_demo_cols_new_names].copy() if encoded_demo_cols_new_names else pd.DataFrame(index=df_fe_new.index)

        # 4. Демографический PCA (если применялся при обучении)
        demo_features_for_model_new_df = pd.DataFrame(index=df_fe_new.index)
        apply_pca_to_demographics = config_params.get("PCA_FOR_DEMOGRAPHICS_MNL", True)

        if apply_pca_to_demographics and demo_pca_object and demo_pca_input_feature_names:
            demo_features_for_pca_input_new = encoded_demographics_new_df.reindex(
                columns=demo_pca_input_feature_names, fill_value=0.0
            )
            if not demo_features_for_pca_input_new.empty:
                demo_features_for_model_new_df, _, _, _ = run_general_pca(
                    df_all_features=demo_features_for_pca_input_new, fit_mode=False,
                    pca_obj_ref=demo_pca_object, scaler_ref=demo_pca_scaler,
                    imputer_ref=demo_pca_imputer, component_prefix="PC_demo"
                )
            if demo_features_for_model_new_df is None: demo_features_for_model_new_df = pd.DataFrame(index=df_fe_new.index)
        elif not apply_pca_to_demographics: # Если PCA к демографии не применялся, используем закодированные напрямую
            demo_features_for_model_new_df = encoded_demographics_new_df
        
        # 5. Общий PCA (для атрибутов магазинов и, возможно, PopAgg/QueueLevel)
        general_pca_components_new_df = pd.DataFrame(index=df_fe_new.index)
        if general_pca_object and general_pca_input_feature_names:
            temp_df_for_general_pca_source = df_fe_new.copy()
            
            cols_available_for_general_pca = [col for col in general_pca_input_feature_names if col in temp_df_for_general_pca_source.columns]
            df_for_general_pca_input_new_aligned = temp_df_for_general_pca_source[cols_available_for_general_pca]
            df_for_general_pca_input_new_aligned = df_for_general_pca_input_new_aligned.reindex(columns=general_pca_input_feature_names, fill_value=np.nan)

            if not df_for_general_pca_input_new_aligned.empty:
                general_pca_components_new_df, _, _, _ = run_general_pca(
                    df_all_features=df_for_general_pca_input_new_aligned, fit_mode=False,
                    pca_obj_ref=general_pca_object, scaler_ref=general_pca_scaler,
                    imputer_ref=general_pca_imputer, component_prefix="PC_gen"
                )
            if general_pca_components_new_df is None: general_pca_components_new_df = pd.DataFrame(index=df_fe_new.index)

        # 6. Сборка X_to_scale_for_model_new_df (фичи, которые будут масштабироваться перед подачей в модель)
        X_to_scale_list_new = []
        if not general_pca_components_new_df.empty:
            X_to_scale_list_new.append(general_pca_components_new_df)
        if not demo_features_for_model_new_df.empty:
            X_to_scale_list_new.append(demo_features_for_model_new_df)
        
        if not config_params.get("INCLUDE_POPBAGG_IN_GENERAL_PCA_MNL", False) and not popagg_df_new_wide.empty:
            X_to_scale_list_new.append(popagg_df_new_wide)
        if not config_params.get("INCLUDE_QUEUELEVEL_IN_GENERAL_PCA_MNL", False) and \
           config_params.get('INCLUDE_QUEUES_SEPARATELY', True) and not queue_level_df_new_wide.empty:
            X_to_scale_list_new.append(queue_level_df_new_wide)
            
        X_to_scale_for_model_new_df = pd.concat(X_to_scale_list_new, axis=1) if X_to_scale_list_new else pd.DataFrame(index=df_fe_new.index)
        X_to_scale_for_model_new_df = X_to_scale_for_model_new_df.loc[:,~X_to_scale_for_model_new_df.columns.duplicated()].fillna(0.0)


        # 7. Масштабирование X_to_scale_for_model_new_df
        scaled_X_part_for_model_new_df = pd.DataFrame(index=X_to_scale_for_model_new_df.index)
        if feature_names_X_to_scale_scaler_was_fit_on and not X_to_scale_for_model_new_df.empty:
            X_to_transform_reindexed = X_to_scale_for_model_new_df.reindex(
                columns=feature_names_X_to_scale_scaler_was_fit_on, fill_value=0.0
            ).fillna(0.0)

            if X_to_transform_reindexed.shape[1] == final_model_X_to_scale_scaler.n_features_in_:
                X_clipped_for_scaling_pred = np.clip(X_to_transform_reindexed.values, -10, 10) # TODO: config clip
                scaled_X_values_new = final_model_X_to_scale_scaler.transform(X_clipped_for_scaling_pred)
                scaled_X_part_for_model_new_df = pd.DataFrame(
                    scaled_X_values_new, columns=feature_names_X_to_scale_scaler_was_fit_on, index=X_to_scale_for_model_new_df.index
                )
            else:
                print(f"Предупреждение predict_mnlogit: Несоответствие числа колонок для масштабирования X_to_scale. Ожидалось {final_model_X_to_scale_scaler.n_features_in_}, получено {X_to_transform_reindexed.shape[1]}. Заполняется нулями.")
                scaled_X_part_for_model_new_df = pd.DataFrame(0.0, index=X_to_scale_for_model_new_df.index, columns=feature_names_X_to_scale_scaler_was_fit_on)
        elif feature_names_X_to_scale_scaler_was_fit_on:
             scaled_X_part_for_model_new_df = pd.DataFrame(0.0, index=df_fe_new.index, columns=feature_names_X_to_scale_scaler_was_fit_on)


        # 8. PK признаки
        pk_df_new_wide = pd.DataFrame(index=df_fe_new.index)
        if include_pk_predict and pk_vars_dict_wide:
            for pk_col_name, pk_val in pk_vars_dict_wide.items():
                if pk_col_name.startswith("pk_"): 
                     pk_df_new_wide[pk_col_name] = pk_val
        pk_df_new_wide = pk_df_new_wide.reindex(df_fe_new.index).fillna(0.0).clip(-10,10)

        # 9. Сборка всех неконстантных признаков и выравнивание
        all_features_for_model_no_const_parts = []
        if not scaled_X_part_for_model_new_df.empty:
            cols_to_add = [col for col in scaled_X_part_for_model_new_df.columns if col in expected_model_predictors_no_const]
            if cols_to_add: all_features_for_model_no_const_parts.append(scaled_X_part_for_model_new_df[cols_to_add])

        if include_pk_predict and not pk_df_new_wide.empty:
            cols_to_add_pk = [col for col in pk_df_new_wide.columns if col in expected_model_predictors_no_const]
            if cols_to_add_pk: all_features_for_model_no_const_parts.append(pk_df_new_wide[cols_to_add_pk])
            
        if not all_features_for_model_no_const_parts:
            X_features_no_const_aligned = pd.DataFrame(0.0, index=df_new_data_wide.index, columns=expected_model_predictors_no_const)
        else:
            X_features_no_const_combined = pd.concat(all_features_for_model_no_const_parts, axis=1)
            X_features_no_const_aligned = X_features_no_const_combined.reindex(columns=expected_model_predictors_no_const, fill_value=0.0)

        X_features_no_const_aligned = X_features_no_const_aligned.fillna(0.0).clip(-25, 25)

        num_expected_params_from_model = mnlogit_model_results.params.shape[0]
        if X_features_no_const_aligned.shape[1] != num_expected_params_from_model - 1:
            print(f"ОШИБКА predict_mnlogit: Несоответствие количества неконстантных признаков. "
                  f"Получено: {X_features_no_const_aligned.shape[1]} ({X_features_no_const_aligned.columns.tolist()}), "
                  f"Ожидалось (из модели): {num_expected_params_from_model - 1} ({expected_model_predictors_no_const})")
            return None


        # 10. Добавление константы и предсказание
        if 'const' in X_features_no_const_aligned.columns:
            X_final_predict = X_features_no_const_aligned.copy()
            if 'const' not in X_final_predict.columns and 'const' in final_model_input_feature_names_from_artifact:
                 return None
            X_final_predict = X_final_predict.reindex(columns=final_model_input_feature_names_from_artifact, fill_value=0.0)
        else:
            X_final_predict = sm.add_constant(X_features_no_const_aligned, prepend=True, has_constant='raise')
            if 'const' in X_final_predict.columns:
                X_final_predict['const'] = 1.0
                X_final_predict = X_final_predict.reindex(columns=final_model_input_feature_names_from_artifact, fill_value=0.0)
            else:
                print("КРИТИЧЕСКАЯ ОШИБКА (predict_mnlogit): 'const' не добавилась!")
                return None
        
        X_final_predict = X_final_predict.fillna(0.0)

        if X_final_predict.shape[1] != num_expected_params_from_model:
            print(f"ОШИБКА predict_mnlogit: Финальное несоответствие количества столбцов. "
                  f"Получено: {X_final_predict.shape[1]} ({X_final_predict.columns.tolist()}), "
                  f"Ожидалось: {num_expected_params_from_model} ({final_model_input_feature_names_from_artifact})")
            return None

        predicted_probs_raw = mnlogit_model_results.predict(X_final_predict)
        actual_model_categories = artifact_model_categories_ordered 
        num_actual_categories = len(actual_model_categories)
        predicted_probs_df: Optional[pd.DataFrame] = None
        
        if isinstance(predicted_probs_raw, np.ndarray):
            if predicted_probs_raw.ndim == 1 and num_actual_categories == 2:
                prob_cat1 = predicted_probs_raw
                predicted_probs_df = pd.DataFrame({
                    actual_model_categories[0]: 1 - prob_cat1,
                    actual_model_categories[1]: prob_cat1
                }, index=X_final_predict.index)
            elif predicted_probs_raw.ndim == 2 and predicted_probs_raw.shape[1] == num_actual_categories:
                predicted_probs_df = pd.DataFrame(
                    predicted_probs_raw, index=X_final_predict.index, columns=actual_model_categories
                )
            elif predicted_probs_raw.ndim == 2 and predicted_probs_raw.shape[1] == num_actual_categories - 1:
                base_category_name = actual_model_categories[0]
                other_category_names = actual_model_categories[1:]
                if len(other_category_names) == predicted_probs_raw.shape[1]:
                    temp_df = pd.DataFrame(predicted_probs_raw, index=X_final_predict.index, columns=other_category_names)
                    temp_df[base_category_name] = 1 - temp_df.sum(axis=1)
                    predicted_probs_df = temp_df.reindex(columns=actual_model_categories)
        elif isinstance(predicted_probs_raw, pd.DataFrame):
            if predicted_probs_raw.shape[1] == num_actual_categories:
                predicted_probs_df = predicted_probs_raw.copy()
                predicted_probs_df.columns = actual_model_categories 
            elif predicted_probs_raw.shape[1] == num_actual_categories - 1:
                base_category_name = actual_model_categories[0]
                other_category_names = actual_model_categories[1:]
                if len(other_category_names) == predicted_probs_raw.shape[1]:
                    temp_df = predicted_probs_raw.copy()
                    temp_df.columns = other_category_names
                    temp_df[base_category_name] = 1 - temp_df.sum(axis=1)
                    predicted_probs_df = temp_df.reindex(columns=actual_model_categories)
        
        if predicted_probs_df is None:
            print(f"Критическая ошибка predict_mnlogit: Не удалось успешно обработать вывод model.predict().")
            return None
        
        predicted_probs_df = predicted_probs_df.reindex(columns=actual_model_categories, fill_value=0.0)
        predicted_choices_new = predicted_probs_df.idxmax(axis=1).astype(str)
        result_df = predicted_probs_df.copy()
        result_df['predicted_choice_mnlogit'] = predicted_choices_new.reindex(result_df.index)
        
        return result_df

    except Exception as e:
        print(f"Ошибка в predict_mnlogit: {type(e).__name__} - {e}")
        import traceback
        traceback.print_exc()
        return None