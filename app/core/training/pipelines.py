import os
import joblib
import hashlib
import json
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union, cast
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from collections import Counter
from tqdm import tqdm
from datetime import datetime # Для completed_at

from sqlalchemy.orm import Session

from .. import config as global_config
from ..processing import data_loader, column_helper, feature_engineering, pca_processor
from ..models import conditional_logit, multinomial_logit
from ..utils import evaluation
from ..utils.serialization import NpEncoder
from ..db import crud, schemas
from ..db.database import SessionLocal # Для создания сессии, если main.py будет сам обновлять БД


from statsmodels.discrete.discrete_model import MultinomialResults, L1MultinomialResultsWrapper, MultinomialResultsWrapper
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError


# --- Вспомогательные классы (ModelArtifactManager, ExperimentResult, NpEncoder) ---
@dataclass
class ExperimentResult:
    """
    Структура данных для хранения всех результатов одного эксперимента.
    
    Использование dataclass обеспечивает строгую типизацию и удобный доступ
    к полям результатов.
    """
    experiment_name: str
    best_hyperparameters: Dict[str, Any]
    best_metric_value: float
    metric_optimized: str
    metrics_train: Optional[Dict[str, Any]] = None
    metrics_validation: Optional[Dict[str, Any]] = None
    model_artifacts_path: Optional[str] = None
    grid_search_history: Optional[List[Dict[str, Any]]] = None
    bootstrap_results: Optional[Dict[str, Any]] = None
    final_model_predictors: Optional[List[str]] = None
    final_model_summary: Optional[str] = None
    final_model_object: Optional[Any] = None


class ModelArtifactManager:
    """
    Класс для управления сохранением и загрузкой артефактов эксперимента.
    
    Абстрагирует логику работы с файловой системой, позволяя сохранять
    различные типы объектов (модели, DataFrame, JSON) в структурированную
    иерархию папок.
    """
    def __init__(self, base_path: str = global_config.MODEL_ARTIFACTS_DIR):
        self.base_path = base_path
        os.makedirs(self.base_path, exist_ok=True)

    def _get_experiment_path(self, experiment_name: str, config_hash: Optional[str] = None) -> str:
        name = f"{experiment_name}_{config_hash}" if config_hash and config_hash != "no_hash" else experiment_name
        exp_path = os.path.join(self.base_path, name)
        os.makedirs(exp_path, exist_ok=True)
        return exp_path

    @staticmethod
    def get_config_hash(config_dict: Dict[str, Any]) -> str:
        """
        Создает MD5-хеш на основе словаря с конфигурацией.
        
        Это позволяет создавать уникальные папки для разных наборов гиперпараметров
        в рамках одного эксперимента, избегая перезаписи артефактов.
        Из хеширования исключаются нестабильные или несериализуемые ключи.

        Args:
            config_dict (Dict[str, Any]): Словарь с конфигурацией эксперимента.

        Returns:
            str: Короткий MD5-хеш.
        """
        relevant_config_for_hash = {}
        excluded_keys = [
            'experiment_name', 'train_file', 'val_file', 'model_artifact_manager',
            'data_files_dir', 'notebooks_dir', 'project_root', 'model_artifacts_dir',
            'SHOP_NAMES_CONFIG', 'MENU_DATA', 'SYRUP_PRICES_CONFIG', 'artifacts_for_prediction', # Often contains fitted objects
            'df_train_raw_sample_for_queue_median_clogit', 'df_train_raw_sample_for_queue_median_mnlogit' # if these are DataFrames
        ]

        # В хеш включаются только простые, сериализуемые типы данных
        for k, v in config_dict.items():
            if k in excluded_keys:
                continue
            if isinstance(v, (int, float, str, bool)):
                relevant_config_for_hash[k] = v
            elif isinstance(v, list) and all(isinstance(i, (int, float, str, bool)) for i in v):
                 relevant_config_for_hash[k] = tuple(sorted(v))
            elif isinstance(v, tuple) and all(isinstance(i, (int, float, str, bool)) for i in v):
                 relevant_config_for_hash[k] = tuple(sorted(list(v)))
        
        if not relevant_config_for_hash:
            return "no_hash"

        config_string = json.dumps(relevant_config_for_hash, sort_keys=True)
        return hashlib.md5(config_string.encode('utf-8')).hexdigest()[:10]

    def save_artifact(self, artifact: Any, experiment_name: str, artifact_name: str, config_hash: Optional[str] = None) -> str:
        """
        Сохраняет артефакт, автоматически выбирая метод сериализации по типу.

        - pd.DataFrame -> .csv
        - dict, list -> .json (с кастомным энкодером)
        - Другие объекты (модели, скейлеры) -> .joblib

        Args:
            artifact (Any): Объект для сохранения.
            experiment_name (str): Имя эксперимента.
            artifact_name (str): Имя файла для артефакта (без расширения).
            config_hash (Optional[str]): Хеш конфигурации для создания пути.

        Returns:
            str: Полный путь к сохраненному файлу.
        """
        exp_path = self._get_experiment_path(experiment_name, config_hash)
        file_path_base = os.path.join(exp_path, artifact_name)
        
        if isinstance(artifact, pd.DataFrame):
            file_path = f"{file_path_base}.csv"
            artifact.to_csv(file_path, index=False)
        # Пробуем сохранить как JSON, если не получается - как joblib    
        elif isinstance(artifact, (dict, list)) and all(isinstance(k, str) for k in artifact.keys()) if isinstance(artifact, dict) else True: # Check if keys are strings for JSON
            try:
                file_path = f"{file_path_base}.json"
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(artifact, f, ensure_ascii=False, indent=4, cls=NpEncoder)
            except (TypeError, OverflowError) as e:
                file_path = f"{file_path_base}.joblib"
                joblib.dump(artifact, file_path)
        else:
            file_path = f"{file_path_base}.joblib"
            joblib.dump(artifact, file_path)
        return file_path

    def load_artifact(self, experiment_name: str, artifact_name: str, config_hash: Optional[str] = None) -> Any:
        """
        Загружает артефакт, автоматически пробуя разные расширения.

        Args:
            experiment_name (str): Имя эксперимента.
            artifact_name (str): Имя файла (без расширения).
            config_hash (Optional[str]): Хеш конфигурации для поиска пути.

        Returns:
            Any: Загруженный объект или None, если файл не найден.
        """
        exp_path = self._get_experiment_path(experiment_name, config_hash)
        
        # Пробуем загрузить, перебирая популярные расширения
        for ext, loader in [('.joblib', joblib.load), ('.json', json.load), ('.csv', pd.read_csv)]:
            file_path_with_ext = os.path.join(exp_path, f"{artifact_name}{ext}")
            if os.path.exists(file_path_with_ext):
                if ext == '.json':
                    with open(file_path_with_ext, 'r', encoding='utf-8') as f: return loader(f)
                elif ext == '.csv':
                    return loader(file_path_with_ext) # pd.read_csv
                return loader(file_path_with_ext) # joblib.load
        
        return None

    def get_experiment_artifacts_path(self, experiment_name: str, config_hash: Optional[str] = None) -> str:
        return self._get_experiment_path(experiment_name, config_hash)

# --- CLogit Grid Search Iteration ---

def _run_clogit_iteration_for_grid_search(
    df_train_processed_iter: pd.DataFrame,
    y_train_iter: pd.Series,
    shop_specific_attrs_train_iter: Dict[str, List[str]],
    aggregated_popularity_cols_train_names_iter: List[str],
    queue_level_cols_train_names_iter: List[str],
    pk_vars_dict_iter: Dict[str, float],
    all_shop_names_ordered_train_iter: List[str],
    base_shop_for_clogit_iter: str,
    df_val_processed_iter: pd.DataFrame,
    y_val_iter: pd.Series,
    aggregated_popularity_cols_val_names_iter: List[str],
    queue_level_cols_val_names_iter: List[str],
    all_shop_names_ordered_val_iter: List[str],
    current_pca_variance_shop: float, 
    current_target_variance_demo_pca_clogit: Optional[float], 
    current_alpha_l1: float,
    experiment_config: Dict[str, Any],
    metric_to_optimize: str
) -> Tuple[float, Optional[Dict[str, Any]]]:
    current_metric_value = -1.0
    iteration_artifacts: Optional[Dict[str, Any]] = None
    clean_name_func = column_helper.clean_col_name
    shop_names_map_cfg = experiment_config.get('SHOP_NAMES_CONFIG', global_config.SHOP_NAMES_CONFIG)
    random_state_cfg = experiment_config.get('RANDOM_STATE', global_config.RANDOM_STATE)
    apply_pca_to_demographics_clogit = experiment_config.get("PCA_FOR_DEMOGRAPHICS_CLOGIT", False)
    """
    Выполняет одну итерацию Grid Search для Conditional Logit.
    
    Это внутренняя функция, которая принимает один набор
    гиперпараметров, выполняет полный цикл обучения и оценки, и возвращает
    результат.

    Args:
        df_train_processed_iter (pd.DataFrame): DataFrame с обработанными признаками для обучения.
        y_train_iter (pd.Series): Целевая переменная для обучения.
        shop_specific_attrs_train_iter (List[str]): Список специфичных атрибутов магазинов.
        aggregated_popularity_cols_train_names_iter (List[str]): Список имен колонок PopAgg.
        queue_level_cols_train_names_iter (List[str]): Список колонок QueueLevel.
        pk_vars_dict_iter (Dict[str, float]): Словарь с ценовыми индексами.
        all_shop_names_ordered_train_iter (List[str]): Все возможные категории на обучении.
        base_shop_for_clogit_iter (Optional[str]): Базовая категория для модели.
        df_val_processed_iter (pd.DataFrame): DataFrame с обработанными признаками для валидации.
        y_val_iter (pd.Series): Целевая переменная для валидации.
        aggregated_popularity_cols_val_names_iter (List[str]): Имена колонок PopAgg для валидации.
        queue_level_cols_val_names_iter (List[str]): Имена колонок QueueLevel для валидации.
        all_shop_names_ordered_val_iter (List[str]): Все возможные категории на валидации.
        current_pca_variance (float): Текущая целевая дисперсия для общего PCA.
        current_target_variance_demo_pca_mnl (Optional[float]): Текущая целевая дисперсия для демо-PCA.
        current_pca_variance_shop (float): Текущее значение дисперсии для PCA по магазинам.
        current_alpha_l1 (float): Текущее значение L1-регуляризации.
        metric_to_optimize (str): Название метрики для оптимизации (например, 'f1_macro').

    Returns:
        Tuple[float, Optional[Dict[str, Any]]]:
            - float: Значение `metric_to_optimize` на валидационном наборе.
            - Optional[Dict[str, Any]]: Словарь с артефактами этой итерации
                                        (модель, скейлеры, PCA-объекты и т.д.),
                                        если она была успешной. Иначе None.
    """
    try:
        # 1. Per-Shop PCA на обучающих данных (fit_transform)
        pca_components_train_df, pca_objs_train, scalers_pca_train, imputers_pca_train, pca_attr_names_map_train = \
            pca_processor.run_per_shop_pca(
                df_full=df_train_processed_iter,
                shop_specific_attributes_map=shop_specific_attrs_train_iter,
                shop_names_config=shop_names_map_cfg,
                clean_name_func=clean_name_func,
                target_variance_pca_per_shop=current_pca_variance_shop,
                random_state=random_state_cfg,
                fit_mode=True
            )
        if pca_components_train_df is None: pca_components_train_df = pd.DataFrame(index=df_train_processed_iter.index)

        # 2. Обработка демографии (опционально с PCA)
        encoded_demo_cols_train_iter_names = [
            c for c in df_train_processed_iter.columns if c.startswith("enc_ord_") or c.startswith("enc_ohe_")
        ]
        raw_encoded_demographics_train_df = df_train_processed_iter[encoded_demo_cols_train_iter_names].copy() if encoded_demo_cols_train_iter_names else pd.DataFrame(index=df_train_processed_iter.index)
        
        demographics_for_long_train_df = pd.DataFrame(index=df_train_processed_iter.index)
        pca_demo_obj_clogit_tr, scaler_demo_pca_clogit_tr, imputer_demo_pca_clogit_tr = None, None, None
        demo_pca_input_names_clogit_tr = []

        if apply_pca_to_demographics_clogit and not raw_encoded_demographics_train_df.empty and current_target_variance_demo_pca_clogit is not None:
            demo_pca_input_names_clogit_tr = list(raw_encoded_demographics_train_df.columns)
            pca_demo_comps_train_clogit_df, pca_demo_obj_clogit_tr, scaler_demo_pca_clogit_tr, imputer_demo_pca_clogit_tr = \
                pca_processor.run_general_pca(
                    df_all_features=raw_encoded_demographics_train_df,
                    target_variance_auto=current_target_variance_demo_pca_clogit,
                    random_state=random_state_cfg, fit_mode=True, component_prefix="PC_demo_clogit"
                )
            if pca_demo_comps_train_clogit_df is not None:
                demographics_for_long_train_df = pca_demo_comps_train_clogit_df
        else:
            demographics_for_long_train_df = raw_encoded_demographics_train_df
            demo_pca_input_names_clogit_tr = list(raw_encoded_demographics_train_df.columns)

        popagg_df_train_wide = df_train_processed_iter[aggregated_popularity_cols_train_names_iter].copy() \
            if aggregated_popularity_cols_train_names_iter and all(c in df_train_processed_iter for c in aggregated_popularity_cols_train_names_iter) else pd.DataFrame(index=df_train_processed_iter.index)
        queue_level_df_train_wide = df_train_processed_iter[queue_level_cols_train_names_iter].copy() \
            if queue_level_cols_train_names_iter and all(c in df_train_processed_iter for c in queue_level_cols_train_names_iter) else pd.DataFrame(index=df_train_processed_iter.index)

         # 3. Подготовка данных в "длинном" формате для CLogit
        _, y_long_train, X_long_train, scalers_long_tr, imputers_long_tr, final_clogit_preds_names_iter = \
            conditional_logit.prepare_long_format_for_clogit(
                df_wide_original_indexed=df_train_processed_iter,
                y_series_wide=y_train_iter,
                all_pca_components_wide_df=pca_components_train_df,
                all_popagg_wide_df=popagg_df_train_wide,
                all_queue_level_wide_df=queue_level_df_train_wide,
                pk_vars_dict_wide=pk_vars_dict_iter,
                demographics_df_wide=demographics_for_long_train_df,
                all_shop_names_in_y_order=all_shop_names_ordered_train_iter,
                base_shop_name_for_asc=base_shop_for_clogit_iter,
                config_params=experiment_config,
                fit_objects=True,
                clean_name_func=clean_name_func
            )

        if X_long_train.empty or y_long_train.empty:
            return -1.0, None

        # 4. Обучение модели CLogit
        clogit_model_train, fit_ok, final_model_selected_preds_iter, _ = conditional_logit.fit_conditional_logit_l1(
            y_long_train, X_long_train, current_alpha_l1, verbose=False
        )

        if fit_ok and clogit_model_train:
            # 5. Сборка словаря артефактов для предсказания
            temp_artifacts_for_predict = {
                'clogit_model': clogit_model_train,
                'pk_variables_for_model_dict_clogit': pk_vars_dict_iter,
                'ALL_SHOP_NAMES_ORDERED_TRAIN_clogit': all_shop_names_ordered_train_iter,
                'BASE_SHOP_FOR_clogit': base_shop_for_clogit_iter,
                'shop_pca_objects_clogit': pca_objs_train,
                'shop_scalers_clogit': scalers_pca_train,
                'shop_imputers_clogit': imputers_pca_train,
                'shop_pca_feature_names_clogit': pca_attr_names_map_train,
                'demo_encoders_clogit': experiment_config.get('artifacts_for_prediction', {}).get('demo_encoders_clogit'),
                'demo_pca_object_clogit': pca_demo_obj_clogit_tr,
                'demo_pca_scaler_clogit': scaler_demo_pca_clogit_tr,
                'demo_pca_imputer_clogit': imputer_demo_pca_clogit_tr,
                'demo_pca_input_feature_names_clogit': demo_pca_input_names_clogit_tr,
                'scalers_long_train_clogit': scalers_long_tr,
                'imputers_long_train_clogit': imputers_long_tr,
                'df_train_raw_sample_for_queue_median_clogit': df_train_processed_iter
            }
            
            # 6. Предсказание на валидационной выборке 
            pred_val_clogit_df = conditional_logit.predict_clogit(
                df_val_processed_iter, clogit_model_train, temp_artifacts_for_predict, experiment_config
            )
            
            # 7. Расчет метрики качества
            if pred_val_clogit_df is not None and 'predicted_choice_clogit' in pred_val_clogit_df:
                metrics = evaluation.get_classification_metrics(
                    y_val_iter, pred_val_clogit_df['predicted_choice_clogit'], labels=all_shop_names_ordered_val_iter
                )
                current_metric_value = metrics.get(metric_to_optimize, 0.0) if metrics else 0.0
            else:
                current_metric_value = -1.0

            if current_metric_value > -1.0:
                 # Сохраняем все артефакты, если итерация была успешной
                iteration_artifacts = temp_artifacts_for_predict.copy()
                iteration_artifacts['final_model_selected_preds'] = final_model_selected_preds_iter

        else:
            current_metric_value = -1.0
            iteration_artifacts = None

    except Exception as e:
        # Обработка ошибок, чтобы Grid Search не прерывался из-за одной неудачной итерации
        print(f"ERROR in CLogit GS Iter (ShopPCA Var: {current_pca_variance_shop}, DemoPCA Var: {current_target_variance_demo_pca_clogit}, Alpha L1: {current_alpha_l1}): {type(e).__name__} - {e}")
        current_metric_value = -1.0 
        iteration_artifacts = None
    
    return current_metric_value, iteration_artifacts


def grid_search_clogit_pca_adapted(
    df_train_processed_gs: pd.DataFrame,
    y_train_gs: pd.Series,
    shop_specific_attrs_train_gs: Dict[str, List[str]], 
    demo_train_cols_gs: List[str], 
    aggregated_popularity_cols_train_names_gs: List[str],
    queue_level_cols_train_names_gs: List[str],
    pk_variables_for_model_dict_gs: Dict[str, float],
    all_shop_names_ordered_train_clogit_gs: List[str],
    base_shop_for_clogit_gs: str,
    df_validation_processed_gs: pd.DataFrame,
    y_validation_gs: pd.Series, 
    shop_specific_attrs_val_gs: Dict[str, List[str]], 
    demo_val_cols_gs: List[str], 
    aggregated_popularity_cols_val_names_gs: List[str],
    queue_level_cols_val_names_gs: List[str],
    all_shop_names_ordered_val_clogit_gs: List[str],
    experiment_config: Dict[str, Any]
) -> Tuple[Dict[str, Any], float, List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Выполняет Grid Search для модели Conditional Logit.
    
    Итерирует по сетке гиперпараметров (дисперсия PCA, альфа L1-регуляризации),
    вызывает `_run_clogit_iteration_for_grid_search` для каждой комбинации,
    отслеживает лучшую метрику и возвращает лучшие параметры и артефакты.

    Args:
        ... (аргументы с данными и конфигурацией) ...

    Returns:
        Tuple:
            - Dict[str, Any]: Словарь с лучшими найденными гиперпараметрами.
            - float: Лучшее значение метрики, достигнутое на валидации.
            - List[Dict[str, Any]]: История всех итераций Grid Search.
            - Optional[Dict[str, Any]]: Словарь с артефактами лучшей итерации.
    """
    pca_variance_grid_shop = experiment_config.get('pca_variance_grid_clogit', global_config.PCA_VARIANCE_GRID_CLOGIT)
    alpha_l1_grid = experiment_config.get('alpha_l1_grid_clogit', global_config.ALPHA_L1_GRID_CLOGIT)
    metric_to_optimize = experiment_config.get('metric_to_optimize_clogit', global_config.METRIC_TO_OPTIMIZE_CLOGIT)
    
    apply_pca_to_demographics_clogit = experiment_config.get("PCA_FOR_DEMOGRAPHICS_CLOGIT", False)
    target_variance_demo_pca_clogit_grid = experiment_config.get('TARGET_VARIANCE_DEMO_PCA_CLOGIT_GRID', [None]) 
    if not apply_pca_to_demographics_clogit:
        target_variance_demo_pca_clogit_grid = [None] 

    results_history: List[Dict[str, Any]] = []
    best_metric_value = -float('inf')
    best_params: Dict[str, Any] = {}
    best_artifacts_from_gs: Optional[Dict[str, Any]] = None

    if y_validation_gs.empty:
        print("Warning (grid_search_clogit_pca_adapted): y_validation_gs is empty.")

    total_iterations = len(pca_variance_grid_shop) * len(alpha_l1_grid) * len(target_variance_demo_pca_clogit_grid)

    df_validation_processed_gs_reset = df_validation_processed_gs.reset_index(drop=True)
    y_validation_gs_reset = y_validation_gs.reset_index(drop=True)
    
    # Передаем демо-энкодеры в конфиг, чтобы _run_clogit_iteration_for_grid_search мог их найти
    # для передачи в predict_clogit
    exp_config_for_gs = experiment_config.copy()
    if 'artifacts_for_prediction' not in exp_config_for_gs:
         exp_config_for_gs['artifacts_for_prediction'] = {}
    exp_config_for_gs['artifacts_for_prediction']['demo_encoders_clogit'] = experiment_config.get('demo_encoders_clogit')

    # Основной цикл Grid Search с progress bar
    with tqdm(total=total_iterations, desc="CLogit Grid Search") as pbar:
        for pca_var_shop in pca_variance_grid_shop:
            for demo_pca_var in target_variance_demo_pca_clogit_grid:
                for alpha_l1 in alpha_l1_grid:
                    pbar.set_description(f"CLogit GS - ShopPCA: {pca_var_shop:.2f}, DemoPCA: {demo_pca_var if demo_pca_var is not None else 'N/A'}, AlphaL1: {alpha_l1:.3f}")

                    current_metric, current_iter_artifacts = _run_clogit_iteration_for_grid_search(
                        df_train_processed_iter=df_train_processed_gs.copy(),
                        y_train_iter=y_train_gs.copy(),
                        shop_specific_attrs_train_iter=shop_specific_attrs_train_gs,
                        aggregated_popularity_cols_train_names_iter=aggregated_popularity_cols_train_names_gs,
                        queue_level_cols_train_names_iter=queue_level_cols_train_names_gs,
                        pk_vars_dict_iter=pk_variables_for_model_dict_gs,
                        all_shop_names_ordered_train_iter=all_shop_names_ordered_train_clogit_gs,
                        base_shop_for_clogit_iter=base_shop_for_clogit_gs,
                        df_val_processed_iter=df_validation_processed_gs_reset.copy(),
                        y_val_iter=y_validation_gs_reset.copy(), 
                        aggregated_popularity_cols_val_names_iter=aggregated_popularity_cols_val_names_gs,
                        queue_level_cols_val_names_iter=queue_level_cols_val_names_gs,
                        all_shop_names_ordered_val_iter=all_shop_names_ordered_val_clogit_gs,
                        current_alpha_l1=alpha_l1,
                        experiment_config=exp_config_for_gs, # Используем обновленный конфиг
                        metric_to_optimize=metric_to_optimize,
                        current_pca_variance_shop=pca_var_shop,
                        current_target_variance_demo_pca_clogit=demo_pca_var,                    
                    )
                    
                    iter_result_entry = {
                        'target_explained_variance_pca_per_shop': pca_var_shop,
                        'alpha_l1': alpha_l1,
                        metric_to_optimize: current_metric
                    }
                    if apply_pca_to_demographics_clogit and demo_pca_var is not None:
                        iter_result_entry['target_explained_variance_demo_pca_clogit'] = demo_pca_var
                    
                    results_history.append(iter_result_entry)

                     # Если текущая метрика лучше, обновляем лучшие параметры и артефакты
                    if current_metric > best_metric_value and current_iter_artifacts is not None:
                        best_metric_value = current_metric
                        best_artifacts_from_gs = current_iter_artifacts
                        best_params = {
                            'target_explained_variance_pca_per_shop': pca_var_shop,
                            'alpha_l1': alpha_l1
                        }
                        if apply_pca_to_demographics_clogit and demo_pca_var is not None:
                            best_params['target_explained_variance_demo_pca_clogit'] = demo_pca_var
                    
                    pbar.set_postfix_str(f"Best {metric_to_optimize}: {best_metric_value:.4f}")
                    pbar.update(1)
                
    return best_params, best_metric_value, results_history, best_artifacts_from_gs

# --- CLogit Experiment Pipeline ---

def run_clogit_experiment(
    train_file_path: str,
    val_file_path: str,
    experiment_config: Dict[str, Any],
    artifact_manager: ModelArtifactManager,
    db: Optional[Session] = None, 
    experiment_db_id: Optional[int] = None 
) -> ExperimentResult:
    """
    Полный конвейер для запуска и оценки эксперимента с моделью CLogit.

    Это высокоуровневая функция, которая управляет всем процессом:
    1. Обновляет статус эксперимента в БД на "running".
    2. Загружает и выравнивает данные.
    3. Вызывает `prepare_data` для полного feature engineering.
    4. Запускает `grid_search_clogit_pca_adapted` для поиска гиперпараметров.
    5. Оценивает лучшую модель на train и validation наборах.
    6. Запускает Bootstrap для оценки стабильности (если включено).
    7. Сохраняет все артефакты и результаты с помощью `ModelArtifactManager`.
    8. Сохраняет итоговые результаты и обновляет статус в БД на "completed" или "failed".

    Args:
        train_file_path (str): Путь к тренировочному файлу.
        val_file_path (str): Путь к валидационному файлу.
        experiment_config (Dict[str, Any]): Полная конфигурация эксперимента.
        artifact_manager (ModelArtifactManager): Менеджер для сохранения артефактов.
        db (Optional[Session]): Сессия БД для логирования.
        experiment_db_id (Optional[int]): ID эксперимента в БД.

    Returns:
        ExperimentResult: Объект со всеми результатами эксперимента.
    """
    exp_name = str(experiment_config.get('experiment_name', 'Unnamed_CLogit_Experiment'))
    print(f"\n=== Запуск эксперимента CLogit: {exp_name} ===")
    
    if db and experiment_db_id:
        crud.update_experiment_status(db, experiment_db_id, status="running")

    exp_config_hash = artifact_manager.get_config_hash(experiment_config)
    exp_artifacts_path = artifact_manager.get_experiment_artifacts_path(exp_name, exp_config_hash)

    try:
        # Шаги 1-3: Загрузка, выравнивание и подготовка данных
        df_train_aligned, df_val_aligned, target_col = _load_and_align_data_for_experiment(
            train_file_path, val_file_path, experiment_config, exp_name
        )
        if df_train_aligned is None: 
            return ExperimentResult(exp_name, {}, -1.0, "error_loading_train_data", model_artifacts_path=exp_artifacts_path)

        shop_names_cfg = experiment_config.get('SHOP_NAMES_CONFIG', global_config.SHOP_NAMES_CONFIG)
        pop_pattern = experiment_config.get('POPULARITY_PATTERN_RE', global_config.POPULARITY_PATTERN_RE)
        trend_pattern = experiment_config.get('TRENDINESS_PATTERN_RE', global_config.TRENDINESS_PATTERN_RE)
        queue_pattern = experiment_config.get('QUEUE_PATTERN_RE', global_config.QUEUE_PATTERN_RE)

        _, _, _, shop_attrs_train, demo_cols_train_raw = column_helper.identify_column_roles(
            df_train_aligned, target_col, shop_names_cfg, pop_pattern, trend_pattern, queue_pattern
        )
        shop_attrs_val, demo_cols_val_raw = {}, []
        if df_val_aligned is not None:
            _, _, _, shop_attrs_val, demo_cols_val_raw = column_helper.identify_column_roles(
                df_val_aligned, target_col, shop_names_cfg, pop_pattern, trend_pattern, queue_pattern
            )

        print("  Шаг 3: Полная подготовка данных (Feature Engineering, Target Processing)...")
        df_train_processed, y_train, df_val_processed, y_val, artifacts_fe = data_loader.prepare_data(
            df_train_aligned, 
            df_val_aligned if df_val_aligned is not None else pd.DataFrame(columns=df_train_aligned.columns), 
            target_col, experiment_config, exp_type='clogit'
        )
        experiment_config['demo_encoders_clogit'] = artifacts_fe.get('demo_encoders_clogit')
        artifacts_fe['df_train_raw_sample_for_queue_median_clogit'] = df_train_processed.copy()


        if y_train.empty:
            print(f"  Ошибка CLogit Exp '{exp_name}': y_train пуст после обработки.")
            return ExperimentResult(exp_name, {}, -1.0, "error_y_train_empty", model_artifacts_path=exp_artifacts_path)
        if df_val_aligned is not None and y_val.empty:
            print(f"  Предупреждение CLogit Exp '{exp_name}': y_val пуст после обработки.")
        
        agg_cols_train_names = list(artifacts_fe.get(f'agg_cols_map_train_clogit', {}).values())
        queue_level_cols_train_names = list(artifacts_fe.get(f'queue_level_cols_map_train_clogit', {}).values())
        agg_cols_val_names = list(artifacts_fe.get(f'agg_cols_map_val_clogit', {}).values()) if df_val_aligned is not None else []
        queue_level_cols_val_names = list(artifacts_fe.get(f'queue_level_cols_map_val_clogit', {}).values()) if df_val_aligned is not None else []
        
        pk_vars_clogit = artifacts_fe.get(f'pk_variables_for_model_dict_clogit')
        all_shops_train_clogit = artifacts_fe.get('ALL_SHOP_NAMES_ORDERED_TRAIN_clogit', [])
        all_shops_val_clogit = artifacts_fe.get('ALL_SHOP_NAMES_ORDERED_VAL_clogit', []) if df_val_aligned is not None else []
        base_shop_clogit = artifacts_fe.get('BASE_SHOP_FOR_clogit')

        if not base_shop_clogit or not all_shops_train_clogit :
            print(f"  Ошибка CLogit Exp '{exp_name}': Базовая кофейня или список альтернатив не определены.")
            return ExperimentResult(exp_name, {}, -1.0, "error_base_shop_undefined", model_artifacts_path=exp_artifacts_path)
        
        # Шаг 4: Grid Search
        print("  Шаг 4: Grid Search для CLogit...")
        y_val_reset_for_gs = y_val.reset_index(drop=True) if df_val_aligned is not None and not y_val.empty else pd.Series(dtype='object')
        
        best_hyperparams, best_metric, gs_history, best_gs_artifacts = grid_search_clogit_pca_adapted(
            df_train_processed_gs=df_train_processed, 
            y_train_gs=y_train,
            shop_specific_attrs_train_gs=shop_attrs_train,
            demo_train_cols_gs=demo_cols_train_raw,
            aggregated_popularity_cols_train_names_gs=agg_cols_train_names,
            queue_level_cols_train_names_gs=queue_level_cols_train_names,
            pk_variables_for_model_dict_gs=pk_vars_clogit,
            all_shop_names_ordered_train_clogit_gs=all_shops_train_clogit,
            base_shop_for_clogit_gs=base_shop_clogit,
            df_validation_processed_gs=df_val_processed if df_val_aligned is not None else pd.DataFrame(index=df_train_processed.index),
            y_validation_gs=y_val_reset_for_gs,
            shop_specific_attrs_val_gs=shop_attrs_val,
            demo_val_cols_gs=demo_cols_val_raw,
            aggregated_popularity_cols_val_names_gs=agg_cols_val_names,
            queue_level_cols_val_names_gs=queue_level_cols_val_names,
            all_shop_names_ordered_val_clogit_gs=all_shops_val_clogit,
            experiment_config=experiment_config
        )
        
        if not best_hyperparams or best_gs_artifacts is None:
            print(f"  CLogit Exp '{exp_name}': Grid Search не нашел оптимальных параметров.")
            return ExperimentResult(exp_name, {}, -1.0, 
                                    experiment_config.get('metric_to_optimize_clogit', "metric_error_gs"), 
                                    grid_search_history=gs_history, model_artifacts_path=exp_artifacts_path)

        # Шаг 5-6: Использование артефактов лучшей модели и финальная оценка
        print("  Шаг 5: Использование артефактов лучшей модели из Grid Search...")
        final_model_clogit = best_gs_artifacts['clogit_model']
        final_model_selected_preds = best_gs_artifacts['final_model_selected_preds']
        
        artifacts_fe.update(best_gs_artifacts)
        
        print("  Шаг 6: Оценка финальной модели CLogit...")
        metrics_train_clogit: Optional[Dict[str, Any]] = None
        if final_model_clogit and not y_train.empty :
            pred_train_clogit_df = conditional_logit.predict_clogit(
                df_train_processed, final_model_clogit, artifacts_fe, experiment_config
            )
            if pred_train_clogit_df is not None and 'predicted_choice_clogit' in pred_train_clogit_df:
                metrics_train_clogit = evaluation.get_classification_metrics(
                    y_train, pred_train_clogit_df['predicted_choice_clogit'], labels=all_shops_train_clogit
                )
                evaluation.print_classification_metrics(metrics_train_clogit, f"{exp_name} - Final Train")

        metrics_val_clogit: Optional[Dict[str, Any]] = None
        if final_model_clogit and df_val_aligned is not None and not y_val.empty:
            pred_val_clogit_df = conditional_logit.predict_clogit(
                df_val_processed, final_model_clogit, artifacts_fe, experiment_config
            )
            if pred_val_clogit_df is not None and 'predicted_choice_clogit' in pred_val_clogit_df:
                metrics_val_clogit = evaluation.get_classification_metrics(
                    y_val, pred_val_clogit_df['predicted_choice_clogit'], labels=all_shops_val_clogit
                )
                evaluation.print_classification_metrics(metrics_val_clogit, f"{exp_name} - Final Validation")

        # Шаг 7: Bootstrap (если включено в конфиге)
        bootstrap_res_clogit: Optional[Dict[str, Any]] = None
        if experiment_config.get('run_bootstrap_clogit', False) and final_model_clogit:
            print("  Шаг 7: Bootstrap для CLogit...")
            current_exp_config_for_bootstrap = experiment_config.copy()
            current_exp_config_for_bootstrap['best_alpha_l1_clogit'] = best_hyperparams['alpha_l1']
            if experiment_config.get("PCA_FOR_DEMOGRAPHICS_CLOGIT", False) and \
               'target_explained_variance_demo_pca_clogit' in best_hyperparams:
                current_exp_config_for_bootstrap['target_explained_variance_demo_pca_clogit'] = best_hyperparams['target_explained_variance_demo_pca_clogit']


            bootstrap_res_clogit = run_clogit_bootstrap(
                df_train_processed_boot=df_train_processed,
                y_train_boot=y_train,
                shop_specific_attrs_train_boot=shop_attrs_train,
                pk_vars_dict_boot=pk_vars_clogit,
                all_shop_names_ordered_train_boot=all_shops_train_clogit,
                base_shop_for_clogit_boot=base_shop_clogit,
                artifacts_for_fe_cols=artifacts_fe, 
                main_clogit_model=final_model_clogit,
                main_shop_pca_objects=cast(Dict[str, Optional[PCA]], artifacts_fe.get('shop_pca_objects_clogit')),
                main_shop_scalers_pca=cast(Dict[str, Optional[StandardScaler]], artifacts_fe.get('shop_scalers_clogit')),
                main_shop_imputers_pca=cast(Dict[str, Optional[SimpleImputer]], artifacts_fe.get('shop_imputers_clogit')),
                main_shop_pca_attr_names=cast(Dict[str, List[str]], artifacts_fe.get('shop_pca_feature_names_clogit')),
                main_scalers_long_format=cast(Dict[str, StandardScaler], artifacts_fe.get('scalers_long_train_clogit')),
                main_imputers_long_format=cast(Dict[str, SimpleImputer], artifacts_fe.get('imputers_long_train_clogit')),
                main_demo_pca_object_clogit=artifacts_fe.get('demo_pca_object_clogit'),
                main_demo_pca_scaler_clogit=artifacts_fe.get('demo_pca_scaler_clogit'),
                main_demo_pca_imputer_clogit=artifacts_fe.get('demo_pca_imputer_clogit'),
                main_demo_pca_input_names_clogit=artifacts_fe.get('demo_pca_input_feature_names_clogit'),
                experiment_config=current_exp_config_for_bootstrap
            )
        
        # Шаг 8: Сохранение всех артефактов
        print(f"  Шаг 8: Сохранение артефактов для CLogit Exp '{exp_name}'...")
        artifact_manager.save_artifact(artifacts_fe, exp_name, "clogit_prediction_artifacts_final", exp_config_hash)
        if metrics_train_clogit: artifact_manager.save_artifact(metrics_train_clogit, exp_name, "metrics_train_clogit_final", exp_config_hash)
        if metrics_val_clogit: artifact_manager.save_artifact(metrics_val_clogit, exp_name, "metrics_validation_clogit_final", exp_config_hash)
        if gs_history: artifact_manager.save_artifact(gs_history, exp_name, "grid_search_history_clogit", exp_config_hash)
        if bootstrap_res_clogit: artifact_manager.save_artifact(bootstrap_res_clogit, exp_name, "bootstrap_results_clogit", exp_config_hash)
        
        summary_str = None
        if final_model_clogit:
            summary_str = final_model_clogit.summary().as_html()
            artifact_manager.save_artifact(summary_str, exp_name, f"final_model_summary_clogit", exp_config_hash)

        current_status = "completed"

        result_obj = ExperimentResult(
            experiment_name=exp_name,
            best_hyperparameters=best_hyperparams,
            best_metric_value=best_metric,
            metric_optimized=experiment_config.get('metric_to_optimize_clogit', global_config.METRIC_TO_OPTIMIZE_CLOGIT),
            metrics_train=metrics_train_clogit,
            metrics_validation=metrics_val_clogit,
            model_artifacts_path=exp_artifacts_path,
            grid_search_history=gs_history,
            bootstrap_results=bootstrap_res_clogit,
            final_model_predictors=final_model_selected_preds,
            final_model_summary=summary_str,
            final_model_object=final_model_clogit
        )

    except Exception as e:
        # Обработка глобальных ошибок в пайплайне
        print(f"Ошибка во время выполнения эксперимента CLogit '{exp_name}': {e}")
        import traceback
        traceback.print_exc()
        current_status = "failed"
        result_obj = ExperimentResult(
            experiment_name=exp_name, best_hyperparameters={}, best_metric_value=-1.0,
            metric_optimized=experiment_config.get('metric_to_optimize_clogit', "error"),
            model_artifacts_path=exp_artifacts_path
        )

    # Шаг 9: Сохранение результатов в БД
    if db and experiment_db_id:
        try:
            run_data_to_save = schemas.ExperimentRunCreate(
                experiment_id=experiment_db_id,
                best_hyperparameters_json=json.dumps(result_obj.best_hyperparameters, cls=NpEncoder) if result_obj.best_hyperparameters else None,
                best_metric_value=result_obj.best_metric_value,
                metric_optimized=result_obj.metric_optimized,
                metrics_train_json=json.dumps(result_obj.metrics_train, cls=NpEncoder) if result_obj.metrics_train else None,
                metrics_validation_json=json.dumps(result_obj.metrics_validation, cls=NpEncoder) if result_obj.metrics_validation else None,
                bootstrap_results_json=json.dumps(result_obj.bootstrap_results, cls=NpEncoder) if result_obj.bootstrap_results else None,
                final_model_predictors_json=json.dumps(result_obj.final_model_predictors) if result_obj.final_model_predictors else None,
                final_model_summary_html=result_obj.final_model_summary, 
                completed_at=datetime.now()
            )
            crud.create_experiment_run(db=db, run_data=run_data_to_save, experiment_id=experiment_db_id)
            crud.update_experiment_status(db, experiment_db_id, status=current_status, artifacts_path=exp_artifacts_path)
            print(f"  Результаты для CLogit Exp '{exp_name}' (ID: {experiment_db_id}) сохранены в БД.")
        except Exception as e_db:
            print(f"  Ошибка сохранения результатов CLogit Exp '{exp_name}' в БД: {e_db}")
            import traceback
            traceback.print_exc()
            if experiment_db_id:
                 crud.update_experiment_status(db, experiment_db_id, status="failed_saving_results")

    print(f"Эксперимент CLogit '{exp_name}' завершен.")
    return result_obj

# --- MNLogit конвейер (аналогичная структура) ---

def _run_mnlogit_iteration_for_grid_search(
    df_train_processed_iter: pd.DataFrame, 
    y_train_iter: pd.Series,
    general_attribute_cols_train_iter: List[str], 
    aggregated_popularity_cols_train_iter: List[str], 
    queue_level_cols_train_iter: List[str],           
    pk_vars_dict_wide_iter: Dict[str, float],
    base_category_train_iter: Optional[str],
    df_val_processed_iter: pd.DataFrame, 
    y_val_iter: pd.Series,
    aggregated_popularity_cols_val_iter: List[str],
    queue_level_cols_val_iter: List[str],
    all_shop_names_ordered_val_iter: List[str],
    current_pca_variance: float, 
    current_target_variance_demo_pca_mnl: Optional[float],
    current_alpha_l1: float,
    experiment_config: Dict[str, Any],
    metric_to_optimize: str
) -> Tuple[float, Optional[Dict[str, Any]]]:
    """Выполняет одну итерацию Grid Search для Multinomial Logit.

    Это внутренняя функция, которая принимает один набор
    гиперпараметров, выполняет полный цикл обучения и оценки, и возвращает
    результат. Процесс включает в себя:
    1. Обучение PCA на демографических и/или общих признаках на тренировочных данных.
    2. Сборку итоговой матрицы признаков `X` для модели.
    3. Обучение MNLogit модели с помощью `_fit_mnlogit_model_iteration`.
    4. Применение обученных трансформаций (PCA, скейлеры) к валидационным данным.
    5. Предсказание на валидационных данных и расчет целевой метрики.
    6. Возврат метрики и словаря с артефактами (обученными объектами) этой итерации.

    Args:
        df_train_processed_iter (pd.DataFrame): DataFrame с обработанными признаками для обучения.
        y_train_iter (pd.Series): Целевая переменная для обучения.
        general_attribute_cols_train_iter (List[str]): Список общих атрибутов магазинов.
        aggregated_popularity_cols_train_iter (List[str]): Список колонок PopAgg.
        queue_level_cols_train_iter (List[str]): Список колонок QueueLevel.
        pk_vars_dict_wide_iter (Dict[str, float]): Словарь с ценовыми индексами.
        base_category_train_iter (Optional[str]): Базовая категория для модели.
        df_val_processed_iter (pd.DataFrame): DataFrame с обработанными признаками для валидации.
        y_val_iter (pd.Series): Целевая переменная для валидации.
        aggregated_popularity_cols_val_iter (List[str]): Колонки PopAgg для валидации.
        queue_level_cols_val_iter (List[str]): Колонки QueueLevel для валидации.
        all_shop_names_ordered_val_iter (List[str]): Все возможные категории на валидации.
        current_pca_variance (float): Текущая целевая дисперсия для общего PCA.
        current_target_variance_demo_pca_mnl (Optional[float]): Текущая целевая дисперсия для демо-PCA.
        current_alpha_l1 (float): Текущее значение L1-регуляризации.
        experiment_config (Dict[str, Any]): Словарь с конфигурацией эксперимента.
        metric_to_optimize (str): Название метрики для оптимизации (например, 'f1_macro').

    Returns:
        Tuple[float, Optional[Dict[str, Any]]]:
            - float: Значение `metric_to_optimize` на валидационном наборе (-1.0 в случае ошибки).
            - Optional[Dict[str, Any]]: Словарь с артефактами этой итерации
                                        (модель, скейлеры, PCA-объекты и т.д.),
                                        если она была успешной. Иначе None.
    """

    current_metric_value = -1.0
    iteration_artifacts: Optional[Dict[str, Any]] = None 

    random_state_cfg = experiment_config.get('RANDOM_STATE', global_config.RANDOM_STATE)
    
    # Извлечение флагов конфигурации для управления пайплайном
    apply_pca_to_demographics = experiment_config.get("PCA_FOR_DEMOGRAPHICS_MNL", True)
    include_popagg_in_general_pca = experiment_config.get("INCLUDE_POPBAGG_IN_GENERAL_PCA_MNL", False)
    include_queuelevel_in_general_pca = experiment_config.get("INCLUDE_QUEUELEVEL_IN_GENERAL_PCA_MNL", False) and \
                                     experiment_config.get('INCLUDE_QUEUES_SEPARATELY', True)
    include_pk_flag_iter = experiment_config.get("INCLUDE_PRICE_INDEX_MNL", True)

    current_iter_model_categories_ordered = sorted(list(y_train_iter.unique()))
    if not current_iter_model_categories_ordered:
        print("Ошибка в _run_mnlogit_iteration_for_grid_search: y_train_iter не содержит уникальных категорий.")
        return -1.0, None

    try:
        encoded_demo_cols_train_iter = [
            col for col in df_train_processed_iter.columns if col.startswith("enc_ord_") or col.startswith("enc_ohe_")
        ]
        demographics_features_train_df = df_train_processed_iter[encoded_demo_cols_train_iter].copy() if encoded_demo_cols_train_iter else pd.DataFrame(index=df_train_processed_iter.index)

        pca_demo_comps_train_df_iter = pd.DataFrame(index=df_train_processed_iter.index)
        pca_demo_obj_tr_iter, scaler_demo_pca_tr_iter, imputer_demo_pca_tr_iter = None, None, None
        demo_pca_input_names_iter: List[str] = []


        if apply_pca_to_demographics and not demographics_features_train_df.empty and current_target_variance_demo_pca_mnl is not None:
            demo_pca_input_names_iter = list(demographics_features_train_df.columns)
            pca_demo_comps_train_df_iter, pca_demo_obj_tr_iter, scaler_demo_pca_tr_iter, imputer_demo_pca_tr_iter = \
                pca_processor.run_general_pca(
                    df_all_features=demographics_features_train_df,
                    target_variance_auto=current_target_variance_demo_pca_mnl, 
                    random_state=random_state_cfg, fit_mode=True, component_prefix="PC_demo"
                )
            if pca_demo_comps_train_df_iter is None: pca_demo_comps_train_df_iter = pd.DataFrame(index=df_train_processed_iter.index)
        elif not apply_pca_to_demographics:
            pca_demo_comps_train_df_iter = demographics_features_train_df

        general_pca_input_list_train_iter = []
        actual_general_attrs_train_iter_pca = [col for col in general_attribute_cols_train_iter if col in df_train_processed_iter.columns]
        if actual_general_attrs_train_iter_pca:
            general_pca_input_list_train_iter.append(df_train_processed_iter[actual_general_attrs_train_iter_pca])

        if include_popagg_in_general_pca:
            current_popagg_cols_for_pca_train_iter = [col for col in aggregated_popularity_cols_train_iter if col in df_train_processed_iter.columns]
            if current_popagg_cols_for_pca_train_iter:
                general_pca_input_list_train_iter.append(df_train_processed_iter[current_popagg_cols_for_pca_train_iter])

        if include_queuelevel_in_general_pca:
            current_queue_cols_for_pca_train_iter = [col for col in queue_level_cols_train_iter if col in df_train_processed_iter.columns]
            if current_queue_cols_for_pca_train_iter:
                general_pca_input_list_train_iter.append(df_train_processed_iter[current_queue_cols_for_pca_train_iter])

        df_for_general_pca_input_train_iter = pd.concat(general_pca_input_list_train_iter, axis=1) if general_pca_input_list_train_iter else pd.DataFrame(index=df_train_processed_iter.index)
        general_pca_input_feature_names_train_iter: List[str] = list(df_for_general_pca_input_train_iter.columns)
        
        general_pca_comps_train_df_iter = pd.DataFrame(index=df_train_processed_iter.index)
        general_pca_obj_tr_iter, scaler_general_pca_tr_iter, imputer_general_pca_tr_iter = None, None, None

        if not df_for_general_pca_input_train_iter.empty:
            general_pca_comps_train_df_iter, general_pca_obj_tr_iter, scaler_general_pca_tr_iter, imputer_general_pca_tr_iter = \
                pca_processor.run_general_pca(
                    df_all_features=df_for_general_pca_input_train_iter,
                    target_variance_auto=current_pca_variance, 
                    random_state=random_state_cfg, fit_mode=True, component_prefix="PC_gen"
                )
            if general_pca_comps_train_df_iter is None: general_pca_comps_train_df_iter = pd.DataFrame(index=df_train_processed_iter.index)
        
        X_train_to_scale_list_iter = []
        if not general_pca_comps_train_df_iter.empty:
            X_train_to_scale_list_iter.append(general_pca_comps_train_df_iter)
        
        if not pca_demo_comps_train_df_iter.empty:
            X_train_to_scale_list_iter.append(pca_demo_comps_train_df_iter)

        if not include_popagg_in_general_pca:
            popagg_direct_train_iter = [col for col in aggregated_popularity_cols_train_iter if col in df_train_processed_iter.columns]
            if popagg_direct_train_iter:
                X_train_to_scale_list_iter.append(df_train_processed_iter[popagg_direct_train_iter])
        
        if not include_queuelevel_in_general_pca and experiment_config.get('INCLUDE_QUEUES_SEPARATELY', True):
            queue_direct_train_iter = [col for col in queue_level_cols_train_iter if col in df_train_processed_iter.columns]
            if queue_direct_train_iter:
                X_train_to_scale_list_iter.append(df_train_processed_iter[queue_direct_train_iter])
        
        X_train_to_scale_df_iter = pd.concat(X_train_to_scale_list_iter, axis=1) if X_train_to_scale_list_iter else pd.DataFrame(index=y_train_iter.index)
        X_train_to_scale_df_iter = X_train_to_scale_df_iter.loc[:,~X_train_to_scale_df_iter.columns.duplicated()].copy()

        train_pk_df_iter = pd.DataFrame(index=y_train_iter.index)
        if include_pk_flag_iter and pk_vars_dict_wide_iter:
            for pk_col_name, pk_val in pk_vars_dict_wide_iter.items():
                train_pk_df_iter[pk_col_name] = pk_val
        train_pk_df_iter = train_pk_df_iter.reindex(y_train_iter.index).fillna(0)
        
        mnl_results_train_iter, fit_ok_iter, _, final_X_train_for_model_df_iter, scaler_mnl_iter, \
        final_predictors_iter, feature_names_scaler_fit_on_iter = \
            multinomial_logit._fit_mnlogit_model_iteration(
                X_train_to_scale_df_iter,
                train_pk_df_iter,
                y_train_iter,
                base_category_train_iter,
                current_alpha_l1,
                experiment_config.get('p_value_threshold_mnlogit', global_config.P_VALUE_THRESHOLD_MNLOGIT_FS),
                experiment_config.get('enable_feature_selection_mnlogit', False),
                verbose_fit_debug=False,
                fit_scalers=True,
                include_price_index_flag=include_pk_flag_iter
            )

        if fit_ok_iter and mnl_results_train_iter and scaler_mnl_iter and feature_names_scaler_fit_on_iter:
            encoded_demo_cols_val_iter = [
                col for col in df_val_processed_iter.columns if col.startswith("enc_ord_") or col.startswith("enc_ohe_")
            ]
            demographics_features_val_df = df_val_processed_iter[encoded_demo_cols_val_iter].copy() if encoded_demo_cols_val_iter else pd.DataFrame(index=df_val_processed_iter.index)
            
            pca_demo_comps_val_df_iter = pd.DataFrame(index=df_val_processed_iter.index)
            if apply_pca_to_demographics and not demographics_features_val_df.empty and pca_demo_obj_tr_iter:
                demographics_features_val_df_reindexed = demographics_features_val_df.reindex(columns=demo_pca_input_names_iter, fill_value=0.0)
                pca_demo_comps_val_df_iter, _, _, _ = pca_processor.run_general_pca(
                    df_all_features=demographics_features_val_df_reindexed, fit_mode=False,
                    pca_obj_ref=pca_demo_obj_tr_iter, scaler_ref=scaler_demo_pca_tr_iter,
                    imputer_ref=imputer_demo_pca_tr_iter, component_prefix="PC_demo"
                )
                if pca_demo_comps_val_df_iter is None: pca_demo_comps_val_df_iter = pd.DataFrame(index=df_val_processed_iter.index)
            elif not apply_pca_to_demographics:
                pca_demo_comps_val_df_iter = demographics_features_val_df

            general_pca_comps_val_df_iter = pd.DataFrame(index=df_val_processed_iter.index)
            if not df_for_general_pca_input_train_iter.empty and general_pca_obj_tr_iter: 
                general_pca_input_list_val_iter = []
                actual_general_attrs_val_iter_pca = [col for col in general_pca_input_feature_names_train_iter if col in df_val_processed_iter.columns]
                if actual_general_attrs_val_iter_pca:
                     general_pca_input_list_val_iter.append(df_val_processed_iter[actual_general_attrs_val_iter_pca])
                
                if include_popagg_in_general_pca:
                    current_popagg_cols_for_pca_val_iter = [col for col in aggregated_popularity_cols_val_iter if col in df_val_processed_iter.columns]
                    if current_popagg_cols_for_pca_val_iter:
                        general_pca_input_list_val_iter.append(df_val_processed_iter[current_popagg_cols_for_pca_val_iter])
                if include_queuelevel_in_general_pca:
                    current_queue_cols_for_pca_val_iter = [col for col in queue_level_cols_val_iter if col in df_val_processed_iter.columns]
                    if current_queue_cols_for_pca_val_iter:
                        general_pca_input_list_val_iter.append(df_val_processed_iter[current_queue_cols_for_pca_val_iter])
                
                df_for_general_pca_input_val_raw = pd.concat(general_pca_input_list_val_iter, axis=1) if general_pca_input_list_val_iter else pd.DataFrame(index=df_val_processed_iter.index)
                df_for_general_pca_input_val_iter = df_for_general_pca_input_val_raw.reindex(columns=general_pca_input_feature_names_train_iter, fill_value=0.0)

                if not df_for_general_pca_input_val_iter.empty:
                    general_pca_comps_val_df_iter, _, _, _ = pca_processor.run_general_pca(
                        df_all_features=df_for_general_pca_input_val_iter, fit_mode=False,
                        pca_obj_ref=general_pca_obj_tr_iter, scaler_ref=scaler_general_pca_tr_iter,
                        imputer_ref=imputer_general_pca_tr_iter, component_prefix="PC_gen"
                    )
                if general_pca_comps_val_df_iter is None: general_pca_comps_val_df_iter = pd.DataFrame(index=df_val_processed_iter.index)

            X_val_to_scale_list_iter = []
            if not general_pca_comps_val_df_iter.empty: X_val_to_scale_list_iter.append(general_pca_comps_val_df_iter)
            if not pca_demo_comps_val_df_iter.empty: X_val_to_scale_list_iter.append(pca_demo_comps_val_df_iter)
            if not include_popagg_in_general_pca:
                popagg_direct_val_iter = [col for col in aggregated_popularity_cols_val_iter if col in df_val_processed_iter.columns]
                if popagg_direct_val_iter: X_val_to_scale_list_iter.append(df_val_processed_iter[popagg_direct_val_iter])
            if not include_queuelevel_in_general_pca and experiment_config.get('INCLUDE_QUEUES_SEPARATELY', True):
                queue_direct_val_iter = [col for col in queue_level_cols_val_iter if col in df_val_processed_iter.columns]
                if queue_direct_val_iter: X_val_to_scale_list_iter.append(df_val_processed_iter[queue_direct_val_iter])
            
            X_val_candidate_for_scaling_df_iter = pd.concat(X_val_to_scale_list_iter, axis=1) if X_val_to_scale_list_iter else pd.DataFrame(index=y_val_iter.index)
            X_val_candidate_for_scaling_df_iter = X_val_candidate_for_scaling_df_iter.loc[:,~X_val_candidate_for_scaling_df_iter.columns.duplicated()].copy()

            scaled_X_val_df_iter = pd.DataFrame(index=y_val_iter.index)
            if feature_names_scaler_fit_on_iter and not X_val_candidate_for_scaling_df_iter.empty:
                X_val_reindexed_for_scaling = X_val_candidate_for_scaling_df_iter.reindex(columns=feature_names_scaler_fit_on_iter, fill_value=0.0).fillna(0.0)
                if X_val_reindexed_for_scaling.shape[1] == scaler_mnl_iter.n_features_in_:
                    X_val_clipped_iter = np.clip(X_val_reindexed_for_scaling.values, -10, 10) 
                    scaled_X_val_values_iter = scaler_mnl_iter.transform(X_val_clipped_iter)
                    scaled_X_val_df_iter = pd.DataFrame(scaled_X_val_values_iter, columns=feature_names_scaler_fit_on_iter, index=y_val_iter.index)
                else:
                    scaled_X_val_df_iter = pd.DataFrame(0.0, index=y_val_iter.index, columns=feature_names_scaler_fit_on_iter)

            val_pk_df_pred_iter = pd.DataFrame(index=y_val_iter.index)
            if include_pk_flag_iter and pk_vars_dict_wide_iter:
                for pk_col_name, pk_val in pk_vars_dict_wide_iter.items():
                    val_pk_df_pred_iter[pk_col_name] = pk_val
            val_pk_df_pred_iter = val_pk_df_pred_iter.reindex(y_val_iter.index).fillna(0)

            X_val_unconst_parts_iter = []
            for col_fp_iter in final_predictors_iter: 
                if col_fp_iter in scaled_X_val_df_iter.columns:
                    X_val_unconst_parts_iter.append(scaled_X_val_df_iter[[col_fp_iter]])
                elif include_pk_flag_iter and col_fp_iter in val_pk_df_pred_iter.columns:
                    X_val_unconst_parts_iter.append(val_pk_df_pred_iter[[col_fp_iter]].clip(-10, 10)) 

            X_val_unconst_iter = pd.concat(X_val_unconst_parts_iter, axis=1) if X_val_unconst_parts_iter else pd.DataFrame(index=y_val_iter.index)
            X_val_unconst_iter = X_val_unconst_iter.reindex(columns=final_predictors_iter, fill_value=0.0)

            X_val_const_iter = sm.add_constant(X_val_unconst_iter, has_constant='add', prepend=True)
            if 'const' in X_val_const_iter.columns: X_val_const_iter['const'] = 1.0

            model_exog_names_iter = mnl_results_train_iter.model.exog_names
            X_val_final_predict_iter = X_val_const_iter.reindex(columns=model_exog_names_iter, fill_value=0).fillna(0.0).clip(-25, 25)

            pred_probs_val_iter_raw = mnl_results_train_iter.predict(X_val_final_predict_iter)
            pred_probs_val_df_iter: Optional[pd.DataFrame] = None
            num_current_iter_categories = len(current_iter_model_categories_ordered)

            if isinstance(pred_probs_val_iter_raw, np.ndarray):
                if pred_probs_val_iter_raw.ndim == 1 and num_current_iter_categories == 2:
                    prob_cat1_iter = pred_probs_val_iter_raw
                    pred_probs_val_df_iter = pd.DataFrame({
                        current_iter_model_categories_ordered[0]: 1 - prob_cat1_iter,
                        current_iter_model_categories_ordered[1]: prob_cat1_iter
                    }, index=X_val_final_predict_iter.index)
                elif pred_probs_val_iter_raw.ndim == 2 and pred_probs_val_iter_raw.shape[1] == num_current_iter_categories:
                    pred_probs_val_df_iter = pd.DataFrame(pred_probs_val_iter_raw, index=X_val_final_predict_iter.index, columns=current_iter_model_categories_ordered)
                elif pred_probs_val_iter_raw.ndim == 2 and pred_probs_val_iter_raw.shape[1] == num_current_iter_categories - 1:
                    base_cat_name_iter = current_iter_model_categories_ordered[0]
                    other_cat_names_iter = current_iter_model_categories_ordered[1:]
                    if len(other_cat_names_iter) == pred_probs_val_iter_raw.shape[1]:
                        temp_df_iter = pd.DataFrame(pred_probs_val_iter_raw, index=X_val_final_predict_iter.index, columns=other_cat_names_iter)
                        temp_df_iter[base_cat_name_iter] = 1 - temp_df_iter.sum(axis=1)
                        pred_probs_val_df_iter = temp_df_iter.reindex(columns=current_iter_model_categories_ordered)
            elif isinstance(pred_probs_val_iter_raw, pd.DataFrame):
                if pred_probs_val_iter_raw.shape[1] == num_current_iter_categories:
                    pred_probs_val_df_iter = pred_probs_val_iter_raw.copy()
                    pred_probs_val_df_iter.columns = current_iter_model_categories_ordered
                elif pred_probs_val_iter_raw.shape[1] == num_current_iter_categories - 1:
                    base_cat_name_iter = current_iter_model_categories_ordered[0]
                    other_cat_names_iter = current_iter_model_categories_ordered[1:]
                    if len(other_cat_names_iter) == pred_probs_val_iter_raw.shape[1]:
                        temp_df_iter = pred_probs_val_iter_raw.copy()
                        temp_df_iter.columns = other_cat_names_iter
                        temp_df_iter[base_cat_name_iter] = 1 - temp_df_iter.sum(axis=1)
                        pred_probs_val_df_iter = temp_df_iter.reindex(columns=current_iter_model_categories_ordered)

            if pred_probs_val_df_iter is None:
                 return -1.0, None

            pred_probs_val_df_iter_aligned_for_metrics = pred_probs_val_df_iter.reindex(columns=all_shop_names_ordered_val_iter, fill_value=0.0)
            predicted_choices_val_iter = pred_probs_val_df_iter_aligned_for_metrics.idxmax(axis=1).astype(str)

            metrics = evaluation.get_classification_metrics(
                y_val_iter, predicted_choices_val_iter, labels=all_shop_names_ordered_val_iter
            )
            current_metric_value = metrics.get(metric_to_optimize, 0.0) if metrics else 0.0

            iteration_artifacts = {
                "model_object": mnl_results_train_iter,
                "X_input_to_model_with_const": final_X_train_for_model_df_iter,
                "fitted_scaler_X_to_scale": scaler_mnl_iter,
                "feature_names_scaler_was_fit_on": feature_names_scaler_fit_on_iter,
                "final_predictors_in_model_excl_const": final_predictors_iter,
                "general_pca_object": general_pca_obj_tr_iter,
                "general_pca_scaler": scaler_general_pca_tr_iter,
                "general_pca_imputer": imputer_general_pca_tr_iter,
                "general_pca_input_feature_names": general_pca_input_feature_names_train_iter,
                "demo_pca_object": pca_demo_obj_tr_iter, 
                "demo_pca_scaler": scaler_demo_pca_tr_iter,
                "demo_pca_imputer": imputer_demo_pca_tr_iter,
                "demo_pca_input_feature_names": demo_pca_input_names_iter, 
                "model_categories_ordered_iter": current_iter_model_categories_ordered,
            }
        else: 
            current_metric_value = -1.0
            iteration_artifacts = None

    except Exception as e:
        print(f"ERROR in MNLogit GS Iter (GenPCA Var: {current_pca_variance}, DemoPCA Var: {current_target_variance_demo_pca_mnl}, Alpha L1: {current_alpha_l1}): {type(e).__name__} - {e}")
        import traceback; traceback.print_exc()
        current_metric_value = -1.0
        iteration_artifacts = None

    return current_metric_value, iteration_artifacts


def grid_search_mnlogit_pca_adapted(
    df_train_processed_gs: pd.DataFrame, 
    y_train_gs: pd.Series,
    general_attribute_cols_train_gs: List[str], 
    aggregated_popularity_cols_train_names_gs: List[str], 
    queue_level_cols_train_names_gs: List[str],           
    pk_variables_for_model_dict_wide_gs: Dict[str, float],
    base_category_train_gs: Optional[str], 
    df_validation_processed_gs: pd.DataFrame, 
    y_validation_gs: pd.Series,
    aggregated_popularity_cols_val_names_gs: List[str],
    queue_level_cols_val_names_gs: List[str],
    all_shop_names_ordered_val_gs: List[str], 
    experiment_config: Dict[str, Any]
) -> Tuple[Dict[str, Any], float, List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Выполняет Grid Search для модели Multinomial Logit с PCA.

    Итерирует по сетке гиперпараметров (дисперсия для общего и демо-PCA,
    альфа L1-регуляризации), вызывает `_run_mnlogit_iteration_for_grid_search`
    для каждой комбинации, отслеживает лучшую метрику и возвращает лучшие
    параметры и артефакты.

    Args:
        df_train_processed_gs (pd.DataFrame): Подготовленный тренировочный DataFrame.
        y_train_gs (pd.Series): Целевая переменная для трейна.
        # ... (остальные данные для трейна и валидации) ...
        experiment_config (Dict[str, Any]): Словарь с конфигурацией эксперимента,
                                             содержащий сетки для поиска.

    Returns:
        Tuple[Dict[str, Any], float, List[Dict[str, Any]], Optional[Dict[str, Any]]]:
            - Dict[str, Any]: Словарь с лучшими найденными гиперпараметрами.
            - float: Лучшее значение метрики, достигнутое на валидации.
            - List[Dict[str, Any]]: История всех итераций Grid Search.
            - Optional[Dict[str, Any]]: Словарь с артефактами лучшей итерации.
    """ 
    pca_variance_grid = experiment_config.get('pca_variance_grid_mnlogit', global_config.PCA_VARIANCE_GRID_MNLOGIT)
    alpha_l1_grid = experiment_config.get('alpha_l1_grid_mnlogit', global_config.ALPHA_L1_GRID_MNLOGIT)
    metric_to_optimize = experiment_config.get('metric_to_optimize_mnlogit', global_config.METRIC_TO_OPTIMIZE_MNLOGIT)
    apply_pca_to_demographics_mnl = experiment_config.get("PCA_FOR_DEMOGRAPHICS_MNL", True)
    target_variance_demo_pca_mnlogit_grid = experiment_config.get('TARGET_VARIANCE_DEMO_PCA_MNL_GRID', [None])
    if not apply_pca_to_demographics_mnl:
        target_variance_demo_pca_mnlogit_grid = [None]

    results_history: List[Dict[str, Any]] = []
    best_metric_value = -float('inf')
    best_params: Dict[str, Any] = {}
    best_artifacts_from_gs: Optional[Dict[str, Any]] = None 

    if y_validation_gs.empty:
        print("Warning (grid_search_mnlogit_pca_adapted): y_validation_gs is empty.")

    total_iterations = len(pca_variance_grid) * len(alpha_l1_grid) * len(target_variance_demo_pca_mnlogit_grid)
    with tqdm(total=total_iterations, desc="MNLogit Grid Search") as pbar:
        for pca_var in pca_variance_grid: 
            for demo_pca_var in target_variance_demo_pca_mnlogit_grid:
                for alpha_l1 in alpha_l1_grid:
                    pbar.set_description(f"MNLogit GS - GenPCA: {pca_var:.2f}, DemoPCA: {demo_pca_var if demo_pca_var is not None else 'N/A'}, AlphaL1: {alpha_l1:.3f}")
                    
                    current_metric, current_iter_artifacts = _run_mnlogit_iteration_for_grid_search(
                        df_train_processed_iter=df_train_processed_gs.copy(),
                        y_train_iter=y_train_gs.copy(),
                        general_attribute_cols_train_iter=general_attribute_cols_train_gs,
                        aggregated_popularity_cols_train_iter=aggregated_popularity_cols_train_names_gs,
                        queue_level_cols_train_iter=queue_level_cols_train_names_gs,
                        pk_vars_dict_wide_iter=pk_variables_for_model_dict_wide_gs,
                        base_category_train_iter=base_category_train_gs,
                        df_val_processed_iter=df_validation_processed_gs.copy(),
                        y_val_iter=y_validation_gs.copy(),
                        aggregated_popularity_cols_val_iter=aggregated_popularity_cols_val_names_gs,
                        queue_level_cols_val_iter=queue_level_cols_val_names_gs,
                        all_shop_names_ordered_val_iter=all_shop_names_ordered_val_gs,
                        current_pca_variance=pca_var,
                        current_target_variance_demo_pca_mnl=demo_pca_var, 
                        current_alpha_l1=alpha_l1,
                        experiment_config=experiment_config,
                        metric_to_optimize=metric_to_optimize
                    )
                    
                    iter_result_entry = {
                        'target_explained_variance_general_pca': pca_var,
                        'alpha_l1': alpha_l1,
                        metric_to_optimize: current_metric
                    }
                    if apply_pca_to_demographics_mnl and demo_pca_var is not None:
                        iter_result_entry['target_explained_variance_demo_pca'] = demo_pca_var

                    results_history.append(iter_result_entry)

                    if current_metric > best_metric_value and current_iter_artifacts is not None:
                        best_metric_value = current_metric
                        best_params = {
                            'target_explained_variance_general_pca': pca_var,
                            'alpha_l1': alpha_l1
                        }
                        if apply_pca_to_demographics_mnl and demo_pca_var is not None:
                             best_params['target_explained_variance_demo_pca'] = demo_pca_var
                        
                        best_artifacts_from_gs = current_iter_artifacts
                    
                    pbar.set_postfix_str(f"Best {metric_to_optimize}: {best_metric_value:.4f}")
                    pbar.update(1)
                
    return best_params, best_metric_value, results_history, best_artifacts_from_gs


def run_mnlogit_experiment(
    train_file_path: str,
    val_file_path: str,
    experiment_config: Dict[str, Any],
    artifact_manager: ModelArtifactManager,
    db: Optional[Session] = None, 
    experiment_db_id: Optional[int] = None 
) -> ExperimentResult:
    """
    Полный конвейер для запуска и оценки эксперимента с моделью MNLogit.

    Это высокоуровневая функция, которая управляет всем процессом:
    1. Обновляет статус эксперимента в БД на "running".
    2. Загружает и выравнивает данные.
    3. Вызывает `prepare_data` для полного feature engineering.
    4. Запускает `grid_search_mnlogit_pca_adapted` для поиска гиперпараметров.
    5. Оценивает лучшую модель, полученную из Grid Search, на train и validation.
    6. Запускает Bootstrap для оценки стабильности признаков (если включено).
    7. Сохраняет все артефакты и результаты с помощью `ModelArtifactManager`.
    8. Сохраняет итоговые результаты и обновляет статус в БД на "completed" или "failed".

    Args:
        train_file_path (str): Путь к тренировочному файлу.
        val_file_path (str): Путь к валидационному файлу.
        experiment_config (Dict[str, Any]): Полная конфигурация эксперимента.
        artifact_manager (ModelArtifactManager): Менеджер для сохранения артефактов.
        db (Optional[Session]): Сессия БД для логирования.
        experiment_db_id (Optional[int]): ID эксперимента в БД.

    Returns:
        ExperimentResult: Объект со всеми результатами эксперимента.
    """
    exp_name = str(experiment_config.get('experiment_name', 'Unnamed_MNLogit_Experiment'))
    print(f"\n=== Запуск эксперимента MNLogit: {exp_name} ===")

    if db and experiment_db_id:
        crud.update_experiment_status(db, experiment_db_id, status="running")
        
    exp_config_hash = artifact_manager.get_config_hash(experiment_config)
    exp_artifacts_path = artifact_manager.get_experiment_artifacts_path(exp_name, exp_config_hash)


    try:
        df_train_aligned, df_val_aligned, target_col = _load_and_align_data_for_experiment(
            train_file_path, val_file_path, experiment_config, exp_name
        )
        if df_train_aligned is None:
            return ExperimentResult(exp_name, {}, -1.0, "error_loading_train_data", model_artifacts_path=exp_artifacts_path)

        shop_names_cfg = experiment_config.get('SHOP_NAMES_CONFIG', global_config.SHOP_NAMES_CONFIG)
        pop_pattern = experiment_config.get('POPULARITY_PATTERN_RE', global_config.POPULARITY_PATTERN_RE)
        trend_pattern = experiment_config.get('TRENDINESS_PATTERN_RE', global_config.TRENDINESS_PATTERN_RE)
        queue_pattern = experiment_config.get('QUEUE_PATTERN_RE', global_config.QUEUE_PATTERN_RE)
        
        _, _, _, shop_attrs_train_mnl_dict, demo_cols_train_raw_mnl = \
            column_helper.identify_column_roles(df_train_aligned, target_col, shop_names_cfg, pop_pattern, trend_pattern, queue_pattern, df_name="Трейн MNL")
        general_attribute_cols_train_mnl = [col for sublist in shop_attrs_train_mnl_dict.values() for col in sublist]
        
        if df_val_aligned is not None:
            _, _, _, shop_attrs_val_mnl_dict, _ = \
                column_helper.identify_column_roles(df_val_aligned, target_col, shop_names_cfg, pop_pattern, trend_pattern, queue_pattern, df_name="Валидация MNL")

        df_train_fe_mnl, y_train_mnl, df_val_fe_mnl, y_val_mnl, artifacts_fe_mnl_preparation = data_loader.prepare_data(
            df_train_aligned,
            df_val_aligned if df_val_aligned is not None else pd.DataFrame(columns=df_train_aligned.columns),
            target_col,
            experiment_config,
            exp_type='mnlogit'
        )
        artifacts_fe_mnl_preparation['df_train_raw_sample_for_queue_median_mnl'] = df_train_fe_mnl.copy() 

        if y_train_mnl.empty:
            print(f"  Ошибка MNLogit Exp '{exp_name}': y_train_mnl пуст после обработки.")
            return ExperimentResult(exp_name, {}, -1.0, "error_y_train_empty", model_artifacts_path=exp_artifacts_path)
        if df_val_aligned is not None and y_val_mnl.empty :
            print(f"  Предупреждение MNLogit Exp '{exp_name}': y_val_mnl пуст после обработки.")

        agg_pop_cols_train_names_mnl = list(artifacts_fe_mnl_preparation.get('agg_cols_map_train_mnlogit', {}).values())
        queue_level_cols_train_names_mnl = list(artifacts_fe_mnl_preparation.get('queue_level_cols_map_train_mnlogit', {}).values())
        agg_pop_cols_val_names_mnl = list(artifacts_fe_mnl_preparation.get('agg_cols_map_val_mnlogit', {}).values()) if df_val_aligned is not None else []
        queue_level_cols_val_names_mnl = list(artifacts_fe_mnl_preparation.get('queue_level_cols_map_val_mnlogit', {}).values()) if df_val_aligned is not None else []
        pk_vars_wide_mnl = artifacts_fe_mnl_preparation.get('pk_variables_for_model_dict_mnlogit', {})
        
        all_shops_train_mnl = artifacts_fe_mnl_preparation.get('ALL_SHOP_NAMES_ORDERED_TRAIN_mnlogit', [])
        if not all_shops_train_mnl:
            print(f"КРИТИЧЕСКАЯ ОШИБКА (run_mnlogit_experiment): 'ALL_SHOP_NAMES_ORDERED_TRAIN_mnlogit' не найден.")
            return ExperimentResult(exp_name, {}, -1.0, "error_critical_no_shop_list_artifact", model_artifacts_path=exp_artifacts_path)
        artifacts_for_final_model: Dict[str, Any] = {'model_categories_ordered_mnl': all_shops_train_mnl}
        artifacts_for_final_model['general_model_demo_encoders_mnl'] = artifacts_fe_mnl_preparation.get(f'demo_encoders_mnlogit')


        all_shops_val_mnl = artifacts_fe_mnl_preparation.get('ALL_SHOP_NAMES_ORDERED_VAL_mnlogit', []) if df_val_aligned is not None else []
        base_category_mnl = artifacts_fe_mnl_preparation.get('BASE_SHOP_FOR_mnlogit')

        if not base_category_mnl :
            print(f"  Ошибка MNLogit Exp '{exp_name}': Базовая кофейня не определена.")
            return ExperimentResult(exp_name, {}, -1.0, "error_base_shop_undefined", model_artifacts_path=exp_artifacts_path)

        print("  Шаг 4: Grid Search для MNLogit...")
        y_val_mnl_reset_for_gs = y_val_mnl.reset_index(drop=True) if df_val_aligned is not None and not y_val_mnl.empty else pd.Series(dtype='object')

        best_hyperparams_mnlogit, best_metric_mnlogit, gs_history_mnlogit, best_gs_artifacts = \
            grid_search_mnlogit_pca_adapted(
                df_train_fe_mnl, y_train_mnl,
                general_attribute_cols_train_mnl, 
                agg_pop_cols_train_names_mnl, queue_level_cols_train_names_mnl,
                pk_vars_wide_mnl, base_category_mnl,
                df_val_fe_mnl if df_val_aligned is not None else pd.DataFrame(index=df_train_fe_mnl.index),
                y_val_mnl_reset_for_gs,
                agg_pop_cols_val_names_mnl, queue_level_cols_val_names_mnl,
                all_shops_val_mnl,
                experiment_config
            )

        if not best_hyperparams_mnlogit or best_gs_artifacts is None:
            print(f"  MNLogit Exp '{exp_name}': Grid Search не нашел оптимальных параметров или артефактов.")
            return ExperimentResult(exp_name, {}, -1.0,
                                    experiment_config.get('metric_to_optimize_mnlogit', "metric_error_gs"),
                                    grid_search_history=gs_history_mnlogit, model_artifacts_path=exp_artifacts_path)

        experiment_config['best_alpha_l1_mnlogit'] = best_hyperparams_mnlogit['alpha_l1']
        if experiment_config.get("PCA_FOR_DEMOGRAPHICS_MNL", True) and 'target_explained_variance_demo_pca' in best_hyperparams_mnlogit:
            experiment_config['best_target_explained_variance_demo_pca'] = best_hyperparams_mnlogit['target_explained_variance_demo_pca']


        print("  Шаг 5: Использование артефактов лучшей модели из Grid Search...")
        final_mnlogit_model_obj = best_gs_artifacts["model_object"]
        
        artifacts_for_final_model.update({
            'mnlogit_model': final_mnlogit_model_obj,
            'final_model_X_to_scale_scaler_mnl': best_gs_artifacts["fitted_scaler_X_to_scale"],
            'feature_names_X_to_scale_scaler_was_fit_on_mnl': best_gs_artifacts["feature_names_scaler_was_fit_on"],
            'final_model_input_feature_names_mnl': best_gs_artifacts["model_object"].model.exog_names,
            'general_pca_object_mnl': best_gs_artifacts.get("general_pca_object"),
            'general_pca_scaler_mnl': best_gs_artifacts.get("general_pca_scaler"),
            'general_pca_imputer_mnl': best_gs_artifacts.get("general_pca_imputer"),
            'general_pca_input_feature_names_mnl': best_gs_artifacts.get("general_pca_input_feature_names"),
            'demo_pca_object_mnl': best_gs_artifacts.get("demo_pca_object"), 
            'demo_pca_scaler_mnl': best_gs_artifacts.get("demo_pca_scaler"),
            'demo_pca_imputer_mnl': best_gs_artifacts.get("demo_pca_imputer"),
            'demo_pca_input_feature_names_mnl': best_gs_artifacts.get("demo_pca_input_feature_names"),
            'pk_variables_for_model_dict_mnlogit': pk_vars_wide_mnl, 
            'df_train_raw_sample_for_queue_median_mnl': artifacts_fe_mnl_preparation.get('df_train_raw_sample_for_queue_median_mnl')
        })

        final_model_selected_predictors = best_gs_artifacts["final_predictors_in_model_excl_const"]

        print("  Шаг 6: Оценка финальной модели MNLogit...")
        metrics_train_dict_mnl: Optional[Dict[str, Any]] = None
        if final_mnlogit_model_obj:
            pred_train_df_mnl = multinomial_logit.predict_mnlogit(
                df_train_fe_mnl, final_mnlogit_model_obj, artifacts_for_final_model, experiment_config
            )
            if pred_train_df_mnl is not None and 'predicted_choice_mnlogit' in pred_train_df_mnl:
                metrics_train_dict_mnl = evaluation.get_classification_metrics(
                    y_train_mnl, pred_train_df_mnl['predicted_choice_mnlogit'], labels=all_shops_train_mnl
                )
                evaluation.print_classification_metrics(metrics_train_dict_mnl, f"{exp_name} - Final Train")
                train_fit_summary = evaluation.get_logit_model_fit_summary(
                    final_mnlogit_model_obj, y_train_mnl, pred_train_df_mnl, all_shops_train_mnl
                )
                evaluation.print_logit_model_fit_summary(train_fit_summary, f"{exp_name} - Final Train Fit")

        metrics_val_dict_mnl: Optional[Dict[str, Any]] = None
        if final_mnlogit_model_obj and df_val_aligned is not None and not y_val_mnl.empty:
            pred_val_df_mnl = multinomial_logit.predict_mnlogit(
                df_val_fe_mnl, final_mnlogit_model_obj, artifacts_for_final_model, experiment_config
            )
            if pred_val_df_mnl is not None and 'predicted_choice_mnlogit' in pred_val_df_mnl:
                metrics_val_dict_mnl = evaluation.get_classification_metrics(
                    y_val_mnl, pred_val_df_mnl['predicted_choice_mnlogit'], labels=all_shops_val_mnl
                )
                evaluation.print_classification_metrics(metrics_val_dict_mnl, f"{exp_name} - Final Validation")
                val_fit_summary = evaluation.get_logit_model_fit_summary(
                    final_mnlogit_model_obj, y_val_mnl, pred_val_df_mnl, all_shops_val_mnl
                )
                evaluation.print_logit_model_fit_summary(val_fit_summary, f"{exp_name} - Final Validation Fit (Manual LL)")

        bootstrap_results_data_mnl: Optional[Dict[str, Any]] = None
        if experiment_config.get('run_bootstrap_mnlogit', False) and final_mnlogit_model_obj:
            print(f"  Шаг 7: Bootstrap для MNLogit Exp '{exp_name}'...")
            bootstrap_results_data_mnl = run_mnlogit_bootstrap(
                df_train_processed_boot=df_train_fe_mnl, 
                y_train_boot=y_train_mnl,
                general_attribute_cols_train_boot=general_attribute_cols_train_mnl,
                demo_train_cols_boot=demo_cols_train_raw_mnl, 
                main_general_pca_object=artifacts_for_final_model.get('general_pca_object_mnl'),
                main_general_pca_scaler=artifacts_for_final_model.get('general_pca_scaler_mnl'),
                main_general_pca_imputer=artifacts_for_final_model.get('general_pca_imputer_mnl'),
                main_general_model_demo_encoders=artifacts_for_final_model.get('general_model_demo_encoders_mnl'),
                main_general_pca_input_feature_names=artifacts_for_final_model.get('general_pca_input_feature_names_mnl'),
                artifacts_for_fe_cols=artifacts_for_final_model,
                pk_vars_dict_wide_boot=pk_vars_wide_mnl,
                base_category_boot=base_category_mnl,
                all_shop_names_ordered_train_boot=all_shops_train_mnl,
                main_mnlogit_model_results=final_mnlogit_model_obj,
                experiment_config=experiment_config
            )

        print(f"  Шаг 8: Сохранение артефактов для MNLogit Exp '{exp_name}'...")
        artifact_manager.save_artifact(artifacts_for_final_model, exp_name, "mnlogit_prediction_artifacts_final", exp_config_hash)
        if metrics_train_dict_mnl: artifact_manager.save_artifact(metrics_train_dict_mnl, exp_name, "metrics_train_mnlogit_final", exp_config_hash)
        if metrics_val_dict_mnl: artifact_manager.save_artifact(metrics_val_dict_mnl, exp_name, "metrics_validation_mnlogit_final", exp_config_hash)
        if gs_history_mnlogit: artifact_manager.save_artifact(gs_history_mnlogit, exp_name, "grid_search_history_mnlogit", exp_config_hash)
        if bootstrap_results_data_mnl: artifact_manager.save_artifact(bootstrap_results_data_mnl, exp_name, "bootstrap_results_mnlogit", exp_config_hash)
        
        summary_str = None
        if final_mnlogit_model_obj and hasattr(final_mnlogit_model_obj, 'summary'):
            try:
                summary_str = final_mnlogit_model_obj.summary().as_html()
                artifact_manager.save_artifact(summary_str, exp_name, f"final_model_summary_mnlogit", exp_config_hash)
            except Exception as e_summary:
                print(f"  Warning: Could not generate or save model summary for MNLogit: {e_summary}")

        current_status = "completed"

        result_obj = ExperimentResult(
            experiment_name=exp_name,
            best_hyperparameters=best_hyperparams_mnlogit,
            best_metric_value=best_metric_mnlogit,
            metric_optimized=experiment_config.get('metric_to_optimize_mnlogit', global_config.METRIC_TO_OPTIMIZE_MNLOGIT),
            metrics_train=metrics_train_dict_mnl,
            metrics_validation=metrics_val_dict_mnl,
            model_artifacts_path=exp_artifacts_path,
            grid_search_history=gs_history_mnlogit,
            bootstrap_results=bootstrap_results_data_mnl,
            final_model_predictors=final_model_selected_predictors,
            final_model_summary=summary_str,
            final_model_object=final_mnlogit_model_obj
        )

    except Exception as e:
        print(f"Ошибка во время выполнения эксперимента MNLogit '{exp_name}': {e}")
        import traceback
        traceback.print_exc()
        current_status = "failed"
        result_obj = ExperimentResult(
            experiment_name=exp_name, best_hyperparameters={}, best_metric_value=-1.0,
            metric_optimized=experiment_config.get('metric_to_optimize_mnlogit', "error"),
            model_artifacts_path=exp_artifacts_path
        )

    if db and experiment_db_id:
        try:
            run_data_to_save = schemas.ExperimentRunCreate(
                experiment_id=experiment_db_id,
                best_hyperparameters_json=json.dumps(result_obj.best_hyperparameters, cls=NpEncoder) if result_obj.best_hyperparameters else None,
                best_metric_value=result_obj.best_metric_value,
                metric_optimized=result_obj.metric_optimized,
                metrics_train_json=json.dumps(result_obj.metrics_train, cls=NpEncoder) if result_obj.metrics_train else None,
                metrics_validation_json=json.dumps(result_obj.metrics_validation, cls=NpEncoder) if result_obj.metrics_validation else None,
                bootstrap_results_json=json.dumps(result_obj.bootstrap_results, cls=NpEncoder) if result_obj.bootstrap_results else None,
                final_model_predictors_json=json.dumps(result_obj.final_model_predictors) if result_obj.final_model_predictors else None,
                final_model_summary_html=result_obj.final_model_summary,
                completed_at=datetime.now()
            )
            crud.create_experiment_run(db=db, run_data=run_data_to_save, experiment_id=experiment_db_id)
            crud.update_experiment_status(db, experiment_db_id, status=current_status, artifacts_path=exp_artifacts_path)
            print(f"  Результаты для MNLogit Exp '{exp_name}' (ID: {experiment_db_id}) сохранены в БД.")
        except Exception as e_db:
            print(f"  Ошибка сохранения результатов MNLogit Exp '{exp_name}' в БД: {e_db}")
            import traceback
            traceback.print_exc()
            if experiment_db_id:
                crud.update_experiment_status(db, experiment_db_id, status="failed_saving_results")    

    print(f"Эксперимент MNLogit '{exp_name}' обработан.")
    return result_obj    


# --- Вспомогательная функция для загрузки данных в конвейерах ---

def _load_and_align_data_for_experiment(
    train_file_path: str, val_file_path: str, config: Dict[str, Any], exp_name_for_log: str
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], str]:
    """
    Внутренняя вспомогательная функция для загрузки и выравнивания данных.

    Эта функция централизует логику загрузки тренировочного и валидационного
    наборов данных. Она выполняет следующие ключевые действия:
    1.  Загружает данные из CSV с помощью `data_loader.load_data`, который
        обрабатывает пропуски, заменяет маркеры и переименовывает целевую колонку.
    2.  Обрабатывает ошибки, в частности, ситуацию, когда один из файлов
        отсутствует. Отсутствие трейна - критическая ошибка, отсутствие
        валидации - некритическая (эксперимент может продолжаться без оценки
        на валидации).
    3.  Вызывает `data_loader.align_datasets`, чтобы привести оба набора данных
        к единой структуре колонок (оставляя только общие признаки). Это
        критически важный шаг для предотвращения ошибок на последующих этапах
        обработки.

    Args:
        train_file_path (str): Путь к тренировочному файлу CSV.
        val_file_path (str): Путь к валидационному файлу CSV.
        config (Dict[str, Any]): Словарь конфигурации эксперимента, из которого
                                 берутся имена целевой колонки и другие параметры.
        exp_name_for_log (str): Имя эксперимента для использования в логах и сообщениях
                                об ошибках.

    Returns:
        Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], str]: Кортеж, содержащий:
            - Выровненный тренировочный DataFrame или None в случае критической ошибки.
            - Выровненный валидационный DataFrame или None, если он не был загружен.
            - Имя целевой колонки.
    """
    # Шаг 1: Загрузка данных с помощью обертки из data_loader
    df_train_raw = data_loader.load_data(
        train_file_path,
        target_column_original=config.get('TARGET_COLUMN_ORIGINAL', global_config.TARGET_COLUMN_ORIGINAL),
        target_column_new=config.get('TARGET_COLUMN_NEW', global_config.TARGET_COLUMN_NEW),
        marker_replacements_param=config.get('DEFAULT_MARKER_REPLACEMENTS', global_config.DEFAULT_MARKER_REPLACEMENTS),
        is_synthetic_set=True,
        real_data_filepath_for_synthetic_structure=val_file_path
    )
    df_val_raw = data_loader.load_data(
        val_file_path,
        target_column_original=config.get('TARGET_COLUMN_ORIGINAL', global_config.TARGET_COLUMN_ORIGINAL),
        target_column_new=config.get('TARGET_COLUMN_NEW', global_config.TARGET_COLUMN_NEW),
        marker_replacements_param=config.get('DEFAULT_MARKER_REPLACEMENTS', global_config.DEFAULT_MARKER_REPLACEMENTS)
    )
    target_col = config.get('TARGET_COLUMN_NEW', global_config.TARGET_COLUMN_NEW)

    # Шаг 2: Обработка ошибок загрузки
    if df_train_raw.empty :
        print(f"  Ошибка в '{exp_name_for_log}': Тренировочный файл '{train_file_path}' не загружен или пуст.")
        return None, None, target_col
    if df_val_raw.empty:
        print(f"  Ошибка в '{exp_name_for_log}': Валидационный файл '{val_file_path}' не загружен или пуст.")
        # Выравниваем трейн сам с собой (чтобы вернуть DataFrame с корректной структурой)
        df_train_aligned, _ = data_loader.align_datasets(df_train_raw, pd.DataFrame(columns=df_train_raw.columns), target_col)
        return df_train_aligned, None, target_col

    # Шаг 3: Выравнивание датасетов для консистентности колонок
    df_train_aligned, df_val_aligned = data_loader.align_datasets(df_train_raw, df_val_raw, target_col)
    return df_train_aligned, df_val_aligned, target_col

# --- Функции Bootstrap ---

def run_clogit_bootstrap(
    df_train_processed_boot: pd.DataFrame, 
    y_train_boot: pd.Series,
    shop_specific_attrs_train_boot: Dict[str, List[str]], 
    pk_vars_dict_boot: Dict[str, float],
    all_shop_names_ordered_train_boot: List[str],
    base_shop_for_clogit_boot: str,
    artifacts_for_fe_cols: Optional[Dict[str, Any]], 
    main_clogit_model: Union[L1MultinomialResultsWrapper, MultinomialResultsWrapper],
    main_shop_pca_objects: Dict[str, Optional[PCA]],
    main_shop_scalers_pca: Dict[str, Optional[StandardScaler]],
    main_shop_imputers_pca: Dict[str, Optional[SimpleImputer]],
    main_shop_pca_attr_names: Dict[str, List[str]],
    main_scalers_long_format: Dict[str, StandardScaler],
    main_imputers_long_format: Dict[str, SimpleImputer],
    main_demo_pca_object_clogit: Optional[PCA],
    main_demo_pca_scaler_clogit: Optional[StandardScaler],
    main_demo_pca_imputer_clogit: Optional[SimpleImputer],
    main_demo_pca_input_names_clogit: Optional[List[str]],
    experiment_config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Выполняет Bootstrap-анализ для оценки стабильности признаков модели CLogit.

    Процесс заключается в многократном переобучении модели на случайных
    подвыборках (с возвращением) из исходного тренировочного набора. Это
    позволяет оценить, как часто каждый из признаков исходной модели
    оказывается значимым в новых условиях. "Стабильными" считаются признаки,
    которые остаются значимыми в большом проценте случаев.

    Ключевой момент: на каждой итерации для обработки bootstrap-выборки
    используются УЖЕ ОБУЧЕННЫЕ на полных данных трансформации (PCA, скейлеры).
    Вызывается только `transform`, но не `fit_transform`.

    Args:
        df_train_processed_boot (pd.DataFrame): Полностью обработанный тренировочный DataFrame.
        y_train_boot (pd.Series): Полная тренировочная целевая переменная.
        shop_specific_attrs_train_boot (Dict): Карта атрибутов по магазинам.
        pk_vars_dict_boot (Dict): Словарь с ценовыми индексами.
        all_shop_names_ordered_train_boot (List): Список всех альтернатив.
        base_shop_for_clogit_boot (str): Название базовой альтернативы.
        artifacts_for_fe_cols (Dict): Артефакты для получения имен колонок (PopAgg, QueueLevel).
        main_clogit_model (Union[...]): Основная модель, обученная на полных данных.
        main_shop_pca_objects (Dict): Обученные PCA-объекты для каждого магазина.
        main_shop_scalers_pca (Dict): Обученные скейлеры для PCA.
        main_shop_imputers_pca (Dict): Обученные импьютеры для PCA.
        main_shop_pca_attr_names (Dict): Имена атрибутов, пошедших в PCA.
        main_scalers_long_format (Dict): Обученные скейлеры для данных в long-формате.
        main_imputers_long_format (Dict): Обученные импьютеры для данных в long-формате.
        main_demo_pca_object_clogit (PCA, optional): Обученный PCA для демографии.
        main_demo_pca_scaler_clogit (StandardScaler, optional): Обученный скейлер для демо-PCA.
        main_demo_pca_imputer_clogit (SimpleImputer, optional): Обученный импьютер для демо-PCA.
        main_demo_pca_input_names_clogit (List, optional): Имена признаков для демо-PCA.
        experiment_config (Dict[str, Any]): Конфигурация эксперимента для получения параметров bootstrap.

    Returns:
        Dict[str, Any]: Словарь с результатами bootstrap, включая частоты встречаемости
                        каждого предиктора и список "стабильных" предикторов.
    """
    exp_name_log_prefix = experiment_config.get('experiment_name', 'CLogit_Bootstrap')
    print(f"  Bootstrap for {exp_name_log_prefix}: Starting...")

    # Извлечение параметров для bootstrap из конфигурации
    n_iterations = experiment_config.get('n_bootstrap_iterations_clogit', global_config.N_BOOTSTRAP_ITERATIONS)
    threshold_percent = experiment_config.get('bootstrap_threshold_clogit', global_config.BOOTSTRAP_THRESHOLD_PERCENT)
    alpha_l1_for_bootstrap = experiment_config.get('best_alpha_l1_clogit')
    apply_pca_to_demographics_clogit_boot = experiment_config.get("PCA_FOR_DEMOGRAPHICS_CLOGIT", False)

    if alpha_l1_for_bootstrap is None:
        print(f"  Bootstrap for {exp_name_log_prefix}: 'best_alpha_l1_clogit' not found. Using default 0.1.")
        alpha_l1_for_bootstrap = 0.1

    n_samples_wide_boot = len(df_train_processed_boot)
    if n_samples_wide_boot == 0:
        print(f"  Bootstrap for {exp_name_log_prefix}: Training data is empty. Skipping bootstrap.")
        return {"total_successful_runs": 0, "predictor_frequencies": {}, "stable_predictors": {}}

    predictor_selection_counts = Counter()
    total_successful_runs = 0
    clean_name_func = column_helper.clean_col_name
    shop_names_map_cfg = experiment_config.get('SHOP_NAMES_CONFIG', global_config.SHOP_NAMES_CONFIG)
    
    popagg_cols_names_boot = []
    if artifacts_for_fe_cols and artifacts_for_fe_cols.get(f'agg_cols_map_train_clogit'):
         popagg_cols_names_boot = list(artifacts_for_fe_cols.get(f'agg_cols_map_train_clogit', {}).values())
    
    queue_level_cols_names_boot = []
    if artifacts_for_fe_cols and artifacts_for_fe_cols.get(f'queue_level_cols_map_train_clogit'):
        queue_level_cols_names_boot = list(artifacts_for_fe_cols.get(f'queue_level_cols_map_train_clogit', {}).values())

    # Основной цикл Bootstrap
    for _ in tqdm(range(n_iterations), desc=f"CLogit Bootstrap ({exp_name_log_prefix})", leave=False):
        try:
            # 1. Создание bootstrap-выборки (случайный выбор с возвращением)
            bootstrap_indices = np.random.choice(n_samples_wide_boot, size=n_samples_wide_boot, replace=True)
            df_boot_sample_wide = df_train_processed_boot.iloc[bootstrap_indices].reset_index(drop=True)
            y_boot_sample_wide = y_train_boot.iloc[bootstrap_indices].reset_index(drop=True)

            if len(y_boot_sample_wide.unique()) < len(all_shop_names_ordered_train_boot):
                continue
            
            # 2. ПРИМЕНЕНИЕ (transform) уже обученных трансформаций к bootstrap-выборке
            # Вызываем `run_per_shop_pca` в режиме применения (fit_mode=False)
            pca_comps_boot_df, _, _, _, _ = pca_processor.run_per_shop_pca(
                df_full=df_boot_sample_wide, 
                shop_specific_attributes_map=shop_specific_attrs_train_boot,
                shop_names_config=shop_names_map_cfg,
                clean_name_func=clean_name_func,
                fit_mode=False, 
                existing_shop_pca_objects=main_shop_pca_objects,
                existing_shop_scalers=main_shop_scalers_pca,
                existing_shop_imputers=main_shop_imputers_pca,
                existing_shop_attribute_names=main_shop_pca_attr_names
            )
            if pca_comps_boot_df is None: pca_comps_boot_df = pd.DataFrame(index=df_boot_sample_wide.index)

            raw_encoded_demographics_boot_df = df_boot_sample_wide[[
                col for col in df_boot_sample_wide.columns if col.startswith("enc_ord_") or col.startswith("enc_ohe_")
            ]].copy()
            demographics_for_long_boot_df = pd.DataFrame(index=df_boot_sample_wide.index)
            if apply_pca_to_demographics_clogit_boot and main_demo_pca_object_clogit and main_demo_pca_input_names_clogit and not raw_encoded_demographics_boot_df.empty:
                raw_encoded_demographics_boot_df_aligned = raw_encoded_demographics_boot_df.reindex(columns=main_demo_pca_input_names_clogit, fill_value=0.0)
                pca_demo_comps_boot_clogit_df, _, _, _ = pca_processor.run_general_pca(
                    df_all_features=raw_encoded_demographics_boot_df_aligned, fit_mode=False,
                    pca_obj_ref=main_demo_pca_object_clogit, scaler_ref=main_demo_pca_scaler_clogit,
                    imputer_ref=main_demo_pca_imputer_clogit, component_prefix="PC_demo_clogit"
                )
                if pca_demo_comps_boot_clogit_df is not None:
                    demographics_for_long_boot_df = pca_demo_comps_boot_clogit_df
                else:
                    demographics_for_long_boot_df = raw_encoded_demographics_boot_df
            else:
                demographics_for_long_boot_df = raw_encoded_demographics_boot_df

            popagg_df_boot = df_boot_sample_wide[popagg_cols_names_boot].copy() if popagg_cols_names_boot and all(c in df_boot_sample_wide for c in popagg_cols_names_boot) else pd.DataFrame(index=df_boot_sample_wide.index)
            queue_df_boot = df_boot_sample_wide[queue_level_cols_names_boot].copy() if queue_level_cols_names_boot and all(c in df_boot_sample_wide for c in queue_level_cols_names_boot) else pd.DataFrame(index=df_boot_sample_wide.index)

            # Преобразуем bootstrap-выборку в long-формат, также в режиме применения
            _, y_long_boot, X_long_boot, _, _, _ = \
                conditional_logit.prepare_long_format_for_clogit(
                    df_wide_original_indexed=df_boot_sample_wide,
                    y_series_wide=y_boot_sample_wide,
                    all_pca_components_wide_df=pca_comps_boot_df,
                    all_popagg_wide_df=popagg_df_boot,
                    all_queue_level_wide_df=queue_df_boot,
                    pk_vars_dict_wide=pk_vars_dict_boot,
                    demographics_df_wide=demographics_for_long_boot_df,
                    all_shop_names_in_y_order=all_shop_names_ordered_train_boot,
                    base_shop_name_for_asc=base_shop_for_clogit_boot,
                    config_params=experiment_config,
                    fit_objects=False, 
                    scalers_ref_long_format=main_scalers_long_format,
                    imputers_ref_long_format=main_imputers_long_format,
                    clean_name_func=clean_name_func
                )

            if X_long_boot.empty or y_long_boot.empty:
                continue
            expected_cols_for_refit = main_clogit_model.model.exog_names 
            X_long_boot_reindexed = X_long_boot.reindex(columns=expected_cols_for_refit, fill_value=0)
            if X_long_boot_reindexed.isna().any().any(): X_long_boot_reindexed.fillna(0, inplace=True)

            try:
                # 3. Переобучение модели на bootstrap-выборке
                results_boot_iter, fit_ok_boot_iter, final_preds_boot_iter, _ = \
                    conditional_logit.fit_conditional_logit_l1(
                        y_long_boot, X_long_boot_reindexed, 
                        alpha_l1_val=alpha_l1_for_bootstrap, 
                        verbose=False
                    )
                
                # 4. Сбор статистики
                if fit_ok_boot_iter:
                    total_successful_runs += 1
                    for pred in final_preds_boot_iter: 
                        predictor_selection_counts[pred] += 1
            except PerfectSeparationError:
                continue
        except Exception:
            # Пропускаем итерацию, если возникла любая ошибка (например, PerfectSeparationError)
            continue 
    
    # 5. Формирование итогового отчета по результатам bootstrap
    bootstrap_summary: Dict[str, Any] = {
        "total_successful_runs": total_successful_runs,
        "n_bootstrap_iterations_config": n_iterations,
        "threshold_percent_config": threshold_percent,
        "alpha_l1_used": alpha_l1_for_bootstrap,
        "predictor_frequencies_percent": {},
        "stable_predictors_details": {}
    }
    if apply_pca_to_demographics_clogit_boot and experiment_config.get('target_explained_variance_demo_pca_clogit'):
        bootstrap_summary['target_variance_demo_pca_clogit_used'] = experiment_config['target_explained_variance_demo_pca_clogit']

    if total_successful_runs > 0:
        freq_percent = {p: (c / total_successful_runs) * 100 for p, c in predictor_selection_counts.items()}
        bootstrap_summary["predictor_frequencies_percent"] = freq_percent
        
        stable_preds_details: Dict[str, Dict[str, Any]] = {}
        main_model_params = main_clogit_model.params
        if isinstance(main_model_params, pd.DataFrame): 
            main_model_params = main_model_params.iloc[:,0]

        for p_stable, freq_val_percent in freq_percent.items():
            if freq_val_percent >= threshold_percent:
                stable_preds_details[p_stable] = {
                    "frequency_percent": round(freq_val_percent, 2),
                    "coefficient_in_main_model": round(main_model_params.get(p_stable, 0.0), 4)
                }
        bootstrap_summary["stable_predictors_details"] = dict(sorted(stable_preds_details.items(), key=lambda item: item[1]['frequency_percent'], reverse=True))
        
        print(f"  Bootstrap for {exp_name_log_prefix} completed. Successful runs: {total_successful_runs}/{n_iterations}")
    else:
        print(f"  Bootstrap for {exp_name_log_prefix}: No successful runs completed.")
        
    return bootstrap_summary


def run_mnlogit_bootstrap(
    df_train_processed_boot: pd.DataFrame, 
    y_train_boot: pd.Series,
    general_attribute_cols_train_boot: List[str], 
    demo_train_cols_boot: List[str], 
    main_general_pca_object: Optional[PCA],
    main_general_pca_scaler: Optional[StandardScaler],
    main_general_pca_imputer: Optional[SimpleImputer],
    main_general_model_demo_encoders: Optional[Dict[str, Dict[str, Any]]], 
    main_general_pca_input_feature_names: Optional[List[str]],
    artifacts_for_fe_cols: Dict[str, Any], 
    pk_vars_dict_wide_boot: Dict[str, float],
    base_category_boot: Optional[str],
    all_shop_names_ordered_train_boot: List[str],
    main_mnlogit_model_results: Union[L1MultinomialResultsWrapper, MultinomialResultsWrapper, MultinomialResults],
    experiment_config: Dict[str, Any]
) -> Dict[str, Any]:
    """Выполняет Bootstrap-анализ для оценки стабильности признаков модели MNLogit.

    Процесс аналогичен `run_clogit_bootstrap`, но использует пайплайн
    обработки данных, специфичный для MNLogit. На каждой итерации:
    1.  Создается bootstrap-выборка.
    2.  К ней применяются обученные трансформации: General PCA, Demo PCA (если есть),
        и финальное масштабирование перед моделью. Все в режиме `transform`.
    3.  Модель MNLogit переобучается на этой выборке.
    4.  Собирается статистика по предикторам, которые "выжили" (имеют
        не-нулевые коэффициенты).
    5.  Рассчитываются итоговые частоты и стабильность.

    Args:
        df_train_processed_boot (pd.DataFrame): Полный обработанный трейн-сет.
        y_train_boot (pd.Series): Полная целевая переменная для трейна.
        # ... (аргументы с данными) ...
        main_mnlogit_model_results (Union[...]): Основная модель, обученная на полных данных.
        main_general_pca_object (PCA, optional): Обученный общий PCA.
        main_scaler (StandardScaler): Обученный финальный скейлер.
        # ... (прочие артефакты основной модели) ...
        experiment_config (Dict[str, Any]): Конфигурация эксперимента.

    Returns:
        Dict[str, Any]: Словарь с результатами bootstrap, включая частоты и стабильность
                        предикторов.
    """
    exp_name_log_prefix = experiment_config.get('experiment_name', 'MNLogit_Bootstrap')
    print(f"  Bootstrap for {exp_name_log_prefix}: Starting...")

    n_iterations = experiment_config.get('n_bootstrap_iterations_mnlogit', global_config.N_BOOTSTRAP_ITERATIONS)
    threshold_percent = experiment_config.get('bootstrap_threshold_mnlogit', global_config.BOOTSTRAP_THRESHOLD_PERCENT)
    alpha_l1_for_bootstrap = experiment_config.get('best_alpha_l1_mnlogit') 
    if alpha_l1_for_bootstrap is None: alpha_l1_for_bootstrap = 0.1
        
    include_pk_bootstrap = experiment_config.get("INCLUDE_PRICE_INDEX_MNL", True)
    
    n_samples_wide_boot = len(df_train_processed_boot)
    if n_samples_wide_boot == 0:
        print(f"  Bootstrap for {exp_name_log_prefix}: Training data is empty. Skipping.")
        return {"total_successful_runs": 0, "predictor_frequencies_percent": {}, "stable_predictors_details": {}}

    predictor_selection_counts = Counter()
    total_successful_runs = 0

    main_scaler = artifacts_for_fe_cols.get('final_model_X_to_scale_scaler_mnl')
    scaler_feature_names = artifacts_for_fe_cols.get('feature_names_X_to_scale_scaler_was_fit_on_mnl')
    if not main_scaler or not scaler_feature_names:
        print(f"  ERROR in Bootstrap for {exp_name_log_prefix}: Main model scaler or its feature names not found. Skipping.")
        return {"total_successful_runs": 0, "predictor_frequencies_percent": {}, "stable_predictors_details": {}}

    main_model_predictors = main_mnlogit_model_results.model.exog_names
    
    apply_pca_to_demographics_boot = experiment_config.get("PCA_FOR_DEMOGRAPHICS_MNL", True)
    include_popagg_in_general_pca_boot = experiment_config.get("INCLUDE_POPBAGG_IN_GENERAL_PCA_MNL", False)
    include_queuelevel_in_general_pca_boot = experiment_config.get("INCLUDE_QUEUELEVEL_IN_GENERAL_PCA_MNL", False) and \
                                          experiment_config.get('INCLUDE_QUEUES_SEPARATELY', True)
    
    main_demo_pca_object = artifacts_for_fe_cols.get('demo_pca_object_mnl')
    main_demo_pca_scaler = artifacts_for_fe_cols.get('demo_pca_scaler_mnl')
    main_demo_pca_imputer = artifacts_for_fe_cols.get('demo_pca_imputer_mnl')
    main_demo_pca_input_names = artifacts_for_fe_cols.get('demo_pca_input_feature_names_mnl')

    popagg_cols_names_from_fe = list(artifacts_for_fe_cols.get(f'agg_cols_map_train_mnlogit', {}).values())
    queue_level_cols_names_from_fe = list(artifacts_for_fe_cols.get(f'queue_level_cols_map_train_mnlogit', {}).values())

    for _ in tqdm(range(n_iterations), desc=f"MNLogit Bootstrap ({exp_name_log_prefix})", leave=False):
        try:
            # 1. Создание bootstrap-выборки
            bootstrap_indices = np.random.choice(n_samples_wide_boot, size=n_samples_wide_boot, replace=True)
            df_boot_sample_wide = df_train_processed_boot.iloc[bootstrap_indices].reset_index(drop=True)
            y_boot_sample_wide = y_train_boot.iloc[bootstrap_indices].reset_index(drop=True)

            if len(y_boot_sample_wide.unique()) < len(all_shop_names_ordered_train_boot):
                continue
            
            # 2. ПРИМЕНЕНИЕ (transform) всех обученных трансформаций
            current_encoded_demo_cols_boot = [c for c in df_boot_sample_wide.columns if c.startswith("enc_ord_") or c.startswith("enc_ohe_")]
            demographics_features_boot_df = df_boot_sample_wide[current_encoded_demo_cols_boot].copy() if current_encoded_demo_cols_boot else pd.DataFrame(index=df_boot_sample_wide.index)
            pca_demo_comps_boot_df = pd.DataFrame(index=df_boot_sample_wide.index)
            if apply_pca_to_demographics_boot and not demographics_features_boot_df.empty and main_demo_pca_object and main_demo_pca_input_names:
                demographics_features_boot_df_reindexed = demographics_features_boot_df.reindex(columns=main_demo_pca_input_names, fill_value=0.0)
                pca_demo_comps_boot_df, _, _, _ = pca_processor.run_general_pca(
                    df_all_features=demographics_features_boot_df_reindexed, fit_mode=False,
                    pca_obj_ref=main_demo_pca_object, scaler_ref=main_demo_pca_scaler,
                    imputer_ref=main_demo_pca_imputer, component_prefix="PC_demo"
                )
                if pca_demo_comps_boot_df is None: pca_demo_comps_boot_df = pd.DataFrame(index=df_boot_sample_wide.index)
            elif not apply_pca_to_demographics_boot:
                pca_demo_comps_boot_df = demographics_features_boot_df

            general_pca_comps_boot_df = pd.DataFrame(index=df_boot_sample_wide.index)
            if main_general_pca_object and main_general_pca_input_feature_names:
                df_for_general_pca_input_boot = df_boot_sample_wide.reindex(columns=main_general_pca_input_feature_names, fill_value=0.0)
                if not df_for_general_pca_input_boot.empty:
                    general_pca_comps_boot_df, _, _, _ = pca_processor.run_general_pca(
                        df_all_features=df_for_general_pca_input_boot, fit_mode=False,
                        pca_obj_ref=main_general_pca_object, scaler_ref=main_general_pca_scaler,
                        imputer_ref=main_general_pca_imputer, component_prefix="PC_gen"
                    )
                if general_pca_comps_boot_df is None: general_pca_comps_boot_df = pd.DataFrame(index=df_boot_sample_wide.index)

            X_to_scale_boot_list = []
            if not general_pca_comps_boot_df.empty: X_to_scale_boot_list.append(general_pca_comps_boot_df)
            if not pca_demo_comps_boot_df.empty: X_to_scale_boot_list.append(pca_demo_comps_boot_df)
            if not include_popagg_in_general_pca_boot:
                current_popagg_cols_direct_boot = [c for c in popagg_cols_names_from_fe if c in df_boot_sample_wide.columns]
                if current_popagg_cols_direct_boot: X_to_scale_boot_list.append(df_boot_sample_wide[current_popagg_cols_direct_boot])
            if not include_queuelevel_in_general_pca_boot and experiment_config.get('INCLUDE_QUEUES_SEPARATELY', True):
                current_queue_cols_direct_boot = [c for c in queue_level_cols_names_from_fe if c in df_boot_sample_wide.columns]
                if current_queue_cols_direct_boot: X_to_scale_boot_list.append(df_boot_sample_wide[current_queue_cols_direct_boot])
            
            X_to_scale_boot_df = pd.concat(X_to_scale_boot_list, axis=1) if X_to_scale_boot_list else pd.DataFrame(index=df_boot_sample_wide.index)
            X_to_scale_boot_df = X_to_scale_boot_df.loc[:,~X_to_scale_boot_df.columns.duplicated()].copy()
            
            X_to_scale_boot_df_reindexed = X_to_scale_boot_df.reindex(columns=scaler_feature_names, fill_value=0.0)
            X_scaled_boot_df = pd.DataFrame(main_scaler.transform(X_to_scale_boot_df_reindexed), 
                                            index=X_to_scale_boot_df_reindexed.index, 
                                            columns=scaler_feature_names)
            
            final_X_parts = [X_scaled_boot_df]
            if include_pk_bootstrap and pk_vars_dict_wide_boot:
                pk_df_boot = pd.DataFrame(pk_vars_dict_wide_boot, index=df_boot_sample_wide.index)
                final_X_parts.append(pk_df_boot)
            
            X_unconst_boot = pd.concat(final_X_parts, axis=1)
            X_boot_with_const = sm.add_constant(X_unconst_boot, has_constant='add', prepend=True)
            X_boot_final = X_boot_with_const.reindex(columns=main_model_predictors, fill_value=0.0)

            y_cat_boot = pd.Categorical(y_boot_sample_wide, categories=all_shop_names_ordered_train_boot, ordered=False)
            if base_category_boot and base_category_boot in y_cat_boot.categories:
                new_order = [base_category_boot] + [c for c in y_cat_boot.categories if c != base_category_boot]
                y_cat_boot = y_cat_boot.reorder_categories(new_order, ordered=False)

            # 3. Переобучение модели MNLogit
            model_boot = sm.MNLogit(y_cat_boot, X_boot_final)
            results_boot_iter = model_boot.fit_regularized(method='l1', alpha=alpha_l1_for_bootstrap, disp=False)
            
            # 4. Сбор статистики по оставшимся предикторам
            params_boot = results_boot_iter.params
            survived_predictors = params_boot.index[params_boot.abs().sum(axis=1) > 1e-6].tolist()
            if 'const' in survived_predictors: survived_predictors.remove('const')

            total_successful_runs += 1
            for pred_name in survived_predictors:
                predictor_selection_counts[pred_name] += 1
        
        except Exception:
            continue
    
    # 5. Формирование итогового отчета по результатам bootstrap
    bootstrap_summary: Dict[str, Any] = {
        "total_successful_runs": total_successful_runs,
        "n_bootstrap_iterations_config": n_iterations,
        "threshold_percent_config": threshold_percent,
        "alpha_l1_used_for_bootstrap_fits": alpha_l1_for_bootstrap,
        "predictor_frequencies_percent": {},
        "stable_predictors_details": {}
    }

    if total_successful_runs > 0:
        freq_percent = {p: (c / total_successful_runs) * 100 for p, c in predictor_selection_counts.items()}
        bootstrap_summary["predictor_frequencies_percent"] = freq_percent
        
        stable_preds_details: Dict[str, Dict[str, Any]] = {}
        main_model_params_df = main_mnlogit_model_results.params 
        
        for p_stable, freq_val_p in freq_percent.items(): 
            if freq_val_p >= threshold_percent:
                avg_abs_coeff_main = 0.0
                if p_stable in main_model_params_df.index:
                    avg_abs_coeff_main = main_model_params_df.loc[p_stable].abs().mean()
                
                stable_preds_details[p_stable] = {
                    "frequency_percent": round(freq_val_p, 2),
                    "avg_abs_coefficient_in_main_model": round(avg_abs_coeff_main, 4)
                }
        bootstrap_summary["stable_predictors_details"] = dict(sorted(
            stable_preds_details.items(), key=lambda item: item[1]['frequency_percent'], reverse=True
        ))
        
        print(f"  Bootstrap for {exp_name_log_prefix} completed. Successful runs: {total_successful_runs}/{n_iterations}")
    else:
        print(f"  Bootstrap for {exp_name_log_prefix}: No successful runs completed.")
        
    return bootstrap_summary