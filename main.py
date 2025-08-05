import os
import json
from typing import List, Dict, Any, Optional
import argparse
from datetime import datetime

from app.core.training.pipelines import run_clogit_experiment, run_mnlogit_experiment, ModelArtifactManager, ExperimentResult
from app.core import config as global_config
from app.core.utils.serialization import NpEncoder
from app.core.db import database, models

from app.core.db.database import SessionLocal
from app.core.db import crud, schemas         
from sqlalchemy.orm import Session

STANDARD_EXPERIMENTS_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "standard_experiments_config.json")

def _parse_list_from_string_main(s: str, value_type: type = float) -> list:
    if not s: return []
    try: return [value_type(x.strip()) for x in s.split(',') if x.strip()]
    except ValueError: return []

def get_complete_config(user_provided_config: Dict[str, Any]) -> Dict[str, Any]:
    complete_config = {
        k: getattr(global_config, k) for k in dir(global_config) if not k.startswith("__") and k.isupper()
    }
    complete_config.update(user_provided_config)
            
    list_param_keys = [
        ("pca_variance_grid_clogit_str", "pca_variance_grid_clogit", global_config.PCA_VARIANCE_GRID_CLOGIT),
        ("alpha_l1_grid_clogit_str", "alpha_l1_grid_clogit", global_config.ALPHA_L1_GRID_CLOGIT),
        ("TARGET_VARIANCE_DEMO_PCA_CLOGIT_str", "TARGET_VARIANCE_DEMO_PCA_CLOGIT_GRID", global_config.TARGET_VARIANCE_DEMO_PCA_CLOGIT),
        ("pca_variance_grid_mnlogit_str", "pca_variance_grid_mnlogit", global_config.PCA_VARIANCE_GRID_MNLOGIT),
        ("alpha_l1_grid_mnlogit_str", "alpha_l1_grid_mnlogit", global_config.ALPHA_L1_GRID_MNLOGIT),
        ("TARGET_VARIANCE_DEMO_PCA_MNL_str", "TARGET_VARIANCE_DEMO_PCA_MNL_GRID", global_config.TARGET_VARIANCE_DEMO_PCA_MNL),
        ("SMALL_CATEGORIES_TO_MERGE_str", "SMALL_CATEGORIES_TO_MERGE", global_config.SMALL_CATEGORIES_TO_MERGE), # Парсим как строки
        ("TARGETS_TO_EXCLUDE_AFTER_MERGE_AND_FILTERING_str", "TARGETS_TO_EXCLUDE_AFTER_MERGE_AND_FILTERING", global_config.TARGETS_TO_EXCLUDE_AFTER_MERGE_AND_FILTERING), # Парсим как строки
        ("DEMO_COLS_ORDINAL_str", "DEMO_COLS_ORDINAL", global_config.DEMO_COLS_ORDINAL), 
        ("DEMO_COLS_OHE_str", "DEMO_COLS_OHE", global_config.DEMO_COLS_OHE), 
    ]

    for key_str, key_list_target, default_list_val in list_param_keys:
        if key_str in complete_config:
            str_val = complete_config.pop(key_str)
            value_type_for_list = float 
            if "CATEGORIES" in key_list_target.upper() or \
               "TARGETS" in key_list_target.upper() or \
               "COLS" in key_list_target.upper():
                value_type_for_list = str
            
            parsed_list = _parse_list_from_string_main(str_val, value_type=value_type_for_list)
            
            if not parsed_list and str_val.strip():
                print(f"Предупреждение: не удалось распарсить '{str_val}' для '{key_list_target}'. Используется значение по умолчанию.")
                complete_config[key_list_target] = default_list_val[:] if default_list_val is not None else []
            elif not parsed_list and not str_val.strip():
                 complete_config[key_list_target] = []
            else:
                complete_config[key_list_target] = parsed_list
        elif key_list_target not in complete_config:
            complete_config[key_list_target] = default_list_val[:] if default_list_val is not None else []

    if 'INCLUDE_QUEUES_IN_POPAGG' in complete_config:
        complete_config['INCLUDE_QUEUES_SEPARATELY'] = not complete_config['INCLUDE_QUEUES_IN_POPAGG']
    elif 'INCLUDE_QUEUES_SEPARATELY' not in complete_config:
        complete_config['INCLUDE_QUEUES_SEPARATELY'] = global_config.INCLUDE_QUEUES_SEPARATELY
        if 'INCLUDE_QUEUES_IN_POPAGG' not in complete_config:
             complete_config['INCLUDE_QUEUES_IN_POPAGG'] = not global_config.INCLUDE_QUEUES_SEPARATELY

    for mnl_key, mnl_default in [
        ("PCA_FOR_DEMOGRAPHICS_MNL", True), ("TARGET_VARIANCE_DEMO_PCA_MNL", 0.90),
        ("INCLUDE_POPBAGG_IN_GENERAL_PCA_MNL", False), ("INCLUDE_QUEUELEVEL_IN_GENERAL_PCA_MNL", False)
    ]:
        if mnl_key not in complete_config:
            complete_config[mnl_key] = getattr(global_config, mnl_key, mnl_default)

    if "experiment_name" not in complete_config or not complete_config.get("experiment_name"):
        prefix = complete_config.pop('experiment_name_prefix', 'Exp_MainPy_Batch')
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]
        complete_config['experiment_name'] = f"{prefix}_{timestamp}"
    return complete_config

def load_config_from_env() -> Optional[Dict[str, Any]]:
    custom_config_json_str = os.environ.get("CUSTOM_EXPERIMENT_CONFIG_JSON")
    if custom_config_json_str:
        try:
            print("Загрузка конфигурации из переменной окружения CUSTOM_EXPERIMENT_CONFIG_JSON")
            return json.loads(custom_config_json_str)
        except json.JSONDecodeError as e:
            print(f"Ошибка декодирования JSON из CUSTOM_EXPERIMENT_CONFIG_JSON: {e}. Запуск отменен для режима API.")
            return None 
    return {} 

def print_experiment_result(result: ExperimentResult):
    print(f"\n--- Результаты эксперимента: {result.experiment_name} ---")
    print(f"  Лучшие гиперпараметры: {result.best_hyperparameters}")
    print(f"  Лучшее значение метрики ({result.metric_optimized}): {result.best_metric_value:.4f}")
    print(f"  Путь к артефактам: {result.model_artifacts_path}")
    metrics_train = result.metrics_train or {}
    metrics_val = result.metrics_validation or {}
    train_acc = metrics_train.get('accuracy')
    train_f1 = metrics_train.get('f1_macro')
    val_acc = metrics_val.get('accuracy')
    val_f1 = metrics_val.get('f1_macro')
    print(f"  Метрики на трейне (Accuracy): {train_acc:.4f}" if isinstance(train_acc, (int, float)) else str(train_acc))
    print(f"  Метрики на трейне (F1-Macro): {train_f1:.4f}" if isinstance(train_f1, (int, float)) else str(train_f1))
    print(f"  Метрики на валидации (Accuracy): {val_acc:.4f}" if isinstance(val_acc, (int, float)) else str(val_acc))
    print(f"  Метрики на валидации (F1-Macro): {val_f1:.4f}" if isinstance(val_f1, (int, float)) else str(val_f1))
    print("---------------------------------------------------\n")


def load_standard_experiments(config_path: str) -> List[Dict[str, Any]]:
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            standard_experiments = json.load(f)
        if not isinstance(standard_experiments, list):
            print(f"Ошибка: {config_path} должен содержать список экспериментов.")
            return []
        for exp_data in standard_experiments:
            if not isinstance(exp_data, dict) or "type" not in exp_data or "specific_params" not in exp_data:
                print(f"Ошибка: некорректная структура эксперимента в {config_path}: {exp_data}")
                return []
            if not isinstance(exp_data["specific_params"], dict):
                print(f"Ошибка: 'specific_params' должен быть словарем в {config_path}: {exp_data}")
                return []
        return standard_experiments
    except FileNotFoundError:
        print(f"Ошибка: Файл конфигурации стандартных экспериментов не найден: {config_path}")
        return []
    except json.JSONDecodeError as e:
        print(f"Ошибка декодирования JSON из {config_path}: {e}")
        return []

if __name__ == "__main__":

    try:
        print("Проверка и создание таблиц БД из main.py (если необходимо)...")
        models.Base.metadata.create_all(bind=database.engine)
        print("Проверка БД завершена.")
    except Exception as e_db_create:
        print(f"Ошибка при инициализации БД из main.py: {e_db_create}")

    parser = argparse.ArgumentParser(description="Запуск экспериментов по моделированию спроса.")
    parser.add_argument(
        "--mode", type=str, default="batch", choices=["batch", "api_single"],
        help="Режим запуска: 'batch' для стандартных экспериментов, 'api_single' для конфигурации из API."
    )
    parser.add_argument(
        "--config_file", type=str, default=STANDARD_EXPERIMENTS_CONFIG_PATH,
        help="Путь к JSON файлу с конфигурациями стандартных экспериментов (для режима batch)."
    )
    args = parser.parse_args()

    artifact_manager = ModelArtifactManager(base_path=global_config.MODEL_ARTIFACTS_DIR)
    default_train_file = global_config.TRAIN_DATA_FILEPATH
    default_val_file = global_config.VAL_DATA_FILEPATH
    all_experiments_results_objects: List[ExperimentResult] = []
    
    experiments_to_run_definitions = []
    run_mode = args.mode
    env_config_payload = load_config_from_env()
    
    experiment_db_id_from_env_str = os.environ.get("EXPERIMENT_DB_ID")
    api_run_db_id: Optional[int] = None
    if experiment_db_id_from_env_str:
        try: api_run_db_id = int(experiment_db_id_from_env_str)
        except ValueError: print(f"Предупреждение: Не удалось преобразовать EXPERIMENT_DB_ID '{experiment_db_id_from_env_str}' в число.")

    if env_config_payload is None: 
        print("Критическая ошибка: не удалось декодировать конфигурацию из переменной окружения. Выход.")
        if api_run_db_id:
            db_main_session = SessionLocal()
            try: crud.update_experiment_status(db_main_session, api_run_db_id, status="failed_config_decode")
            finally: db_main_session.close()
        exit(1)
    
    if env_config_payload and "single_experiment_config" in env_config_payload:
        if run_mode == "batch":
            print("Предупреждение: Обнаружена конфигурация из API, но режим 'batch'. Запуск одиночного эксперимента из API.")
        run_mode = "api_single"

        print("Режим API: Запуск одиночного эксперимента.")
        single_exp_payload = env_config_payload["single_experiment_config"]
        # Конфигурация из API (single_exp_payload["config"]) уже должна быть полной,
        # собранной в app.py. get_complete_config здесь для финальной обработки _str списков.
        final_single_exp_config = get_complete_config(single_exp_payload["config"])
        
        experiments_to_run_definitions.append({
            "type": single_exp_payload["type"], 
            "config": final_single_exp_config,
            "db_id": api_run_db_id 
        })
    elif run_mode == "api_single" and not api_run_db_id: # Если режим api_single, но ID не пришел
        print("Ошибка: Режим 'api_single' выбран, но EXPERIMENT_DB_ID из переменной окружения не найден/невалиден. Выход.")
        exit(1)
    elif run_mode == "api_single" and not env_config_payload.get("single_experiment_config"):
        print("Ошибка: Режим 'api_single' и EXPERIMENT_DB_ID есть, но 'single_experiment_config' отсутствует в payload. Выход.")
        if api_run_db_id:
            db_main_session = SessionLocal()
            try: crud.update_experiment_status(db_main_session, api_run_db_id, status="failed_missing_config_payload")
            finally: db_main_session.close()
        exit(1)
    else: # run_mode == "batch"
        print(f"Режим Batch: Загрузка стандартных экспериментов из {args.config_file}.")
        
        base_params_for_batch_processing = {} # Пустой, т.к. get_complete_config начнет с global_config
        if env_config_payload: # Если API передал общие переопределения для batch (маловероятно)
            base_params_for_batch_processing.update(env_config_payload)
        
        processed_base_for_batch = get_complete_config(base_params_for_batch_processing)
        
        standard_experiments_definitions = load_standard_experiments(args.config_file)
        
        if not standard_experiments_definitions:
            print("Не удалось загрузить определения стандартных экспериментов. Пакетный запуск невозможен.")
        else:
            for std_exp_def in standard_experiments_definitions:
                exp_type = std_exp_def["type"]
                specific_params = std_exp_def["specific_params"]
                
                final_std_exp_config = processed_base_for_batch.copy()
                final_std_exp_config.update(specific_params)
                final_std_exp_config = get_complete_config(final_std_exp_config) 
                
                experiments_to_run_definitions.append({"type": exp_type, "config": final_std_exp_config, "db_id": None})

    if not experiments_to_run_definitions:
        print("Нет экспериментов для запуска.")
    else:
        for i, exp_run_def in enumerate(experiments_to_run_definitions):
            exp_type = exp_run_def["type"]
            final_exp_config = exp_run_def["config"]
            db_id_for_run = exp_run_def.get("db_id")

            # Устанавливаем уникальное имя эксперимента, если оно не задано явно (важно для пакетного режима)
            if not final_exp_config.get("experiment_name") or \
               (run_mode == "batch" and "_StdCfg" not in final_exp_config.get("experiment_name","")):
                prefix = final_exp_config.pop('experiment_name_prefix', f'BatchExp_{exp_type}')
                timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]
                final_exp_config['experiment_name'] = f"{prefix}_{timestamp}"


            print(f"\n>>> ЗАПУСК ЭКСПЕРИМЕНТА {i+1}/{len(experiments_to_run_definitions)}: "
                  f"{final_exp_config.get('experiment_name')} (Тип: {exp_type.upper()}) (DB ID: {db_id_for_run if db_id_for_run else 'N/A (batch)'})")
            
            final_exp_config["train_file"] = default_train_file
            final_exp_config["val_file"] = default_val_file

            db_session_for_this_run: Optional[Session] = None
            # Если это пакетный запуск, создаем запись в БД ПЕРЕД запуском
            if run_mode == "batch" and db_id_for_run is None:
                db_session_for_this_run = SessionLocal()
                try:
                    batch_exp_schema = schemas.ExperimentCreate(
                        name=final_exp_config["experiment_name"],
                        type=exp_type,
                        status="pending", # Статус будет обновлен пайплайном
                        config_json=json.dumps(final_exp_config, cls=NpEncoder, sort_keys=True, indent=2, ensure_ascii=False)
                    )
                    db_created_experiment = crud.create_experiment(db=db_session_for_this_run, experiment=batch_exp_schema)
                    db_id_for_run = db_created_experiment.id
                    print(f"  Создана запись в БД для пакетного эксперимента, ID: {db_id_for_run}")
                except Exception as e_create_batch_db:
                    print(f"  Ошибка создания записи в БД для пакетного эксперимента {final_exp_config.get('experiment_name')}: {e_create_batch_db}")
                    if db_session_for_this_run: db_session_for_this_run.close()
                    db_session_for_this_run = None 
                    db_id_for_run = None 
            elif run_mode == "api_single" and db_id_for_run is not None:
                db_session_for_this_run = SessionLocal() # Сессия для передачи в пайплайн

            result_obj: Optional[ExperimentResult] = None
            try:
                if exp_type == "clogit":
                    result_obj = run_clogit_experiment(
                        train_file_path=default_train_file, val_file_path=default_val_file,
                        experiment_config=final_exp_config, artifact_manager=artifact_manager,
                        db=db_session_for_this_run, experiment_db_id=db_id_for_run
                    )
                elif exp_type == "mnlogit":
                    result_obj = run_mnlogit_experiment(
                        train_file_path=default_train_file, val_file_path=default_val_file,
                        experiment_config=final_exp_config, artifact_manager=artifact_manager,
                        db=db_session_for_this_run, experiment_db_id=db_id_for_run
                    )
                else:
                    print(f"Неизвестный тип эксперимента: {exp_type}")
                    if db_session_for_this_run and db_id_for_run:
                         crud.update_experiment_status(db_session_for_this_run, db_id_for_run, status="error_unknown_type")
                    continue
                
                if result_obj:
                    all_experiments_results_objects.append(result_obj)
                    print_experiment_result(result_obj)
            
            except Exception as e_run:
                print(f"Критическая ошибка во время выполнения пайплайна для {final_exp_config.get('experiment_name')}: {e_run}")
                import traceback
                traceback.print_exc()
                if db_session_for_this_run and db_id_for_run:
                    crud.update_experiment_status(db_session_for_this_run, db_id_for_run, status="pipeline_error")
            finally:
                if db_session_for_this_run:
                    db_session_for_this_run.close()

    if all_experiments_results_objects:
        print("\nВСЕ ЭКСПЕРИМЕНТЫ ЗАВЕРШЕНЫ.")
        overall_summary_path = os.path.join(artifact_manager.base_path, "all_experiments_summary.json")
        try:
            results_to_save = [res.__dict__ for res in all_experiments_results_objects]
            for res_dict in results_to_save: res_dict.pop('final_model_object', None)
            with open(overall_summary_path, 'w', encoding='utf-8') as f:
                json.dump(results_to_save, f, ensure_ascii=False, indent=4, cls=NpEncoder)
            print(f"\nОбщий отчет по всем экспериментам (также) сохранен в: {overall_summary_path}")
        except Exception as e: print(f"Ошибка при сохранении общего файлового отчета: {e}")
    else:
        print("Не было запущено ни одного эксперимента или все завершились с ошибкой до сохранения результатов.")