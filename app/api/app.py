from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
import subprocess
import os
import json
from typing import List, Optional, Dict, Any
from datetime import datetime

from app.core import config as global_config
from app.core.utils.serialization import NpEncoder
from app.core.db import database, models, crud, schemas 
from app.core.db.database import SessionLocal, engine

models.Base.metadata.create_all(bind=database.engine)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT_PATH = os.path.join(PROJECT_ROOT, "main.py")
OUTPUT_FILE_LEGACY = os.path.join(PROJECT_ROOT, "model_artifacts", "all_experiments_summary.json")
TEMPLATES_DIR = os.path.join(PROJECT_ROOT, "templates")

def to_json_filter_ensure_ascii_false(value, **kwargs):
    return json.dumps(value, ensure_ascii=False, **kwargs)

templates = Jinja2Templates(directory=TEMPLATES_DIR)
templates.env.globals['zip'] = zip
templates.env.globals['isinstance'] = isinstance
templates.env.globals['len'] = len
templates.env.filters['tojson_utf8'] = to_json_filter_ensure_ascii_false
# templates.env.filters['tojson'] = json.dumps

app = FastAPI()

# --- Вспомогательные функции ---
def get_default_editable_config() -> Dict[str, Any]:
    defaults = {
        "experiment_name_prefix": "UserExperiment",
        "USE_LOG_TRANSFORM_FOR_POPBAGG": global_config.USE_LOG_TRANSFORM_FOR_POPBAGG,
        "LOG_ADDITION_CONSTANT_FOR_POPBAGG": global_config.LOG_ADDITION_CONSTANT_FOR_POPBAGG,
        "INCLUDE_QUEUES_IN_POPAGG": global_config.INCLUDE_QUEUES_IN_POPAGG,
        "INCLUDE_PRICE_INDEX_CLOGIT": False, 
        "INCLUDE_PRICE_INDEX_MNL": False,    
        "PCA_FOR_DEMOGRAPHICS_MNL": True, 
        "INCLUDE_POPBAGG_IN_GENERAL_PCA_MNL": False,
        "INCLUDE_QUEUELEVEL_IN_GENERAL_PCA_MNL": False,
        "PCA_FOR_DEMOGRAPHICS_CLOGIT": global_config.PCA_FOR_DEMOGRAPHICS_CLOGIT, # Новый флаг для CLogit
        "PCA_FOR_DEMOGRAPHICS_MNL": global_config.PCA_FOR_DEMOGRAPHICS_MNL,
        "TARGET_VARIANCE_DEMO_PCA_CLOGIT_str": ", ".join(map(str, global_config.TARGET_VARIANCE_DEMO_PCA_CLOGIT)),
        "TARGET_VARIANCE_DEMO_PCA_MNL_str": ", ".join(map(str, global_config.TARGET_VARIANCE_DEMO_PCA_MNL)),
        "pca_variance_grid_clogit_str": ", ".join(map(str, global_config.PCA_VARIANCE_GRID_CLOGIT)),
        "alpha_l1_grid_clogit_str": ", ".join(map(str, global_config.ALPHA_L1_GRID_CLOGIT)),
        "metric_to_optimize_clogit": global_config.METRIC_TO_OPTIMIZE_CLOGIT,
        "pca_variance_grid_mnlogit_str": ", ".join(map(str, global_config.PCA_VARIANCE_GRID_MNLOGIT)),
        "alpha_l1_grid_mnlogit_str": ", ".join(map(str, global_config.ALPHA_L1_GRID_MNLOGIT)),
        "metric_to_optimize_mnlogit": global_config.METRIC_TO_OPTIMIZE_MNLOGIT,
        "run_bootstrap_clogit": False,
        "n_bootstrap_iterations_clogit": global_config.N_BOOTSTRAP_ITERATIONS,
        "bootstrap_threshold_clogit": global_config.BOOTSTRAP_THRESHOLD_PERCENT,
        "run_bootstrap_mnlogit": False,
        "n_bootstrap_iterations_mnlogit": global_config.N_BOOTSTRAP_ITERATIONS,
        "bootstrap_threshold_mnlogit": global_config.BOOTSTRAP_THRESHOLD_PERCENT,
        "enable_feature_selection_mnlogit": False,
        "p_value_threshold_mnlogit": global_config.P_VALUE_THRESHOLD_MNLOGIT_FS,
        "BASE_SHOP_FOR_CLOGIT_DISPLAY_NAME": global_config.BASE_SHOP,
        "PREFERRED_BASE_CATEGORY_MNL_DISPLAY_NAME": global_config.PREFERRED_BASE_CATEGORY_MNL_DISPLAY_NAME,
        "INCLUDE_POPBAGG_IN_GENERAL_PCA_MNL": False,
        "INCLUDE_QUEUELEVEL_IN_GENERAL_PCA_MNL": False, # Явно задаем, т.к. в config.py может не быть
    }
    return defaults

def _parse_list_from_string(s: str, value_type: type = float) -> list:
    if not s: return []
    try: return [value_type(x.strip()) for x in s.split(',') if x.strip()]
    except ValueError: return []
        
def get_class_labels(metrics_data_dict: Optional[Dict]):
    class_labels = []
    if metrics_data_dict and metrics_data_dict.get('classification_report_dict'):
        report_dict = metrics_data_dict['classification_report_dict']
        if isinstance(report_dict, dict): # Добавлена проверка
            class_labels = [k for k in report_dict.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
    return class_labels

# --- API Эндпоинты ---
@app.get("/api/config/defaults", response_model=Dict[str, Any], summary="Получить редактируемые параметры конфигурации по умолчанию")
async def get_configuration_defaults_api():
    return get_default_editable_config()

@app.post("/api/experiments/run_new", response_model=schemas.Experiment, summary="Запустить новый анализ данных с пользовательской конфигурацией")
async def run_new_analysis_with_config_api(
    payload: schemas.ExperimentRunPayload, 
    db: Session = Depends(database.get_db)
):
    print("API POST /api/experiments/run_new received.")
    user_config_editable_part = payload.config.model_dump(exclude_unset=True)
    print(f"DEBUG APP.PY API RUN: user_config_editable_part = {user_config_editable_part}") 
    
    final_complete_config = {
        k: getattr(global_config, k) for k in dir(global_config) if not k.startswith("__") and k.isupper()
    }
    final_complete_config.update(user_config_editable_part)

    list_param_keys_from_form = { 
        "pca_variance_grid_clogit_str": "pca_variance_grid_clogit",
        "TARGET_VARIANCE_DEMO_PCA_CLOGIT_str": "TARGET_VARIANCE_DEMO_PCA_CLOGIT",
        "alpha_l1_grid_clogit_str": "alpha_l1_grid_clogit",
        "pca_variance_grid_mnlogit_str": "pca_variance_grid_mnlogit",
        "alpha_l1_grid_mnlogit_str": "alpha_l1_grid_mnlogit",
        "TARGET_VARIANCE_DEMO_PCA_MNL_str": "TARGET_VARIANCE_DEMO_PCA_MNL"
    }
    for key_str, key_list_target in list_param_keys_from_form.items():
        if key_str in final_complete_config:
            str_value = final_complete_config.pop(key_str)
            parsed_list = _parse_list_from_string(str_value, float)
            if parsed_list:
                final_complete_config[key_list_target] = parsed_list
            elif str_value.strip(): # Если строка была непустой, но парсинг не удался
                print(f"Предупреждение: не удалось распарсить '{str_value}' для '{key_list_target}'. Используется значение по умолчанию из global_config.")
                final_complete_config[key_list_target] = getattr(global_config, key_list_target.upper(), [])
            else: # Строка была пустой, пользователь хотел пустой список
                final_complete_config[key_list_target] = []
        elif key_list_target not in final_complete_config:
             final_complete_config[key_list_target] = getattr(global_config, key_list_target.upper(), [])

    if 'INCLUDE_QUEUES_IN_POPAGG' in final_complete_config:
        final_complete_config['INCLUDE_QUEUES_SEPARATELY'] = not final_complete_config['INCLUDE_QUEUES_IN_POPAGG']
    else: 
        final_complete_config['INCLUDE_QUEUES_IN_POPAGG'] = global_config.INCLUDE_QUEUES_IN_POPAGG
        final_complete_config['INCLUDE_QUEUES_SEPARATELY'] = global_config.INCLUDE_QUEUES_SEPARATELY

    experiment_name = final_complete_config.get("experiment_name", f"ApiExp_{datetime.now().strftime('%Y%m%d%H%M%S%f')[:-3]}")
    final_complete_config["experiment_name"] = experiment_name
    
    print(f"DEBUG APP.PY API RUN: final_complete_config BEFORE DUMPS = {final_complete_config}")
    experiment_create_schema = schemas.ExperimentCreate(
        name=experiment_name,
        type=payload.type,
        status="pending",
        config_json=json.dumps(final_complete_config, cls=NpEncoder, sort_keys=True, indent=2, ensure_ascii=False)
    )
    db_experiment = crud.create_experiment(db=db, experiment=experiment_create_schema)
    
    env = os.environ.copy()
    env["CUSTOM_EXPERIMENT_CONFIG_JSON"] = json.dumps(
        {"single_experiment_config": {
            "type": payload.type,
            "config": final_complete_config 
            }
        }, cls=NpEncoder
    )
    env["EXPERIMENT_DB_ID"] = str(db_experiment.id)

    print(f"Запуск main.py для эксперимента ID: {db_experiment.id}, Имя: {experiment_name}")
    try:
        subprocess.Popen(
            ["python", SCRIPT_PATH, "--mode", "api_single"], 
            cwd=PROJECT_ROOT, env=env
        )
        crud.update_experiment_status(db, db_experiment.id, status="running")
    except Exception as e:
        print(f"Критическая ошибка при запуске subprocess.Popen для эксперимента ID {db_experiment.id}: {e}")
        crud.update_experiment_status(db, db_experiment.id, status="failed_to_start")
        raise HTTPException(status_code=500, detail=f"Не удалось запустить дочерний процесс анализа: {str(e)}")
    return db_experiment

@app.post("/analyze_data", summary="Запустить анализ данных (стандартный, пакетный режим)")
async def run_analysis_legacy(db: Session = Depends(database.get_db)):
    print("Legacy POST request /analyze_data is being processed (batch mode)!")
    try:
        env = os.environ.copy()
        if "CUSTOM_EXPERIMENT_CONFIG_JSON" in env: del env["CUSTOM_EXPERIMENT_CONFIG_JSON"]
        if "EXPERIMENT_DB_ID" in env: del env["EXPERIMENT_DB_ID"]
        subprocess.Popen(
            ["python", SCRIPT_PATH, "--mode", "batch"], 
            cwd=PROJECT_ROOT, env=env
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": "Failed to start batch analysis", "details": str(e)}
        )
    return {"status": "success", "message": "Стандартный пакетный анализ запущен в фоновом режиме."}

@app.get("/api/experiments", response_model=List[schemas.Experiment], summary="Получить список всех экспериментов из БД")
def get_all_experiments_api(skip: int = 0, limit: int = 100, db: Session = Depends(database.get_db)):
    experiments = crud.get_experiments(db, skip=skip, limit=limit)
    return experiments

@app.get("/api/experiments/{experiment_id}", response_model=schemas.Experiment, summary="Получить детали эксперимента по ID из БД")
def get_single_experiment_api(experiment_id: int, db: Session = Depends(database.get_db)):
    db_experiment = crud.get_experiment(db, experiment_id=experiment_id)
    if db_experiment is None:
        raise HTTPException(status_code=404, detail="Эксперимент не найден")
    return db_experiment

# --- HTML Маршруты ---
@app.get("/", response_class=HTMLResponse, name="main_page_html")
async def main_page_html_route(request: Request, db: Session = Depends(database.get_db)):
    db_experiments = crud.get_experiments(db, limit=10) 
    experiments_for_template = []
    for exp_model in db_experiments:
        exp_dict = schemas.Experiment.from_orm(exp_model).model_dump(exclude_none=True)
        if exp_model.run_details:
            exp_dict['best_metric_value_display'] = exp_model.run_details.best_metric_value
        else:
             exp_dict['best_metric_value_display'] = "N/A"
        experiments_for_template.append(exp_dict)

    return templates.TemplateResponse("index.html", {
        "request": request,
        "experiments_list": experiments_for_template, 
        "active_page": "main"
    })

@app.get("/configure", response_class=HTMLResponse, name="configure_experiment_page_html")
async def configure_experiment_page_html_route(request: Request, db: Session = Depends(database.get_db)):
    default_config = get_default_editable_config()
    shop_display_names = list(global_config.SHOP_NAMES_CONFIG.values())
    
    db_experiments = crud.get_experiments(db, limit=20) # Для сайдбара
    experiment_map_for_sidebar_db = {exp.id: {"id": exp.id, "name": exp.name} for exp in db_experiments}


    return templates.TemplateResponse("configure_experiment.html", {
        "request": request,
        "default_config": default_config,
        "available_shops": shop_display_names,
        "available_metrics": ["accuracy", "f1_macro"],
        "all_experiments_map_db": experiment_map_for_sidebar_db, # Для сайдбара в layout
        "active_page": "configure"
    })

@app.get("/experiments_history", response_class=HTMLResponse, name="experiments_history_page")
async def experiments_history_page_html(request: Request, db: Session = Depends(database.get_db)):
    db_experiments = crud.get_experiments(db, limit=100) 
    experiments_history_list = []
    for exp_model in db_experiments:
        exp_data = schemas.Experiment.from_orm(exp_model).model_dump(exclude_none=True)
        if exp_model.run_details:
            exp_data['run_details_summary'] = { # Для краткого отображения в таблице
                'metric_optimized': exp_model.run_details.metric_optimized,
                'best_metric_value': exp_model.run_details.best_metric_value
            }
        else:
            exp_data['run_details_summary'] = {'metric_optimized': 'N/A', 'best_metric_value': 'N/A'}
        experiments_history_list.append(exp_data)
        
    experiment_map_for_sidebar_db = {exp['id']: exp for exp in experiments_history_list}


    return templates.TemplateResponse("history.html", {
        "request": request,
        "experiments_history_list": experiments_history_list,
        "all_experiments_map_db": experiment_map_for_sidebar_db, 
        "active_page": "history"
    })

@app.get("/results_db/{experiment_db_id}", response_class=HTMLResponse, name="results_db_page_single")
async def results_db_page_single_html(request: Request, experiment_db_id: int, db: Session = Depends(database.get_db)):
    db_experiment_model = crud.get_experiment(db, experiment_id=experiment_db_id)
    if not db_experiment_model:
        raise HTTPException(status_code=404, detail=f"Эксперимент с ID {experiment_db_id} не найден.")
    
    experiment_data_for_template = schemas.Experiment.from_orm(db_experiment_model).model_dump(exclude_none=True)
    parsed_config_full = None

    if experiment_data_for_template.get('config_json'):
        try:
            parsed_config_full = json.loads(experiment_data_for_template['config_json'])
        except:
            experiment_data_for_template['config_parsed'] = {"error": "Не удалось распарсить JSON конфигурации"}

    if parsed_config_full:
        experiment_type_from_db = db_experiment_model.type # 'clogit' или 'mnlogit'
        relevant_config_for_display = {}

        # Общие параметры, которые всегда показываем
        always_show_keys = [
            'experiment_name', 'train_file', 'val_file', 'TARGET_COLUMN_NEW',
            'USE_LOG_TRANSFORM_FOR_POPBAGG', 'LOG_ADDITION_CONSTANT_FOR_POPBAGG',
            'INCLUDE_QUEUES_IN_POPAGG', 'INCLUDE_QUEUES_SEPARATELY',
            # Добавьте другие общие ключи, если есть
        ]
        for key in always_show_keys:
            if key in parsed_config_full:
                relevant_config_for_display[key] = parsed_config_full[key]

        if experiment_type_from_db == 'clogit':
            clogit_specific_keys = [
                'pca_variance_grid_clogit', 'alpha_l1_grid_clogit', 'metric_to_optimize_clogit',
                'run_bootstrap_clogit', 'n_bootstrap_iterations_clogit', 'bootstrap_threshold_clogit',
                'BASE_SHOP_FOR_CLOGIT_DISPLAY_NAME', 'INCLUDE_PRICE_INDEX_CLOGIT',
                # Добавьте другие специфичные для CLogit ключи
            ]
            for key in clogit_specific_keys:
                if key in parsed_config_full:
                    relevant_config_for_display[key] = parsed_config_full[key]
        elif experiment_type_from_db == 'mnlogit':
            mnlogit_specific_keys = [
                'pca_variance_grid_mnlogit', 'alpha_l1_grid_mnlogit', 'metric_to_optimize_mnlogit',
                'run_bootstrap_mnlogit', 'n_bootstrap_iterations_mnlogit', 'bootstrap_threshold_mnlogit',
                'PCA_FOR_DEMOGRAPHICS_MNL', 'TARGET_VARIANCE_DEMO_PCA_MNL',
                'INCLUDE_POPBAGG_IN_GENERAL_PCA_MNL', 'INCLUDE_QUEUELEVEL_IN_GENERAL_PCA_MNL',
                'enable_feature_selection_mnlogit', 'p_value_threshold_mnlogit',
                'PREFERRED_BASE_CATEGORY_MNL_DISPLAY_NAME', 'INCLUDE_PRICE_INDEX_MNL',
                # Добавьте другие специфичные для MNLogit ключи
            ]
            for key in mnlogit_specific_keys:
                if key in parsed_config_full:
                    relevant_config_for_display[key] = parsed_config_full[key]
        
        # Если не удалось определить тип или нужна вся конфигурация как fallback
        if not relevant_config_for_display and parsed_config_full:
            experiment_data_for_template['config_parsed'] = parsed_config_full
        elif relevant_config_for_display:
            experiment_data_for_template['config_parsed'] = relevant_config_for_display
        elif 'config_parsed' not in experiment_data_for_template: # Если relevant пуст и не было ошибки парсинга
            experiment_data_for_template['config_parsed'] = {"info": "Конфигурация не содержит релевантных ключей для отображения или пуста."}


    run_details_parsed_for_template = {} # Начинаем с пустого словаря
    class_labels_train, class_labels_val = [], []

    if db_experiment_model.run_details:
        run_details_model = db_experiment_model.run_details
        
        # Копируем все не-JSON поля напрямую
        run_details_parsed_for_template['id'] = run_details_model.id
        run_details_parsed_for_template['experiment_id'] = run_details_model.experiment_id
        run_details_parsed_for_template['best_metric_value'] = run_details_model.best_metric_value
        run_details_parsed_for_template['metric_optimized'] = run_details_model.metric_optimized
        run_details_parsed_for_template['completed_at'] = run_details_model.completed_at
        run_details_parsed_for_template['final_model_summary_html'] = run_details_model.final_model_summary_html
        
        # Распарсиваем JSON поля
        json_fields_to_parse = {
            'best_hyperparameters_json': 'best_hyperparameters',
            'metrics_train_json': 'metrics_train',
            'metrics_validation_json': 'metrics_validation',
            'bootstrap_results_json': 'bootstrap_results',
            'final_model_predictors_json': 'final_model_predictors'
        }
        
        for db_key, template_key in json_fields_to_parse.items():
            json_str_val = getattr(run_details_model, db_key, None)
            print(f"DEBUG APP.PY ({experiment_db_id}): Raw value for {db_key} from DB: '{json_str_val}' (type: {type(json_str_val)})")
            if json_str_val and isinstance(json_str_val, str):
                try: 
                    parsed_value = json.loads(json_str_val)
                    run_details_parsed_for_template[template_key] = parsed_value
                    print(f"DEBUG APP.PY ({experiment_db_id}): Parsed value for {template_key}: {parsed_value} (type: {type(parsed_value)})")
                except json.JSONDecodeError as e_json_load: 
                    run_details_parsed_for_template[template_key] = {"error": f"Не удалось распарсить JSON для {template_key}"}
                    print(f"ERROR APP.PY ({experiment_db_id}): JSONDecodeError for {template_key} (DB key: {db_key}): {e_json_load}. DB value: '{json_str_val}'")
            else: # Если поле None в БД или не строка (маловероятно)
                run_details_parsed_for_template[template_key] = None 

        print(f"--- DEBUG results_db_page_single_html ---")
        print(f"Value of run_details_parsed_for_template.get('metrics_train'): {run_details_parsed_for_template.get('metrics_train')}")
        print(f"Type of run_details_parsed_for_template.get('metrics_train'): {type(run_details_parsed_for_template.get('metrics_train'))}")

        class_labels_train = get_class_labels(run_details_parsed_for_template.get('metrics_train'))
        class_labels_val = get_class_labels(run_details_parsed_for_template.get('metrics_validation'))
    
    db_experiments_all = crud.get_experiments(db, limit=100)
    experiment_map_for_sidebar_db = {exp.id: {"id": exp.id, "name": exp.name} for exp in db_experiments_all}
        
    return templates.TemplateResponse("results_single_db.html", { 
        "request": request, 
        "experiment": experiment_data_for_template, 
        "run_details": run_details_parsed_for_template, 
        "class_labels_train": class_labels_train,
        "class_labels_validation": class_labels_val,
        "all_experiments_map_db": experiment_map_for_sidebar_db, 
        "current_experiment_id": experiment_db_id,
        "current_experiment_name": experiment_data_for_template.get("name"),
        "active_page": "results_single_db"
    })