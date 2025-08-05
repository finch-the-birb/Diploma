from pydantic import BaseModel, Field, ConfigDict
from typing import Optional
from datetime import datetime


class ExperimentRunBase(BaseModel):
    """Базовая схема для запуска эксперимента со всеми полями результатов."""
    best_hyperparameters_json: Optional[str] = None
    best_metric_value: Optional[float] = None
    metric_optimized: Optional[str] = None
    metrics_train_json: Optional[str] = None
    metrics_validation_json: Optional[str] = None
    bootstrap_results_json: Optional[str] = None
    final_model_predictors_json: Optional[str] = None
    final_model_summary_html: Optional[str] = None
    completed_at: Optional[datetime] = None

class ExperimentRunCreate(ExperimentRunBase):
    experiment_id: int

class ExperimentRunUpdate(ExperimentRunBase):
    pass 

class ExperimentRunInDB(ExperimentRunBase):
    id: int
    experiment_id: int

    model_config = ConfigDict(from_attributes=True)

class ExperimentBase(BaseModel):
    """Базовая схема для эксперимента."""
    name: str
    type: Optional[str] = None
    status: Optional[str] = "pending"
    model_artifacts_path: Optional[str] = None
    config_json: Optional[str] = None 

class ExperimentCreate(ExperimentBase):
    pass

class ExperimentUpdate(BaseModel): 
    name: Optional[str] = None
    status: Optional[str] = None
    model_artifacts_path: Optional[str] = None

class ExperimentInDBBase(ExperimentBase):
    """Базовая схема для эксперимента, читаемого из БД (включает id и created_at)."""
    id: int
    created_at: datetime
    
    model_config = ConfigDict(from_attributes=True)

class Experiment(ExperimentInDBBase): 
    """
    Полная схема эксперимента для API-ответов.

    Включает в себя вложенные данные о результатах запуска (`run_details`),
    если они доступны.
    """
    run_details: Optional[ExperimentRunInDB] = None

class UserExperimentConfig(BaseModel):
    """
    Схема для валидации конфигурации эксперимента, полученной от пользователя.

    Содержит все настраиваемые параметры модели и пайплайна.
    """
    experiment_name: str 

    USE_LOG_TRANSFORM_FOR_POPBAGG: Optional[bool] = None
    LOG_ADDITION_CONSTANT_FOR_POPBAGG: Optional[float] = None
    INCLUDE_QUEUES_IN_POPAGG: Optional[bool] = None
    INCLUDE_PRICE_INDEX_CLOGIT: Optional[bool] = None
    INCLUDE_PRICE_INDEX_MNL: Optional[bool] = None

    PCA_FOR_DEMOGRAPHICS_MNL: Optional[bool] = None
    TARGET_VARIANCE_DEMO_PCA_MNL: Optional[float] = None
    INCLUDE_POPBAGG_IN_GENERAL_PCA_MNL: Optional[bool] = None
    INCLUDE_QUEUELEVEL_IN_GENERAL_PCA_MNL: Optional[bool] = None

    # Для списков, которые приходят как строки из формы
    pca_variance_grid_clogit_str: Optional[str] = None
    alpha_l1_grid_clogit_str: Optional[str] = None
    metric_to_optimize_clogit: Optional[str] = None
    
    pca_variance_grid_mnlogit_str: Optional[str] = None
    alpha_l1_grid_mnlogit_str: Optional[str] = None
    metric_to_optimize_mnlogit: Optional[str] = None

    run_bootstrap_clogit: Optional[bool] = None
    n_bootstrap_iterations_clogit: Optional[int] = None
    bootstrap_threshold_clogit: Optional[int] = None
    run_bootstrap_mnlogit: Optional[bool] = None
    n_bootstrap_iterations_mnlogit: Optional[int] = None
    bootstrap_threshold_mnlogit: Optional[int] = None
    
    enable_feature_selection_mnlogit: Optional[bool] = None
    p_value_threshold_mnlogit: Optional[float] = None
    
    BASE_SHOP_FOR_CLOGIT_DISPLAY_NAME: Optional[str] = None
    PREFERRED_BASE_CATEGORY_MNL_DISPLAY_NAME: Optional[str] = None

    model_type_to_run: Optional[str] = Field(default="clogit", pattern="^(clogit|mnlogit)$")

    model_config = ConfigDict(from_attributes=True, extra='ignore')


class ExperimentRunPayload(BaseModel):
    """
    Схема "полезной нагрузки" для эндпоинта запуска эксперимента.
    
    Объединяет тип модели и её конфигурацию.
    """
    type: str = Field(pattern="^(clogit|mnlogit)$") 
    config: UserExperimentConfig 