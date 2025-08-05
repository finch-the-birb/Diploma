from sqlalchemy.orm import Session
from typing import List, Optional
from . import models, schemas


def get_experiment(db: Session, experiment_id: int) -> Optional[models.Experiment]:
    """
    Получает один эксперимент по его ID.

    Args:
        db: Сессия базы данных.
        experiment_id: ID искомого эксперимента.

    Returns:
        Объект модели Experiment или None, если эксперимент не найден.
    """
    return db.query(models.Experiment).filter(models.Experiment.id == experiment_id).first()

def get_experiment_by_name(db: Session, name: str) -> Optional[models.Experiment]:
    """
    Получает один эксперимент по его имени.

    Args:
        db: Сессия базы данных.
        name: Имя искомого эксперимента.

    Returns:
        Объект модели Experiment или None, если эксперимент не найден.
    """
    return db.query(models.Experiment).filter(models.Experiment.name == name).first()

def get_experiments(db: Session, skip: int = 0, limit: int = 100) -> List[models.Experiment]:
    """
    Получает список экспериментов с пагинацией.

    Args:
        db: Сессия базы данных.
        skip: Количество записей для пропуска (для пагинации).
        limit: Максимальное количество записей для возврата.

    Returns:
        Список объектов модели Experiment.
    """
    return db.query(models.Experiment).order_by(models.Experiment.created_at.desc()).offset(skip).limit(limit).all()

def create_experiment(db: Session, experiment: schemas.ExperimentCreate) -> models.Experiment:
    """
    Создает новую запись об эксперименте в БД.

    Args:
        db: Сессия базы данных.
        experiment: Pydantic-схема с данными для создания эксперимента.

    Returns:
        Созданный объект модели Experiment.
    """
    # Создаем экземпляр ORM-модели на основе данных из Pydantic-схемы.
    db_experiment = models.Experiment(
        name=experiment.name,
        type=experiment.type,
        status=experiment.status or "pending",
        model_artifacts_path=experiment.model_artifacts_path,
        config_json=experiment.config_json
    )
    db.add(db_experiment)
    db.commit()
    # Обновляем объект, чтобы получить значения, сгенерированные БД (id, created_at)
    db.refresh(db_experiment)
    return db_experiment

def update_experiment_status(db: Session, experiment_id: int, status: str, artifacts_path: Optional[str] = None) -> Optional[models.Experiment]:
    """
    Обновляет статус и, опционально, путь к артефактам для эксперимента.

    Args:
        db: Сессия базы данных.
        experiment_id: ID обновляемого эксперимента.
        status: Новый статус эксперимента.
        artifacts_path: (Опционально) Новый путь к артефактам модели.

    Returns:
        Обновленный объект модели Experiment или None, если эксперимент не найден.
    """
    db_experiment = get_experiment(db, experiment_id)
    if db_experiment:
        db_experiment.status = status
        if artifacts_path:
            db_experiment.model_artifacts_path = artifacts_path
        db.commit()
        db.refresh(db_experiment)
    return db_experiment

# --- ExperimentRun CRUD ---

def create_experiment_run(db: Session, run_data: schemas.ExperimentRunCreate, experiment_id: int) -> models.ExperimentRun:
    """
    Создает запись о результатах запуска эксперимента.

    Args:
        db: Сессия базы данных.
        run_data: Pydantic-схема с результатами запуска.
        experiment_id: ID родительского эксперимента, к которому относится этот запуск.

    Returns:
        Созданный объект модели ExperimentRun.
    """
    # Создаем ORM-модель, используя данные из схемы и явно указывая experiment_id.
    # Это гарантирует правильную связь между запуском и экспериментом.
    db_run = models.ExperimentRun(
        experiment_id=experiment_id,
        best_hyperparameters_json=run_data.best_hyperparameters_json,
        best_metric_value=run_data.best_metric_value,
        metric_optimized=run_data.metric_optimized,
        metrics_train_json=run_data.metrics_train_json,
        metrics_validation_json=run_data.metrics_validation_json,
        bootstrap_results_json=run_data.bootstrap_results_json,
        final_model_predictors_json=run_data.final_model_predictors_json,
        final_model_summary_html=run_data.final_model_summary_html,
        completed_at=run_data.completed_at
    )
    db.add(db_run)
    db.commit()
    db.refresh(db_run)
    return db_run

def get_experiment_run_by_experiment_id(db: Session, experiment_id: int) -> Optional[models.ExperimentRun]:
    """
    Получает результаты запуска по ID родительского эксперимента.

    Args:
        db: Сессия базы данных.
        experiment_id: ID родительского эксперимента.

    Returns:
        Объект модели ExperimentRun или None, если запуск не найден.
    """
    # Так как связь "один-к-одному", используем .first() для получения одного результата.
    return db.query(models.ExperimentRun).filter(models.ExperimentRun.experiment_id == experiment_id).first()