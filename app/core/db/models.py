from sqlalchemy import Column, Integer, String, DateTime, Float, Text, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from .database import Base

class Experiment(Base):
    """
    ORM-модель для таблицы 'experiments'.

    Представляет один эксперимент информацией по нему, такой как
    название, тип используемой модели, статус выполнения и его 
    конфигурация.
    """
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    name = Column(String, index=True, nullable=False)
    type = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    status = Column(String, default="pending")
    model_artifacts_path = Column(String, nullable=True)
    config_json = Column(Text, nullable=True)

    run_details = relationship("ExperimentRun", back_populates="experiment", uselist=False, cascade="all, delete-orphan")


class ExperimentRun(Base):
    """
    ORM-модель для таблицы 'experiment_runs'.

    Хранит детальные результаты и артефакты конкретного запуска эксперимента.
    """
    __tablename__ = "experiment_runs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id"), nullable=False, unique=True)
    
    best_hyperparameters_json = Column(Text, nullable=True)
    best_metric_value = Column(Float, nullable=True)
    metric_optimized = Column(String, nullable=True)
    
    metrics_train_json = Column(Text, nullable=True)
    metrics_validation_json = Column(Text, nullable=True)
    
    bootstrap_results_json = Column(Text, nullable=True)
    final_model_predictors_json = Column(Text, nullable=True)
    final_model_summary_html = Column(Text, nullable=True)
    
    completed_at = Column(DateTime(timezone=True), nullable=True)

    experiment = relationship("Experiment", back_populates="run_details")