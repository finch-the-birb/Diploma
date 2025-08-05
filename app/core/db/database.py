from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SQLALCHEMY_DATABASE_URL = f"sqlite:///{os.path.join(PROJECT_ROOT, 'sql_app.db')}"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

# Функция для создания таблиц (вызывается при старте приложения)
def create_db_and_tables():
    """
    Создает все таблицы в базе данных.

    Вызывается один раз при старте приложения.
    """
    Base.metadata.create_all(bind=engine)

def get_db():
    """
    Функция-зависимость FastAPI для получения сессии базы данных.

    Yields:
        Session: Объект сессии SQLAlchemy.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()