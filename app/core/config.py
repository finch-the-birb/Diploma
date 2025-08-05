import numpy as np
import os

# --- 0. Общие настройки ---
RANDOM_STATE = 42
# Определяем корень проекта относительно текущего файла (config.py)
# config.py -> core -> app -> project_root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# --- 1. Пути к данным ---
VAL_DATA_FILEPATH = os.path.join(PROJECT_ROOT,'data_files', 'validation.csv')
TRAIN_DATA_FILEPATH = os.path.join(PROJECT_ROOT, 'data_files', 'train2.csv')

# --- 2. Настройки целевой переменной ---
TARGET_COLUMN_ORIGINAL = 'Вспомните ваш последний визит в одну из кофеен на кампусе МФТИ или рядом с ним. Какую из следующих кофеен вы посетили? '
TARGET_COLUMN_NEW = "Choice"

# --- 3. Конфигурация магазинов ---
SHOP_NAMES_CONFIG = { # shop_key_config: shop_display_name
    "perehod": "НК-ГК",
    "adron": "Adron",
    "doubleb": "Даблби",
    "boltay": "Boltay"
}
THIRD_PLACE_SHOPS_DISPLAY_NAMES = ['Boltay'] 
BASE_SHOP = 'НК-ГК' 
PREFERRED_BASE_CATEGORY_MNL_DISPLAY_NAME = 'Кофейня в переходе'

_take_and_go_keys = ['adron', 'doubleb', 'perehod']
TAKE_AND_GO_SHOPS_DISPLAY_NAMES = [SHOP_NAMES_CONFIG[key] for key in _take_and_go_keys if key in SHOP_NAMES_CONFIG]

# --- 4. Параметры обработки категорий целевой переменной ---
NEW_CATEGORY_NAME_FOR_SMALL = 'Adron_или_Не_посещал'
SMALL_CATEGORIES_TO_MERGE = ['Adron', 'Не посещал(а) ни одну из них в последнее время / Не помню']
TARGETS_TO_EXCLUDE_AFTER_MERGE_AND_FILTERING = [NEW_CATEGORY_NAME_FOR_SMALL]


# --- 5. Параметры Feature Engineering ---
USE_LOG_TRANSFORM_FOR_POPBAGG = False
LOG_ADDITION_CONSTANT_FOR_POPBAGG = 1.0 
MIN_VAL_FOR_LOG_AGG = 1e-6 
INCLUDE_QUEUES_IN_POPAGG = False 
INCLUDE_QUEUES_SEPARATELY = not INCLUDE_QUEUES_IN_POPAGG 

GENERIC_POPAGG_COL_NAME_LONG = "PopAgg_attr"
GENERIC_QUEUE_LEVEL_COL_NAME_LONG = "QueueLevel_attr"
GENERIC_POPAGG_X_THIRDPLACE_COL_NAME_LONG = "PopAgg_X_ThirdPlace_attr"
GENERIC_PRICE_INDEX_COL_NAME_LONG = "PriceIndex_attr"
GENERIC_PCA_ATTR_COL_PREFIX_LONG = "PCA_attr" 

# --- 6. Параметры PCA ---
N_TOP_FEATURES_PCA_INTERPRETATION = 5

PCA_FOR_DEMOGRAPHICS_CLOGIT = True # По умолчанию PCA для демографии в CLogit выключен
TARGET_VARIANCE_DEMO_PCA_CLOGIT = [0.8, 0.9] # Пример грида, если PCA_FOR_DEMOGRAPHICS_CLOGIT = True
PCA_FOR_DEMOGRAPHICS_MNL = True
TARGET_VARIANCE_DEMO_PCA_MNL = [0.8, 0.9] 

# --- 7. Параметры кодирования ---
DEFAULT_MISSING_ORDINAL_CATEGORY = "MISSING_ORDINAL_VALUE_UL_XYZ" 

# --- Демографические колонки (ОБЩИЕ НАСТРОЙКИ ПО УМОЛЧАНИЮ) ---
# Эти списки могут быть переопределены в experiment_config в main.py для конкретных экспериментов
DEMO_COLS_ORDINAL = [
    "Как часто вы обычно покупаете кофе или другие напитки в кофейнях на кампусе МФТИ или рядом с ним?",
    "Вопрос 3.2: Если вы студент бакалавриата/магистратуры, укажите курс обучения:",
    "Вопрос 3.4: Ваш возраст:",
    "Вопрос 3.5: Укажите примерный диапазон ваших ежемесячных личных расходов, которые вы можете тратить по своему усмотрению (после обязательных расходов)?"
]
DEMO_COLS_OHE = [ # Примеры колонок для OHE
    'Какова ваша основная цель при посещении кофеен на кампусе МФТИ? (Выберите одну наиболее частую цель)',
    'Вопрос 3.1: Кем вы являетесь?',
    'Вопрос 3.3: Ваш пол:',
    'Вопрос 3.3: Проживаете ли вы в общежитии МФТИ на постоянной основе?'
]
# Параметры для OneHotEncoder (ОБЩИЕ НАСТРОЙКИ ПО УМОЛЧАНИЮ)
OHE_MIN_FREQUENCY_DEMO = 0.01
OHE_HANDLE_UNKNOWN_DEMO = 'ignore'

# --- 8. Данные для расчета ценового индекса (pk) ---
MENU_DATA = { 
    'perehod': { 'americano': [(250, 120), (300, 140)], 'cappuccino': [(250, 170), (300, 200), (400, 230)], 'latte': [(250, 180), (300, 200), (400, 220)] },
    'adron': { 'americano': [(300, 160), (400, 190)], 'cappuccino': [(300, 190), (400, 220)], 'latte': [(300, 190), (400, 220)] },
    'doubleb': { 'americano': [(200, 90), (300, 120), (400, 220)], 'cappuccino': [(200, 120), (300, 180), (400, 240)], 'latte': [(300, 180), (400, 240)] },
    'boltay': { 'americano': [(250, 140), (350, 170)], 'cappuccino': [(350, 200), (450, 230), (550, 260)], 'latte': [(350, 200), (450, 230), (550, 260)] }
}
SYRUP_PRICES_CONFIG = { 
    'perehod': 30, 'adron': 40, 'doubleb': 30, 'boltay': 20
}

# --- 9. Паттерны для identify_column_roles ---
POPULARITY_PATTERN_RE = r"Как бы вы оценили популярность.*?\[(.*?)\]"
TRENDINESS_PATTERN_RE = r"Эта кофейня кажется.*?модным.*?\[(.*?)\]"
QUEUE_PATTERN_RE = r"Насколько часто вы видите очереди.*?\[(.*?)\]"

# --- 10. Настройки для data_loader ---
DEFAULT_MARKER_REPLACEMENTS = {'НЗ': 0, 'UNKNOWN_CATEGORY': -99, 'Н/А': 0, 'н/а': 0, '': 0}

# --- 11. Гиперпараметры для Grid Search ---
'''
PCA_VARIANCE_GRID_CLOGIT = [0.5, 0.55]
ALPHA_L1_GRID_CLOGIT = [0.05, 0.1]
'''
PCA_VARIANCE_GRID_CLOGIT = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9] #[0.5, 0.55]
ALPHA_L1_GRID_CLOGIT = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0] #[0.05, 0.1]

METRIC_TO_OPTIMIZE_CLOGIT = 'accuracy' 
'''
PCA_VARIANCE_GRID_MNLOGIT = [0.5, 0.55] 
ALPHA_L1_GRID_MNLOGIT = [0.05, 0.1] 
'''
PCA_VARIANCE_GRID_MNLOGIT = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9] 
ALPHA_L1_GRID_MNLOGIT = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0] 

METRIC_TO_OPTIMIZE_MNLOGIT = 'accuracy'

# --- 12. Параметры Bootstrap ---
N_BOOTSTRAP_ITERATIONS = 300 
BOOTSTRAP_THRESHOLD_PERCENT = 75 

# --- 13. Параметры моделей (не для grid search, а общие) ---
P_VALUE_THRESHOLD_MNLOGIT_FS = 0.05 

# --- 14. Пути для сохранения артефактов ---
MODEL_ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "model_artifacts")

# --- Флаги для включения признаков в модели ---
INCLUDE_PRICE_INDEX_MNL = False # По умолчанию выключено, как в base_exp_params
INCLUDE_PRICE_INDEX_CLOGIT = False # По умолчанию выключено
