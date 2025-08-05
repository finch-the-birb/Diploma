# app/core/utils/evaluation.py

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report as sk_classification_report, # Избегаем конфликта имен
    confusion_matrix as sk_confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.discrete.discrete_model import MultinomialResults
from statsmodels.discrete.conditional_models import ConditionalResults # Для тайп-хинтинга
from statsmodels.iolib.summary import Summary # Для тайп-хинтинга model_results.summary()
from typing import Optional, Union, Sequence, Any, cast, Dict

# --- 1. Основные метрики классификации ---

def get_classification_metrics(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    labels: Optional[Sequence[Any]] = None,
    target_names: Optional[list[str]] = None,
    average_f1: str = 'weighted'
) -> Dict[str, Any]:
    """
    Рассчитывает и возвращает основные метрики классификации в виде словаря.

    Функция является оберткой над метриками scikit-learn, но с дополнительной
    обработкой для устойчивости к различным форматам входных данных (pandas, numpy)
    и наличию пропущенных значений.

    Args:
        y_true (Union[pd.Series, np.ndarray]): Истинные значения.
        y_pred (Union[pd.Series, np.ndarray]): Предсказанные значения.
        labels (Optional[Sequence[Any]], optional): Упорядоченный список меток для
                                                     включения в отчет. Если None,
                                                     метки определяются из y_true и y_pred.
        target_names (Optional[list[str]], optional): Отображаемые имена для меток в
                                                       classification_report.
        average_f1 (str, optional): Метод усреднения для F1-score. Defaults to 'weighted'.

    Returns:
        Dict[str, Any]: Словарь с метриками: accuracy, f1_score (weighted и macro),
                        classification_report (в виде строки и словаря) и
                        confusion_matrix (в виде np.ndarray).
    """
    # Преобразование входных данных в numpy массивы и обработка NaN для стабильности
    if isinstance(y_true, pd.Series):
        y_true = np.array(y_true.fillna('MISSING'))
    elif isinstance(y_true, np.ndarray):
        y_true = np.array(pd.Series(y_true).fillna('MISSING'))
    
    if isinstance(y_pred, pd.Series):
        y_pred = np.array(y_pred.fillna('MISSING'))
    elif isinstance(y_pred, np.ndarray):
        y_pred = np.array(pd.Series(y_pred).fillna('MISSING'))

    # Определение уникальных меток, если они не предоставлены
    if labels is None:
        labels = sorted(list(set(np.unique(y_true)) | set(np.unique(y_pred))))
        if 'MISSING' in labels:
            labels.remove('MISSING')

    if not labels:
        # Fallback, если не найдено ни одной валидной метки
        print("Warning: No valid labels found for metric calculation")
        return {
            'accuracy': 0.0,
            'f1_score_weighted': 0.0,
            'f1_macro': 0.0,
            'classification_report_str': "No valid labels for classification.",
            'classification_report_dict': {},
            'confusion_matrix': np.array([[0]])
        }

    try:
        # zero_division=0 предотвращает ошибку, если для какого-то класса нет предсказаний
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_score_weighted': f1_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0),
            'classification_report_str': sk_classification_report(
                y_true, y_pred, 
                labels=labels, 
                target_names=target_names,
                zero_division=0
            ),
            'confusion_matrix': sk_confusion_matrix(y_true, y_pred, labels=labels)
        }

        try:
            # Добавляем отчет в виде словаря для удобного программного доступа
            metrics['classification_report_dict'] = sk_classification_report(
                y_true, y_pred,
                labels=labels,
                target_names=target_names,
                output_dict=True,
                zero_division=0
            )
        except Exception as e:
            print(f"Warning: Could not generate classification report dict: {e}")
            metrics['classification_report_dict'] = {}

        # Print debug info for non-zero metrics
        if metrics['f1_macro'] > 0:
            print("\nNon-zero metrics calculated:")
            print(f"Accuracy: {metrics['accuracy']:.4f}")
            print(f"F1 macro: {metrics['f1_macro']:.4f}")
            print(f"F1 weighted: {metrics['f1_score_weighted']:.4f}")

        return metrics

    except Exception as e:
        print(f"Error calculating metrics: {e}")
        import traceback
        traceback.print_exc()
        return {
            'accuracy': 0.0,
            'f1_score_weighted': 0.0,
            'f1_macro': 0.0,
            'classification_report_str': f"Error calculating metrics: {str(e)}",
            'classification_report_dict': {},
            'confusion_matrix': np.array([[0]])
        }

def print_classification_metrics(
    metrics: Dict[str, Any],
    model_name: str = "Model"
) -> None:
    """
    Печатает метрики классификации из словаря в читаемом формате.

    Args:
        metrics (Dict[str, Any]): Словарь, полученный от `get_classification_metrics`.
        model_name (str, optional): Имя модели для заголовка.
    """

    print(f"\n--- Метрики для {model_name} ---")
    print(f"Accuracy: {metrics.get('accuracy', np.nan):.4f}")

    f1_key_found = False
    for key in metrics.keys():
        if key.startswith('f1_score_'):
            print(f"F1 Score ({key.split('_')[-1]}): {metrics[key]:.4f}")
            f1_key_found = True
            break # Печатаем только первый найденный основной F1
    if not f1_key_found and 'f1_weighted' in metrics : # Fallback
         print(f"F1 Score (Weighted): {metrics['f1_weighted']:.4f}")


    if 'f1_macro' in metrics:
         print(f"F1 Score (Macro): {metrics['f1_macro']:.4f}")


    print("\nConfusion Matrix:")
    if 'confusion_matrix' in metrics and metrics['confusion_matrix'].size > 0 :
        try:
            # Пытаемся получить имена классов из classification_report_dict
            # Ключи в report_dict это имена классов или 'accuracy', 'macro avg', etc.
            class_labels_for_cm = [
                k for k in metrics.get('classification_report_dict', {}).keys()
                if k not in ['accuracy', 'macro avg', 'weighted avg']
            ]
            if class_labels_for_cm and len(class_labels_for_cm) == metrics['confusion_matrix'].shape[0]:
                cm_df = pd.DataFrame(metrics['confusion_matrix'], index=class_labels_for_cm, columns=class_labels_for_cm)
                print(cm_df)
            else: # Если имена классов не удалось извлечь, печатаем как есть
                print(metrics['confusion_matrix'])
        except Exception:
            print(metrics['confusion_matrix'])
    else:
        print("N/A or empty")


    print("\nClassification Report:")
    print(metrics.get('classification_report_str', "N/A"))


# --- 2. Метрики для Logit моделей ---

def calculate_log_likelihood(
    y_true_dummies: pd.DataFrame,
    pred_probs_aligned: pd.DataFrame
) -> float:
    """
    Рассчитывает логарифм правдоподобия (Log-Likelihood) вручную.

    Это необходимо, когда метрика не может быть получена напрямую из
    объекта модели (например, при оценке на валидационном наборе).

    Args:
        y_true_dummies (pd.DataFrame): Дамми-матрица истинных значений (one-hot encoded).
        pred_probs_aligned (pd.DataFrame): Матрица предсказанных вероятностей.
                                            Колонки должны совпадать с `y_true_dummies`.

    Returns:
        float: Значение логарифма правдоподобия.
    """
    if not isinstance(y_true_dummies, pd.DataFrame) or not isinstance(pred_probs_aligned, pd.DataFrame):
        raise TypeError("Inputs y_true_dummies and pred_probs_aligned must be pandas DataFrames.")
    if y_true_dummies.shape != pred_probs_aligned.shape:
        raise ValueError(f"Shape mismatch: y_true_dummies {y_true_dummies.shape}, pred_probs_aligned {pred_probs_aligned.shape}")
    if not y_true_dummies.columns.equals(pred_probs_aligned.columns):
        raise ValueError("Columns of y_true_dummies and pred_probs_aligned must match and be in the same order.")
    if y_true_dummies.empty:
        return np.nan

    probs_clipped = np.clip(pred_probs_aligned.values, 1e-20, 1.0 - 1e-20)
    log_likelihood = np.sum(y_true_dummies.values * np.log(probs_clipped))
    return float(log_likelihood)


def calculate_ll_null(
    y_true: pd.Series
) -> float:
    """
    Рассчитывает LL для "нулевой" модели (только с константой).

    Такая модель предсказывает для каждого наблюдения одинаковые вероятности,
    равные долям классов в обучающей выборке.

    Args:
        y_true (pd.Series): Серия истинных значений.

    Returns:
        float: Значение Log-Likelihood для нулевой модели.
    """
    if not isinstance(y_true, pd.Series):
        y_true = pd.Series(y_true)
    if y_true.empty:
        return np.nan

    class_probabilities = y_true.value_counts(normalize=True)
    if class_probabilities.empty: # Если в y_true нет значений после dropna, например
        return np.nan
        
    ll_null = 0.0
    for choice_val in y_true.dropna().unique(): # Итерируемся по уникальным реальным выборам
        prob = class_probabilities.get(choice_val, 0)
        count = (y_true == choice_val).sum()
        if prob > 0 : # Только если вероятность > 0 (т.е. класс был в y_true)
             ll_null += count * np.log(prob + 1e-20)
    return ll_null


def calculate_mcfadden_r2(ll_model: float, ll_null: float) -> float:
    """
    Рассчитывает псевдо R-квадрат Макфаддена.

    Формула: 1 - (LL(model) / LL(null)). Значения от 0 до 1.
    Более высокие значения указывают на лучшее качество подгонки модели.
    Значения от 0.2 до 0.4 считаются очень хорошими.

    Args:
        ll_model (float): Log-Likelihood для оцениваемой модели.
        ll_null (float): Log-Likelihood для нулевой модели.

    Returns:
        float: Значение R-квадрата Макфаддена.
    """
    if abs(ll_null) < 1e-8: 
        return np.nan
    r2 = 1.0 - (ll_model / ll_null)
    return abs(r2)

    
def calculate_cox_snell_r2(ll_model: float, ll_null: float, n_observations: int) -> float:
    """
    Рассчитывает псевдо R-квадрат Кокса и Снелла.

    Формула: 1 - ( (L0/L1)^(2/N) ) = 1 - exp( (2/N) * (ll_null - ll_model) )
    где L0 - правдоподобие нулевой модели, L1 - правдоподобие оцениваемой.

    Args:
        ll_model (float): Log-Likelihood для оцениваемой модели.
        ll_null (float): Log-Likelihood для нулевой модели.
        n_observations (int): Количество наблюдений.

    Returns:
        float: Значение R-квадрата Кокса и Снелла.
    """
    if n_observations == 0: return np.nan
    if np.isnan(ll_model) or np.isnan(ll_null): return np.nan
    val = (2 / n_observations) * (ll_model - ll_null)
    if val > 700: # Предотвращение overflow для np.exp
        return 1.0 # Практически идеальная модель
    return 1.0 - np.exp(val)


def calculate_nagelkerke_r2(cox_snell_r2: float, ll_null: float, n_observations: int) -> float:
    """
    Рассчитывает псевдо R-квадрат Нагелькерке.

    Это скорректированная версия R-квадрата Кокса и Снелла, которая может
    достигать значения 1.

    Args:
        cox_snell_r2 (float): Рассчитанное значение R-квадрата Кокса и Снелла.
        ll_null (float): Log-Likelihood для нулевой модели.
        n_observations (int): Количество наблюдений.

    Returns:
        float: Значение R-квадрата Нагелькерке.
    """
    if n_observations == 0: return np.nan
    if np.isnan(cox_snell_r2) or np.isnan(ll_null): return np.nan
    
    denominator_val = (2 / n_observations) * ll_null
    if denominator_val < -700: # Предотвращение underflow, exp -> 0
        denominator = 1.0
    else:
        denominator = 1.0 - np.exp(denominator_val)

    if abs(denominator) < 1e-9:
        return 1.0 if abs(cox_snell_r2 - 1.0) < 1e-9 else np.nan # Если CS R2 ~1, то и Nagelkerke ~1
    
    nagelkerke_r2 = cox_snell_r2 / denominator
    return min(nagelkerke_r2, 1.0) # Ограничиваем 1.0

def get_logit_model_fit_summary(
    model_results: Union[ConditionalResults, MultinomialResults, Any],
    y_true_for_metrics: Optional[pd.Series] = None,
    pred_probs_for_metrics: Optional[pd.DataFrame] = None,
    alternative_names: Optional[list[str]] = None # Используется для выравнивания y_true и pred_probs
) -> Dict[str, Any]:
    """
    Собирает метрики качества подгонки из объекта результатов statsmodels.

    Эта функция-оркестратор пытается извлечь стандартные метрики (LL, AIC, BIC, R^2)
    напрямую из объекта `model_results`. Если это не удается или нужно рассчитать
    метрики для другого набора данных (например, валидационного), она использует
    вспомогательные функции `calculate_*`, получая `y_true` и `pred_probs`.

    Args:
        model_results (Union[...]): Объект с результатами модели от statsmodels.
        y_true_for_metrics (Optional[pd.Series]): Истинные значения (для ручного расчета).
        pred_probs_for_metrics (Optional[pd.DataFrame]): Предсказанные вероятности (для ручного расчета).
        alternative_names (Optional[list[str]]): Имена альтернатив для выравнивания.

    Returns:
        Dict[str, Any]: Словарь с метриками качества подгонки.
    """
    metrics: Dict[str, Any] = {}
    n_obs = 0
    if hasattr(model_results, 'nobs'):
        n_obs = int(model_results.nobs)
    elif y_true_for_metrics is not None:
        n_obs = len(y_true_for_metrics)
    metrics['n_observations'] = n_obs

    ll_model = getattr(model_results, 'llf', np.nan)
    if np.isnan(ll_model) and y_true_for_metrics is not None and pred_probs_for_metrics is not None and alternative_names is not None:
        if not y_true_for_metrics.empty and not pred_probs_for_metrics.empty:
            y_true_dummies = pd.get_dummies(y_true_for_metrics).reindex(columns=alternative_names, fill_value=0)
            # Убедимся, что pred_probs_for_metrics выровнен по alternative_names
            if list(pred_probs_for_metrics.columns) != alternative_names:
                 pred_probs_aligned = pred_probs_for_metrics.reindex(columns=alternative_names, fill_value=0)
            else:
                 pred_probs_aligned = pred_probs_for_metrics
            if y_true_dummies.shape[1] > 0 :
                ll_model = calculate_log_likelihood(y_true_dummies, pred_probs_aligned)
    metrics['log_likelihood_model'] = ll_model

    ll_null = getattr(model_results, 'llnull', np.nan)
    if np.isnan(ll_null) and y_true_for_metrics is not None:
        if not y_true_for_metrics.empty:
            ll_null = calculate_ll_null(y_true_for_metrics)
    metrics['log_likelihood_null'] = ll_null

    metrics['aic'] = getattr(model_results, 'aic', np.nan)
    metrics['bic'] = getattr(model_results, 'bic', np.nan)
    
    df_model_val = np.nan
    if hasattr(model_results, 'df_model'): df_model_val = int(model_results.df_model)
    metrics['df_model'] = df_model_val
    
    if hasattr(model_results, 'df_resid'): metrics['df_resid'] = int(model_results.df_resid)

    mcf_r2_sm = getattr(model_results, 'prsquared', np.nan)
    if np.isnan(mcf_r2_sm) and not np.isnan(ll_model) and not np.isnan(ll_null):
        mcf_r2_sm = calculate_mcfadden_r2(ll_model, ll_null)
    metrics['mcfadden_r2'] = mcf_r2_sm

    if n_obs > 0 and not np.isnan(ll_model) and not np.isnan(ll_null):
        # Важно: для Cox-Snell и Nagelkerke используется (ll_model - ll_null) или LLR = 2 * (ll_model - ll_null)
        # Убедимся, что ll_model >= ll_null (обычно ll_model < ll_null, так что ll_model - ll_null отрицательное)
        # Формула Cox & Snell: 1 - exp( (2/N) * (LL0 - LL1) ), где LL1 - модель, LL0 - null
        # (LL0 - LL1) должно быть > 0
        if ll_model > ll_null + 1e-9: # Если ll_model лучше чем ll_null (что странно для правильного ll_null)
            # print(f"Warning: LogLikelihood_model ({ll_model}) > LogLikelihood_null ({ll_null}). Check ll_null calculation.")
            # В этом случае R2 будут некорректны или отрицательны, если не обработать
             metrics['cox_snell_r2'] = np.nan
             metrics['nagelkerke_r2'] = np.nan
        else:
            cs_r2 = calculate_cox_snell_r2(ll_model, ll_null, n_obs) # ll_model, ll_null
            metrics['cox_snell_r2'] = cs_r2
            if not np.isnan(cs_r2):
                nag_r2 = calculate_nagelkerke_r2(cs_r2, ll_null, n_obs)
                metrics['nagelkerke_r2'] = nag_r2
            else:
                metrics['nagelkerke_r2'] = np.nan
    else:
        metrics['cox_snell_r2'] = np.nan
        metrics['nagelkerke_r2'] = np.nan
    return metrics

def print_logit_model_fit_summary(metrics: Dict[str, Any], model_name: str = "Logit Model") -> None:
    """Печатает метрики Logit модели."""
    print(f"\n--- Метрики качества подгонки для {model_name} ---")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key.replace('_', ' ').capitalize()}: {value:.4f}")
        else:
            print(f"{key.replace('_', ' ').capitalize()}: {value}")

# --- 3. Интерпретация моделей ---

def format_utility_equation_clogit(params: pd.Series, predictor_names: list[str], 
                                 base_alt: Optional[str], target_alt: Optional[str]) -> str:
    """Форматирует уравнение полезности для Conditional Logit."""
    equation = f"V({target_alt}) - V({base_alt}) = "
    terms = []
    for pred in predictor_names:
        if pred in params.index:
            value = params[pred]
            sign = "+" if value >= 0 else "-"
            terms.append(f"{sign}{abs(value):.3f}*{pred}")
    return equation + " ".join(terms)

def format_utility_equations_mnlogit(params: pd.DataFrame, base_alt: str) -> dict[str, str]:
    """Форматирует уравнения полезности для Multinomial Logit."""
    equations = {}
    for col in params.columns:
        eq = f"log(P({col}) / P({base_alt})) = "
        terms = []
        for idx, value in params[col].items():
            sign = "+" if value >= 0 else "-"
            terms.append(f"{sign}{abs(value):.3f}" if idx == "const" 
                       else f"{sign}{abs(value):.3f}*{idx}")
        equations[col] = eq + " ".join(terms)
    return equations


def print_utility_equations(
    model_results_obj: Union[ConditionalResults, MultinomialResults, Any],
    model_type: str,
    base_alternative_name: Optional[str] = None,
    clogit_predictor_names: Optional[list[str]] = None,
    clogit_equation_for_alt_name: Optional[str] = None
) -> None:
    """Печатает уравнения полезности на основе результатов модели."""
    print(f"\n--- Уравнения Полезности ({model_type.upper()}) ---")
    if not hasattr(model_results_obj, 'params'):
        print("  Объект результатов модели не содержит атрибута 'params'.")
        return
        
    params = model_results_obj.params

    if model_type.lower() == "clogit":
        if isinstance(params, pd.Series):
            actual_clogit_predictor_names = clogit_predictor_names if clogit_predictor_names is not None else list(params.index)
            eq = format_utility_equation_clogit(params, actual_clogit_predictor_names, base_alternative_name, clogit_equation_for_alt_name)
            print(f"  {eq}")
        elif isinstance(params, pd.DataFrame) and params.shape[1] == 1: # Если CLogit вернул DataFrame с 1 колонкой
            params_series = params.iloc[:, 0]
            actual_clogit_predictor_names = clogit_predictor_names if clogit_predictor_names is not None else list(params_series.index)
            eq = format_utility_equation_clogit(params_series, actual_clogit_predictor_names, base_alternative_name, clogit_equation_for_alt_name)
            print(f"  {eq}")
        else: # CLogit вернул DataFrame с несколькими колонками или что-то другое
            print("  Параметры CLogit не являются pd.Series или DataFrame с одной колонкой. Используйте summary() или отформатируйте вручную.")
            print(f"  Тип параметров: {type(params)}")
            if isinstance(params, pd.DataFrame): print(f"  Форма параметров: {params.shape}")


    elif model_type.lower() == "mnlogit":
        if not isinstance(params, pd.DataFrame):
            print("  Ошибка: Параметры для MNLogit должны быть DataFrame.")
            return
        if base_alternative_name is None:
            # Пытаемся определить базовую категорию из модели, если возможно
            if hasattr(model_results_obj, 'model') and hasattr(model_results_obj.model, ' مَا base_category'):
                 base_alternative_name = str(model_results_obj.model.base_category) # base_category это k_groups-1
                 # Или model.endog_names[model.base_category]
                 if hasattr(model_results_obj.model, 'endog_names') and hasattr(model_results_obj.model, 'base_category_idx'):
                     base_alternative_name = model_results_obj.model.endog_names[model_results_obj.model.base_category_idx] # base_category_idx это индекс в endog_names
                 else:
                     print("  Не удалось автоматически определить базовую категорию для MNLogit. Укажите явно.")
                     return
            else:
                 print("  Ошибка: Базовая категория должна быть указана для MNLogit.")
                 return
            
        equations = format_utility_equations_mnlogit(params, base_alternative_name)
        for alt, eq_str in equations.items():
            print(f"  {eq_str}")
    else:
        print(f"  Неизвестный тип модели: {model_type}")

def print_model_summary(model_results_obj: Any) -> None:
    """
    Печатает стандартный summary модели и ее параметры.
    
    Является безопасной оберткой, которая проверяет наличие метода `summary()`
    и атрибута `params` перед их вызовом.

    Args:
        model_results_obj (Any): Объект с результатами модели от statsmodels.
    """
    print("\n--- Summary Модели ---")
    if hasattr(model_results_obj, 'summary'):
        try:
            print(model_results_obj.summary())
        except Exception as e:
            print(f"Ошибка вызова summary(): {e}")
    else:
        print("Метод summary() недоступен для этого объекта модели.")
        
    if hasattr(model_results_obj, 'params'):
        print("\nПараметры модели (params):")
        print(model_results_obj.params)
    else:
        print("Метод summary() недоступен для этого объекта модели.")


# --- 4. Визуализация (заглушки) ---

def plot_pca_explained_variance(
    pca_object: Any,
    title: str = "Explained Variance by PCA Components"
) -> None:

    if not hasattr(pca_object, 'explained_variance_ratio_'):
        print("Объект PCA не содержит 'explained_variance_ratio_'. Был ли он обучен?")
        return
    cum_var_exp = np.cumsum(pca_object.explained_variance_ratio_)
    plt.figure(figsize=(8, 5))
    plt.bar(range(1, len(pca_object.explained_variance_ratio_) + 1), pca_object.explained_variance_ratio_, alpha=0.5, align='center', label='Individual explained variance')
    plt.step(range(1, len(cum_var_exp) + 1), cum_var_exp, where='mid', label='Cumulative explained variance')
    plt.ylabel('Explained variance ratio')
    plt.xlabel('Principal component index')
    plt.xticks(ticks=range(1, len(pca_object.explained_variance_ratio_) + 1))
    plt.legend(loc='best')
    plt.tight_layout()
    plt.title(title)
    plt.show()

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    title: str = "Confusion Matrix",
    figsize: tuple[int, int] = (8,6)
) -> None:

    if not class_names and cm.shape[0] > 0: # Если имена классов не предоставлены, используем индексы
        class_names = [str(i) for i in range(cm.shape[0])]
    elif not class_names and cm.shape[0] == 0:
        print("Confusion matrix is empty and no class names provided.")
        return
    elif len(class_names) != cm.shape[0]:
        print(f"Warning: Mismatch between length of class_names ({len(class_names)}) and cm dimension ({cm.shape[0]}). Using generic labels.")
        class_names = [f"Class {i}" for i in range(cm.shape[0])]


    df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)
    plt.figure(figsize=figsize)
    try:
        heatmap = sns.heatmap(df_cm, annot=True, fmt="d", cmap="Blues")
    except ValueError:
        print("Ошибка при построении heatmap. Проверьте входные данные.")
        return
    heatmap.yaxis.set_ticklabels([str(label) for label in heatmap.yaxis.get_ticklabels()], rotation=0, ha='right', fontsize=12)
    heatmap.xaxis.set_ticklabels([str(label) for label in heatmap.xaxis.get_ticklabels()], rotation=45, ha='right', fontsize=12)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.title(title)
    plt.tight_layout()
    plt.show()