# src/evaluation.py
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils import get_logger

logger = get_logger("evaluation")


def evaluate_model(model, X_test, y_test, model_name: str = "Model") -> dict:
    """
    Полная оценка модели.

    Почему не accuracy:
    - При дисбалансе 171:1 модель предсказывающая всегда 0
      получает accuracy = 99.42% — но это бесполезно
    - Нам важно: сколько фрода поймали (Recall) и
      сколько ложных срабатываний (Precision)

    Метрики:
    - ROC-AUC: площадь под ROC-кривой (1.0 = идеально)
    - PR-AUC (Average Precision): площадь под Precision-Recall кривой.
      Важнее ROC-AUC при дисбалансе классов.
    - F1: среднее гармоническое Precision и Recall
    - Recall: доля пойманного фрода. Критично — лучше лишняя проверка,
      чем пропущенный мошенник.
    - Precision: из всего что назвали фродом — сколько реально фрод.
    """
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)

    results = {
        "model": model_name,
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "f1": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
    }

    print(f"\n{'=' * 50}")
    print(f"РЕЗУЛЬТАТЫ: {model_name}")
    print(f"{'=' * 50}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}  <- главная метрика при дисбалансе")
    print(f"F1-score:  {f1:.4f}")
    print(f"Precision: {prec:.4f}  (из предсказанного фрода реально фрод)")
    print(f"Recall:    {rec:.4f}  (доля пойманного фрода)")
    print()
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  TN={cm[0, 0]:,}  FP={cm[0, 1]:,}")
    print(f"  FN={cm[1, 0]:,}  TP={cm[1, 1]:,}")
    print()
    print("  TN = нормальные, верно классифицированные")
    print("  FP = нормальные, ошибочно помечены как фрод (ложные тревоги)")
    print("  FN = фрод, пропущенный моделью (опасно!)")
    print("  TP = фрод, верно пойманный")
    print(f"{'=' * 50}\n")

    return results
