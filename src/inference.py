# src/inference.py
import os
import time
import joblib
import numpy as np
import pandas as pd
import torch
import shap

from src.model import FraudNet
from src.features import build_features
from src.utils import get_logger

logger = get_logger("inference")

# Порядок признаков — должен совпадать с обучением
FEATURE_ORDER = [
    "amt", "city_pop", "trans_hour", "trans_dow", "trans_month",
    "trans_is_weekend", "trans_time_of_day", "age_years",
    "geo_distance_km", "gender_enc", "category_enc",
]

NUMERIC_COLS = ["amt", "city_pop", "age_years", "geo_distance_km"]


class FraudPredictor:
    """
    Загружает обученную модель и делает предсказания.
    Используется в API и Streamlit-дашборде.
    """

    def __init__(self, model_dir="models"):
        self.model = joblib.load(os.path.join(model_dir, "xgboost_baseline.pkl"))
        self.scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
        self.threshold = joblib.load(os.path.join(model_dir, "xgboost_threshold.pkl"))

        # SHAP TreeExplainer — работает быстро с tree-based моделями
        self.explainer = shap.TreeExplainer(self.model)
        logger.info(f"Model loaded, threshold={self.threshold:.4f}")

    def preprocess(self, transaction: dict) -> pd.DataFrame:
        """Применяем тот же feature engineering что при обучении."""
        df = pd.DataFrame([transaction])
        df = build_features(df)
        df = df[FEATURE_ORDER]
        df[NUMERIC_COLS] = self.scaler.transform(df[NUMERIC_COLS])
        return df

    def predict(self, transaction: dict) -> dict:
        """Предсказание для одной транзакции."""
        start = time.time()
        df = self.preprocess(transaction)

        proba = float(self.model.predict_proba(df)[:, 1][0])
        is_fraud = proba >= self.threshold
        latency_ms = round((time.time() - start) * 1000, 1)

        return {
            "is_fraud": bool(is_fraud),
            "fraud_probability": round(proba, 4),
            "threshold": round(self.threshold, 4),
            "risk_level": self._risk_level(proba),
            "latency_ms": latency_ms,
        }

    def explain(self, transaction: dict) -> dict:
        """SHAP-объяснение: какие признаки повлияли на решение."""
        prediction = self.predict(transaction)
        df = self.preprocess(transaction)

        shap_values = self.explainer.shap_values(df)

        contributions = {}
        for i, feat in enumerate(FEATURE_ORDER):
            contributions[feat] = round(float(shap_values[0][i]), 4)

        # Сортируем по абсолютному вкладу — самые важные сверху
        sorted_contribs = dict(
            sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
        )

        return {
            **prediction,
            "explanation": sorted_contribs,
            "base_value": round(float(self.explainer.expected_value), 4),
        }

    @staticmethod
    def _risk_level(proba: float) -> str:
        if proba >= 0.8:
            return "critical"
        elif proba >= 0.5:
            return "high"
        elif proba >= 0.2:
            return "medium"
        return "low"
