# src/data_preprocessing.py
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.features import build_features
from src.utils import get_logger

logger = get_logger("data_preprocessing")


def load_and_prepare(train_path: str, test_path: str = None):
    """
    Полный пайплайн подготовки данных:
    1. Загружаем сырые данные
    2. Применяем feature engineering
    3. Разделяем X и y
    4. Делаем train/val split (если test_path не задан)
    5. Масштабируем числовые признаки

    Возвращает словарь с готовыми данными и scaler.
    """
    logger.info("Загрузка train данных...")
    df_train = pd.read_csv(train_path)
    df_train = build_features(df_train)

    # Признаки и целевая переменная
    # is_fraud — то, что предсказываем (y)
    # всё остальное — входные данные (X)
    TARGET = "is_fraud"
    FEATURES = [c for c in df_train.columns if c != TARGET]

    X = df_train[FEATURES]
    y = df_train[TARGET]

    logger.info(f"Признаков: {len(FEATURES)}: {FEATURES}")
    logger.info(f"Целевая переменная: {TARGET}")
    logger.info(f"Фрод в train: {y.sum():,} из {len(y):,} ({y.mean() * 100:.2f}%)")

    if test_path is not None:
        # Если есть отдельный тестовый файл — используем его
        logger.info("Загрузка test данных...")
        df_test = pd.read_csv(test_path)
        df_test = build_features(df_test)

        X_train, y_train = X, y
        X_test = df_test[FEATURES]
        y_test = df_test[TARGET]

        logger.info(
            f"Фрод в test: {y_test.sum():,} из {len(y_test):,} ({y_test.mean() * 100:.2f}%)"
        )
    else:
        # Иначе делаем split вручную
        # stratify=y — важно! Сохраняет пропорцию фрода в обоих частях.
        # Без этого может случайно попасть очень мало фрода в test.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")

    # Масштабирование числовых признаков
    # Только числовые — бинарные (0/1) и категориальные коды не масштабируем
    NUMERIC_COLS = ["amt", "city_pop", "age_years", "geo_distance_km"]

    scaler = StandardScaler()

    # fit_transform на train — scaler запоминает mean и std из train
    # transform на test — применяем те же параметры (нельзя fit на test!)
    # Почему нельзя fit на test: это "утечка данных" (data leakage).
    # В реальной жизни test — это будущее, мы не знаем его статистику заранее.
    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])

    logger.info("Масштабирование выполнено (StandardScaler)")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": FEATURES,
        "scaler": scaler,
    }


def save_scaler(scaler: StandardScaler, path: str = "models/scaler.pkl") -> None:
    """
    Сохраняем scaler на диск.

    Зачем: при деплое модели нам нужно масштабировать входные данные
    теми же параметрами, что при обучении. Сохраняем scaler вместе с моделью.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(scaler, path)
    logger.info(f"Scaler сохранён: {path}")


def load_scaler(path: str = "models/scaler.pkl") -> StandardScaler:
    scaler = joblib.load(path)
    logger.info(f"Scaler загружен: {path}")
    return scaler
