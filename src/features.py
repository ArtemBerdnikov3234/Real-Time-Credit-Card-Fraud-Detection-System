# src/features.py
import numpy as np
import pandas as pd

from src.utils import get_logger

logger = get_logger("features")


def add_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Извлекаем признаки из даты и времени транзакции.

    Почему это важно:
    - Из EDA видно, что часы 22-23 дают fraud rate ~2.9% (против среднего 0.58%)
    - Выходные дни могут иметь другой паттерн фрода
    - Модель не умеет работать со строками — нужны числа
    """
    df = df.copy()

    dt = pd.to_datetime(df["trans_date_trans_time"])

    df["trans_hour"] = dt.dt.hour
    df["trans_dow"] = dt.dt.dayofweek  # 0=понедельник, 6=воскресенье
    df["trans_month"] = dt.dt.month
    df["trans_is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)

    # Части суток: ночь/утро/день/вечер
    # Из EDA: ночь (22-6) — самый рискованный период
    def get_time_of_day(hour):
        if 0 <= hour < 6:
            return 0  # ночь
        elif 6 <= hour < 12:
            return 1  # утро
        elif 12 <= hour < 18:
            return 2  # день
        else:
            return 3  # вечер

    df["trans_time_of_day"] = df["trans_hour"].apply(get_time_of_day)

    logger.info(
        "Добавлены признаки даты/времени: trans_hour, trans_dow, trans_month, trans_is_weekend, trans_time_of_day"
    )
    return df


def add_age_feature(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вычисляем возраст клиента на момент транзакции.

    Почему именно так:
    - Из EDA: средний возраст у фрода 48.8 лет, у нормы 46.0
    - dob хранится как строка — нужно преобразовать в дату
    - Возраст считаем в годах как число (float)
    """
    df = df.copy()

    trans_dt = pd.to_datetime(df["trans_date_trans_time"])
    dob_dt = pd.to_datetime(df["dob"])

    df["age_years"] = ((trans_dt - dob_dt).dt.days / 365).round(1)

    logger.info("Добавлен признак age_years")
    return df


def add_geo_distance(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вычисляем расстояние между клиентом и мерчантом по формуле Haversine.

    Почему это полезно:
    - Если клиент в Москве, а транзакция прошла в Лондоне — это подозрительно
    - У нас есть: lat/long клиента и merch_lat/merch_long мерчанта

    Формула Haversine считает расстояние по сфере (Земле) в км.
    Это точнее, чем просто евклидово расстояние по координатам.
    """
    df = df.copy()

    # Переводим градусы в радианы — требование тригонометрических функций
    lat1 = np.radians(df["lat"].values)
    lon1 = np.radians(df["long"].values)
    lat2 = np.radians(df["merch_lat"].values)
    lon2 = np.radians(df["merch_long"].values)

    # Формула Haversine
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))

    # Радиус Земли в км
    R = 6371.0
    df["geo_distance_km"] = (R * c).round(2)

    logger.info("Добавлен признак geo_distance_km")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Кодируем текстовые признаки в числа.

    Почему нельзя просто оставить строки:
    - PyTorch и большинство ML-моделей работают только с числами
    - Label Encoding: каждой категории присваиваем уникальный номер
      shopping_net -> 0, misc_net -> 1, grocery_pos -> 2, ...

    Важно: Label Encoding подходит для tree-based моделей (XGBoost).
    Для нейросетей лучше использовать Embedding-слои (сделаем позже в model.py).
    """
    df = df.copy()

    # gender: M -> 1, F -> 0
    df["gender_enc"] = (df["gender"] == "M").astype(int)

    # category: Label Encoding
    df["category_enc"] = df["category"].astype("category").cat.codes

    logger.info("Закодированы признаки: gender_enc, category_enc")
    return df


def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Удаляем колонки, которые не несут пользы для модели.

    Почему удаляем:
    - cc_num, trans_num — идентификаторы, уникальны для каждой строки,
      модель запомнит их наизусть (переобучение)
    - first, last, street — персональные данные, не обобщаются
    - Unnamed: 0 — просто индекс из CSV
    - merchant — слишком много уникальных значений, пока не используем
    - dob, trans_date_trans_time — уже извлекли нужное в новые признаки
    """
    cols_to_drop = [
        "Unnamed: 0",
        "cc_num",
        "first",
        "last",
        "street",
        "city",
        "state",
        "zip",
        "job",
        "dob",
        "trans_num",
        "unix_time",
        "trans_date_trans_time",
        "merchant",
        "gender",
        "category",
        "merch_lat",
        "merch_long",
        "lat",
        "long",
    ]

    existing = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=existing)

    logger.info(f"Удалено {len(existing)} колонок. Осталось: {df.shape[1]}")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Главная функция — запускает весь пайплайн обработки признаков.

    Порядок важен:
    1. Сначала извлекаем из дат (нужна колонка trans_date_trans_time)
    2. Потом возраст (нужны trans_date_trans_time и dob)
    3. Геодистанция (нужны lat, long, merch_lat, merch_long)
    4. Кодирование (нужны category, gender)
    5. Удаляем исходные колонки в самом конце
    """
    logger.info(f"Старт feature engineering. Форма: {df.shape}")

    df = add_datetime_features(df)
    df = add_age_feature(df)
    df = add_geo_distance(df)
    df = encode_categoricals(df)
    df = drop_unused_columns(df)

    logger.info(f"Feature engineering завершён. Итоговая форма: {df.shape}")
    logger.info(f"Итоговые признаки: {list(df.columns)}")
    return df
