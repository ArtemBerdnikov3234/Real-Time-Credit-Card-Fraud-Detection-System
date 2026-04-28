# src/utils.py
import logging
import os

import pandas as pd


def get_logger(name: str) -> logging.Logger:
    """
    Создаёт логгер — это как print(), но "взрослый".
    Пишет время, имя модуля и уровень сообщения.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )
    return logging.getLogger(name)


def load_data(path: str) -> pd.DataFrame:
    """
    Загружает CSV-файл и возвращает DataFrame.
    Проверяет, что файл существует.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл не найден: {path}")

    logger = get_logger("utils")
    df = pd.read_csv(path)
    logger.info(f"Загружено {len(df):,} строк из {path}")
    return df


def check_class_balance(df: pd.DataFrame, target_col: str = "is_fraud") -> None:
    """
    Показывает баланс классов — сколько фрода и не-фрода.
    """
    counts = df[target_col].value_counts()
    total = len(df)
    print(f"\n Баланс классов:")
    for cls, cnt in counts.items():
        label = "Фрод" if cls == 1 else "Норма"
        print(f"  {label} ({cls}): {cnt:,} ({cnt / total * 100:.2f}%)")
