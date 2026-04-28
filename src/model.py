# src/model.py
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


# Колонки, для которых используем embedding (категориальные)
CATEGORICAL_COLS = ["gender_enc", "category_enc"]


class FraudDataset(Dataset):
    """Обёртка данных для PyTorch DataLoader."""

    def __init__(self, X: pd.DataFrame, y: pd.Series):
        num_cols = [c for c in X.columns if c not in CATEGORICAL_COLS]

        self.x_num = torch.tensor(X[num_cols].values, dtype=torch.float32)
        self.x_cat = torch.tensor(X[CATEGORICAL_COLS].values, dtype=torch.long)
        self.y = torch.tensor(y.values, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x_num[idx], self.x_cat[idx], self.y[idx]


class FraudNet(nn.Module):
    """
    Нейросеть с embedding-слоями для категориальных признаков.

    Embedding позволяет модели выучить плотное векторное представление
    для каждой категории — это эффективнее, чем one-hot encoding.
    Для числовых признаков используем полносвязные слои с BatchNorm и Dropout.
    """

    # (кол-во уникальных значений, размерность embedding)
    CAT_CONFIGS = [
        (2, 2),    # gender: M/F
        (15, 8),   # category: 14 типов магазинов + запас
    ]

    def __init__(self, num_numerical=9, hidden=256, dropout=0.3):
        super().__init__()

        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=card, embedding_dim=dim)
            for card, dim in self.CAT_CONFIGS
        ])

        total_emb_dim = sum(d for _, d in self.CAT_CONFIGS)  # 2 + 8 = 10
        input_dim = num_numerical + total_emb_dim             # 9 + 10 = 19

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden // 2, hidden // 4),
            nn.BatchNorm1d(hidden // 4),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),

            nn.Linear(hidden // 4, 1),
        )

    def forward(self, x_num, x_cat):
        # Embedding для каждого категориального признака
        emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        # Склеиваем числовые признаки и embedding'и
        x = torch.cat([x_num] + emb_list, dim=1)
        return self.network(x).squeeze(-1)
