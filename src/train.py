# src/train.py
import os
import time
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import xgboost as xgb
import mlflow
import mlflow.sklearn
import mlflow.pytorch
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.data_preprocessing import load_and_prepare, save_scaler
from src.model import FraudNet, FraudDataset
from src.evaluation import evaluate_model
from src.utils import get_logger

logger = get_logger("train")


def find_optimal_threshold(y_true, y_scores, target_recall=0.89):
    """
    Подбираем порог классификации так, чтобы recall >= target_recall
    и precision при этом была максимальной.
    Дефолтный порог 0.5 даёт слишком агрессивный recall и низкий precision.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)

    # Берём только точки где recall достаточно высокий
    mask = recalls[:-1] >= target_recall
    if mask.sum() == 0:
        return 0.5

    # Из подходящих выбираем с лучшим precision
    best_idx = np.where(mask)[0][np.argmax(precisions[:-1][mask])]
    return float(thresholds[best_idx])


def train_xgboost(X_train, y_train, X_test, y_test, feature_names):
    """Обучение XGBoost baseline с логированием в MLflow."""

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    spw = neg / pos

    params = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.1,
        "scale_pos_weight": float(spw),
        "eval_metric": "aucpr",
        "random_state": 42,
        "n_jobs": -1,
    }

    with mlflow.start_run(run_name="xgboost_baseline"):
        mlflow.log_params(params)

        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=50,
        )

        # Метрики при дефолтном пороге
        results = evaluate_model(model, X_test, y_test, "XGBoost")
        mlflow.log_metrics({k: v for k, v in results.items() if k != "model"})

        # Подбор оптимального порога
        y_proba = model.predict_proba(X_test)[:, 1]
        threshold = find_optimal_threshold(y_test, y_proba, target_recall=0.89)
        y_pred_opt = (y_proba >= threshold).astype(int)

        opt_metrics = {
            "opt_threshold": round(threshold, 4),
            "opt_precision": round(precision_score(y_test, y_pred_opt), 4),
            "opt_recall": round(recall_score(y_test, y_pred_opt), 4),
            "opt_f1": round(f1_score(y_test, y_pred_opt), 4),
        }
        mlflow.log_metrics(opt_metrics)
        logger.info(f"Optimal threshold: {threshold:.4f}, metrics: {opt_metrics}")

        # Сохранение артефактов
        mlflow.sklearn.log_model(model, "model")
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/xgboost_baseline.pkl")
        joblib.dump(threshold, "models/xgboost_threshold.pkl")

    return model, threshold


def train_pytorch(X_train, y_train, X_test, y_test,
                  epochs=15, batch_size=2048, lr=1e-3):
    """Обучение PyTorch FraudNet с логированием в MLflow."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    train_ds = FraudDataset(X_train, y_train)
    test_ds = FraudDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size,
                             shuffle=False, num_workers=0)

    model = FraudNet(num_numerical=9, hidden=128, dropout=0.3).to(device)

    # pos_weight компенсирует дисбаланс классов в loss-функции
    pos = y_train.sum()
    neg = len(y_train) - pos
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=3, factor=0.5
    )

    with mlflow.start_run(run_name="pytorch_fraudnet"):
        mlflow.log_params({
            "epochs": epochs, "batch_size": batch_size, "lr": lr,
            "hidden": 128, "dropout": 0.3, "architecture": "FraudNet",
        })

        for epoch in range(epochs):
            # --- Train ---
            model.train()
            train_loss = 0.0
            for x_num, x_cat, targets in train_loader:
                x_num = x_num.to(device)
                x_cat = x_cat.to(device)
                targets = targets.to(device)

                optimizer.zero_grad()
                logits = model(x_num, x_cat)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(targets)

            train_loss /= len(train_ds)

            # --- Validation ---
            model.eval()
            all_logits, all_targets = [], []
            val_loss = 0.0

            with torch.no_grad():
                for x_num, x_cat, targets in test_loader:
                    x_num = x_num.to(device)
                    x_cat = x_cat.to(device)
                    targets = targets.to(device)

                    logits = model(x_num, x_cat)
                    val_loss += criterion(logits, targets).item() * len(targets)
                    all_logits.append(logits.cpu())
                    all_targets.append(targets.cpu())

            val_loss /= len(test_ds)
            scheduler.step(val_loss)

            y_proba = torch.sigmoid(torch.cat(all_logits)).numpy()
            y_true = torch.cat(all_targets).numpy()
            pr_auc = average_precision_score(y_true, y_proba)

            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "pr_auc": pr_auc,
            }, step=epoch)

            logger.info(
                f"Epoch {epoch+1}/{epochs} — "
                f"train_loss: {train_loss:.4f}, val_loss: {val_loss:.4f}, "
                f"PR-AUC: {pr_auc:.4f}"
            )

        # Финальная оценка с оптимальным порогом
        threshold = find_optimal_threshold(y_true, y_proba, target_recall=0.89)
        y_pred = (y_proba >= threshold).astype(int)

        final_metrics = {
            "final_pr_auc": round(pr_auc, 4),
            "final_threshold": round(threshold, 4),
            "final_precision": round(precision_score(y_true, y_pred), 4),
            "final_recall": round(recall_score(y_true, y_pred), 4),
            "final_f1": round(f1_score(y_true, y_pred), 4),
        }
        mlflow.log_metrics(final_metrics)
        logger.info(f"Final metrics: {final_metrics}")

        # Сохранение
        os.makedirs("models", exist_ok=True)
        torch.save(model.state_dict(), "models/fraudnet.pth")
        joblib.dump(threshold, "models/fraudnet_threshold.pkl")
        mlflow.pytorch.log_model(model, "model")

    return model, threshold


if __name__ == "__main__":
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("fraud-detection")

    data = load_and_prepare(
        train_path="data/raw/fraudTrain.csv",
        test_path="data/raw/fraudTest.csv",
    )
    save_scaler(data["scaler"], "models/scaler.pkl")

    logger.info("=" * 60)
    logger.info("Training XGBoost...")
    xgb_model, xgb_thr = train_xgboost(
        data["X_train"], data["y_train"],
        data["X_test"], data["y_test"],
        data["feature_names"],
    )

    logger.info("=" * 60)
    logger.info("Training PyTorch FraudNet...")
    pt_model, pt_thr = train_pytorch(
        data["X_train"], data["y_train"],
        data["X_test"], data["y_test"],
    )
