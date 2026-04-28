# mlflow/config.py
import mlflow

TRACKING_URI = "file:./mlruns"
EXPERIMENT_NAME = "fraud-detection"


def setup_mlflow():
    """Инициализация MLflow — вызывать перед обучением."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    return mlflow
