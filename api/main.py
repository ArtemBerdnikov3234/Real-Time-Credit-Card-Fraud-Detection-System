# api/main.py
import time
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

from api.schemas import (
    TransactionRequest,
    PredictionResponse,
    ExplanationResponse,
    HealthResponse,
)
from src.inference import FraudPredictor

predictor: FraudPredictor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загружаем модель один раз при старте сервера."""
    global predictor
    predictor = FraudPredictor(model_dir="models")
    yield


app = FastAPI(
    title="Fraud Detection API",
    description="Real-time credit card fraud detection service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Проверка состояния сервиса — используется K8s для liveness probe."""
    return HealthResponse(
        status="healthy",
        model_loaded=predictor is not None,
        version="1.0.0",
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(transaction: TransactionRequest):
    """
    Проверка одной транзакции.
    Возвращает решение (fraud/legit), вероятность и уровень риска.
    Время ответа < 50 мс.
    """
    try:
        result = predictor.predict(transaction.model_dump())
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain", response_model=ExplanationResponse)
async def explain(transaction: TransactionRequest):
    """
    Проверка + SHAP-объяснение.
    Оператор видит, какие признаки повлияли на решение.
    Например: 'amt' = +0.85 значит, что сумма сильно указывает на фрод.
    """
    try:
        result = predictor.explain(transaction.model_dump())
        return ExplanationResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
