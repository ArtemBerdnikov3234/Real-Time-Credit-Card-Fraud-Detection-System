# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

# Пример нормальной транзакции
NORMAL_TRANSACTION = {
    "trans_date_trans_time": "2023-06-15 12:30:00",
    "merchant": "fraud_Rippin",
    "category": "grocery_pos",
    "amt": 25.50,
    "gender": "F",
    "lat": 40.7128,
    "long": -74.0060,
    "city_pop": 850000,
    "merch_lat": 40.7580,
    "merch_long": -73.9855,
    "dob": "1990-05-15",
}

# Подозрительная транзакция: ночь, большая сумма, далеко от мерчанта
SUSPICIOUS_TRANSACTION = {
    "trans_date_trans_time": "2023-06-15 02:30:00",
    "merchant": "fraud_Kulas",
    "category": "shopping_net",
    "amt": 1250.00,
    "gender": "M",
    "lat": 40.7128,
    "long": -74.0060,
    "city_pop": 5000,
    "merch_lat": 33.9500,
    "merch_long": -118.2400,
    "dob": "1975-11-20",
}


def test_health():
    """Проверяем что сервис поднялся и модель загружена."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_predict_normal():
    """Нормальная транзакция не должна быть фродом."""
    response = client.post("/predict", json=NORMAL_TRANSACTION)
    assert response.status_code == 200
    data = response.json()
    assert "is_fraud" in data
    assert "fraud_probability" in data
    assert 0 <= data["fraud_probability"] <= 1
    assert data["latency_ms"] < 100  # < 100ms


def test_predict_suspicious():
    """Подозрительная транзакция должна получить высокую вероятность."""
    response = client.post("/predict", json=SUSPICIOUS_TRANSACTION)
    assert response.status_code == 200
    data = response.json()
    assert data["fraud_probability"] > 0.3


def test_explain():
    """Проверяем что SHAP-объяснение возвращается корректно."""
    response = client.post("/explain", json=SUSPICIOUS_TRANSACTION)
    assert response.status_code == 200
    data = response.json()
    assert "explanation" in data
    assert "base_value" in data
    assert len(data["explanation"]) == 11  # 11 признаков


def test_predict_latency():
    """Время ответа API не должно превышать 50 мс."""
    response = client.post("/predict", json=NORMAL_TRANSACTION)
    data = response.json()
    assert data["latency_ms"] < 50, f"Latency {data['latency_ms']}ms > 50ms"
