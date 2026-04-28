# api/schemas.py
from pydantic import BaseModel, Field
from typing import Optional, Dict


class TransactionRequest(BaseModel):
    """Входные данные транзакции — то же, что приходит от платёжной системы."""

    trans_date_trans_time: str = Field(..., example="2023-06-15 14:30:00")
    merchant: str = Field("unknown", example="fraud_Kirlin and Sons")
    category: str = Field(..., example="shopping_net")
    amt: float = Field(..., example=152.50)
    gender: str = Field(..., example="M")
    lat: float = Field(..., example=40.7128)
    long: float = Field(..., example=-74.0060)
    city_pop: int = Field(..., example=850000)
    merch_lat: float = Field(..., example=40.7580)
    merch_long: float = Field(..., example=-73.9855)
    dob: str = Field(..., example="1985-03-20")

    # Поля ниже не используются моделью, но могут прийти от клиента
    cc_num: Optional[int] = None
    first: Optional[str] = None
    last: Optional[str] = None
    street: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    zip: Optional[int] = None
    job: Optional[str] = None
    trans_num: Optional[str] = None
    unix_time: Optional[int] = None


class PredictionResponse(BaseModel):
    """Ответ API на запрос проверки транзакции."""

    is_fraud: bool
    fraud_probability: float
    threshold: float
    risk_level: str
    latency_ms: float


class ExplanationResponse(PredictionResponse):
    """Расширенный ответ с SHAP-объяснением решения."""

    explanation: Dict[str, float]
    base_value: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
