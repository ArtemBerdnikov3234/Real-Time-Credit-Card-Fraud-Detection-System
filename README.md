# 🛡️ Real-Time Credit Card Fraud Detection System

**Python · PyTorch · XGBoost · FastAPI · MLflow · Docker · Kubernetes · SHAP**

Production-ready система обнаружения мошеннических транзакций в реальном времени — от сырых данных до задеплоенного REST API.

---

## 📊 Результаты

### XGBoost (основная модель)

| Метрика | Default threshold (0.5) | Optimized threshold (0.72) |
|---------|------------------------|---------------------------|
| ROC-AUC | 0.9966 | 0.9966 |
| PR-AUC | 0.8755 | 0.8755 |
| Recall | 92.4% | **89.0%** |
| Precision | 38.7% | **52.9%** |
| F1-score | 0.545 | **0.664** |

### PyTorch FraudNet

| Метрика | Значение |
|---------|----------|
| PR-AUC | 0.82 |
| Recall | 89.0% |
| Precision | 26.9% |

> **Вывод:** XGBoost значительно превосходит нейросеть на табличных данных — это ожидаемый результат,
> подтверждённый бенчмарками ([Grinsztajn et al., 2022](https://arxiv.org/abs/2207.08815)).
> PyTorch модель реализована для демонстрации работы с embedding-слоями и deep learning pipeline.

### Бизнес-метрики

При оптимальном пороге 0.72:
- **TP = ~1,910** пойманных фродовых транзакций
- **FP = ~1,700** ложных блокировок
- Средний фрод = $500, стоимость ложной блокировки = $40
- **Спасено:** ~$955,000 | **Убыток от FP:** ~$68,000
- **Соотношение выгоды: ~14x** — каждый доллар потерь на ложные блокировки спасает $14 от фрода

---

## 🖼️ Демонстрация

### EDA — Распределение фрода по часам
<!-- Скриншот из ноутбука 01_EDA: гистограмма fraud rate по часам -->
![EDA — Fraud Rate by Hour](screenshots/eda_fraud_by_hour.png)

### Важность признаков (XGBoost Feature Importance)
<!-- Скриншот из ноутбука 03_baseline: bar chart важности признаков -->
![Feature Importance](screenshots/feature_importance.png)

### SHAP — Объяснение предсказания
<!-- Скриншот из ноутбука 05_shap: summary plot или force plot -->
![SHAP Summary](screenshots/shap_summary.png)

### SHAP — Объяснение конкретной фродовой транзакции
<!-- Скриншот из ноутбука 05_shap: force plot одной транзакции -->
![SHAP Force Plot](screenshots/shap_force_plot.png)

### FastAPI — Swagger UI
<!-- Скриншот Swagger UI: http://localhost:8000/docs -->
![API Swagger](screenshots/api_swagger.png)

### FastAPI — Ответ /predict
<!-- Скриншот ответа API в Swagger или Postman -->
![API Predict](screenshots/api_predict_response.png)

### MLflow — Эксперименты
<!-- Скриншот MLflow UI: http://localhost:5000 -->
![MLflow Experiments](screenshots/mlflow_experiments.png)

### Streamlit — Дашборд
<!-- Скриншот Streamlit дашборда -->
![Streamlit Dashboard](screenshots/streamlit_dashboard.png)

---

## 📁 Данные

- **Источник:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
- **Объём:** 1.3 млн транзакций (train) + 555K (test)
- **Дисбаланс классов:** 0.58% фрода (соотношение 171:1)
- **Признаки:** сумма, категория магазина, геокоординаты, время, демография

## 🏗️ Архитектура

```
fraud-detection-system/
├── src/                    # Основной код
│   ├── features.py         # Feature engineering (Haversine, datetime, encoding)
│   ├── data_preprocessing.py  # Загрузка, split, масштабирование
│   ├── model.py            # PyTorch FraudNet с embedding-слоями
│   ├── train.py            # Обучение XGBoost + PyTorch, MLflow tracking
│   ├── evaluation.py       # Метрики: PR-AUC, F1, Precision, Recall
│   ├── inference.py        # Inference pipeline + SHAP-объяснения
│   └── utils.py            # Логирование, загрузка данных
├── api/                    # REST API
│   ├── main.py             # FastAPI: /predict, /explain, /health
│   └── schemas.py          # Pydantic-схемы запросов и ответов
├── notebooks/              # Jupyter-ноутбуки с исследованиями
│   ├── 01_EDA.ipynb        # Exploratory Data Analysis
│   ├── 02_features.ipynb   # Feature engineering
│   ├── 03_baseline.ipynb   # XGBoost baseline
│   ├── 04_pytorch.ipynb    # PyTorch FraudNet
│   └── 05_shap.ipynb       # SHAP-объяснения
├── k8s/                    # Kubernetes-манифесты
│   ├── deployment.yaml     # Deployment (2 реплики)
│   ├── service.yaml        # LoadBalancer Service
│   ├── configmap.yaml      # Конфигурация
│   └── hpa.yaml            # HorizontalPodAutoscaler (2→10 подов)
├── models/                 # Сохранённые модели и scaler
├── mlflow/                 # MLflow конфигурация
├── tests/                  # Тесты API
├── app.py                  # Streamlit-дашборд
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 🔧 Ключевые технические решения

### Feature Engineering
- **Haversine distance** — расстояние клиент↔мерчант по координатам
- **Temporal features** — час, день недели, часть суток (ночь = повышенный риск)
- **Label Encoding** категорий + **Embedding layers** в нейросети

### Обработка дисбаланса классов
- `scale_pos_weight` в XGBoost (вес = 171.8)
- `pos_weight` в `BCEWithLogitsLoss` для PyTorch
- Стратифицированный train/test split

### Предотвращение data leakage
- `StandardScaler.fit()` только на train данных
- `transform()` на test — с параметрами из train

### Подбор порога классификации
- Дефолтный порог 0.5 даёт recall=92%, precision=39% — слишком много ложных тревог
- Оптимальный порог 0.72 подобран на precision-recall кривой при target recall ≥ 89%
- Итог: F1 вырос с 0.545 до 0.664, ложные блокировки сократились почти вдвое

### Сравнение моделей
- XGBoost: PR-AUC **0.876** — лидер на табличных данных
- PyTorch FraudNet: PR-AUC **0.82** — embedding-слои для категориальных признаков
- Все эксперименты залогированы в MLflow для воспроизводимости

## 🚀 Быстрый старт

```bash
# 1. Установка зависимостей
pip install -r requirements.txt

# 2. Обучение моделей (или используйте готовые в models/)
python -m src.train

# 3. Запуск API
uvicorn api.main:app --reload

# 4. Запуск Streamlit дашборда
streamlit run app.py

# 5. Запуск через Docker
docker-compose up --build

# 6. Тесты
pytest tests/ -v
```

## 📡 API

### POST /predict
```json
{
  "trans_date_trans_time": "2023-06-15 22:30:00",
  "category": "shopping_net",
  "amt": 1250.00,
  "gender": "M",
  "lat": 40.7128, "long": -74.0060,
  "city_pop": 5000,
  "merch_lat": 33.95, "merch_long": -118.24,
  "dob": "1975-11-20"
}
```

**Ответ:**
```json
{
  "is_fraud": true,
  "fraud_probability": 0.9412,
  "threshold": 0.7164,
  "risk_level": "critical",
  "latency_ms": 12.3
}
```

### POST /explain
Тот же запрос, но ответ включает SHAP-объяснение:
```json
{
  "explanation": {
    "amt": 0.8534,
    "trans_hour": 0.2145,
    "category_enc": 0.1823,
    "geo_distance_km": 0.0912,
    "...": "..."
  },
  "base_value": -5.1234
}
```
