# app.py — Streamlit-дашборд для демонстрации
import streamlit as st
import pandas as pd
import numpy as np
import json
import requests

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
)

API_URL = "http://localhost:8000"

st.title("🛡️ Fraud Detection System")
st.markdown("Система обнаружения мошеннических транзакций в реальном времени")

# --- Боковая панель: ввод транзакции ---
st.sidebar.header("Параметры транзакции")

trans_date = st.sidebar.text_input("Дата и время", "2023-06-15 22:30:00")
category = st.sidebar.selectbox("Категория", [
    "shopping_net", "grocery_pos", "misc_net", "gas_transport",
    "shopping_pos", "misc_pos", "food_dining", "entertainment",
    "health_fitness", "travel", "kids_pets", "home",
    "personal_care", "grocery_net",
])
amt = st.sidebar.number_input("Сумма ($)", min_value=0.01, value=450.0, step=10.0)
gender = st.sidebar.selectbox("Пол", ["M", "F"])
dob = st.sidebar.text_input("Дата рождения", "1985-03-20")
city_pop = st.sidebar.number_input("Население города", value=50000, step=1000)

col1, col2 = st.sidebar.columns(2)
with col1:
    lat = st.number_input("Lat клиента", value=40.71, format="%.4f")
    merch_lat = st.number_input("Lat мерчанта", value=33.95, format="%.4f")
with col2:
    lng = st.number_input("Long клиента", value=-74.01, format="%.4f")
    merch_long = st.number_input("Long мерчанта", value=-118.24, format="%.4f")

transaction = {
    "trans_date_trans_time": trans_date,
    "merchant": "demo_merchant",
    "category": category,
    "amt": amt,
    "gender": gender,
    "lat": lat,
    "long": lng,
    "city_pop": city_pop,
    "merch_lat": merch_lat,
    "merch_long": merch_long,
    "dob": dob,
}

# --- Кнопки ---
col_btn1, col_btn2 = st.columns(2)

with col_btn1:
    predict_clicked = st.button("🔍 Проверить транзакцию", use_container_width=True)

with col_btn2:
    explain_clicked = st.button("🧠 Проверить + объяснение", use_container_width=True)

# --- Результаты ---
if predict_clicked or explain_clicked:
    endpoint = "/explain" if explain_clicked else "/predict"

    try:
        resp = requests.post(f"{API_URL}{endpoint}", json=transaction, timeout=5)
        result = resp.json()

        # Решение
        if result["is_fraud"]:
            st.error(f"🚨 FRAUD DETECTED — вероятность {result['fraud_probability']:.1%}")
        else:
            st.success(f"✅ Транзакция легитимна — вероятность фрода {result['fraud_probability']:.1%}")

        # Детали
        c1, c2, c3 = st.columns(3)
        c1.metric("Вероятность фрода", f"{result['fraud_probability']:.1%}")
        c2.metric("Уровень риска", result["risk_level"].upper())
        c3.metric("Время ответа", f"{result['latency_ms']} мс")

        # SHAP-объяснение
        if explain_clicked and "explanation" in result:
            st.subheader("📊 SHAP-объяснение решения")
            st.markdown("Положительные значения → признак указывает на фрод. "
                        "Отрицательные → на легитимную транзакцию.")

            explanation = result["explanation"]
            feat_names = list(explanation.keys())
            feat_values = list(explanation.values())

            colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in feat_values]

            chart_data = pd.DataFrame({
                "Признак": feat_names,
                "SHAP value": feat_values,
            })

            st.bar_chart(chart_data.set_index("Признак"), color="#4a90d9")

    except requests.exceptions.ConnectionError:
        st.warning("⚠️ API недоступен. Запустите: `docker-compose up` или "
                   "`uvicorn api.main:app --reload`")
    except Exception as e:
        st.error(f"Ошибка: {e}")

# --- Информация внизу ---
st.markdown("---")
st.markdown(
    "**Стек:** Python · PyTorch · XGBoost · FastAPI · MLflow · Docker · Kubernetes · SHAP"
)
