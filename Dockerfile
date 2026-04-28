FROM python:3.11-slim

WORKDIR /app

# Системные зависимости для numpy/scipy
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем код и модели
COPY src/ src/
COPY api/ api/
COPY models/ models/

EXPOSE 8000

# Запуск FastAPI через uvicorn
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
