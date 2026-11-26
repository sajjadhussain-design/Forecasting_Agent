FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" \
    && python -m pip install -r requirements.txt

COPY src/ ./src/
COPY data/Onion_Model_Ready_Dataset_Chronos2_2026-10-26_Interpolated_Metric_Quintal.csv \
     data/Onion_Daily_Price_Forecasting_Dataset_2022-01-01_to_2026-10-25.csv \
     data/Onion_AP_Monthly_Dataset_with_Prices_2022-01_to_2026-10.csv \
     data/District_Wise_Average_Onions_2020-01-01_to_2026-11-03.csv \
     data/District_Wise_Average_Onions_Chronos2_180day_forecast.csv \
     ./data/

RUN useradd --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app/.cache

USER app

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "main:app", "--app-dir", "/app/src/api", "--host", "0.0.0.0", "--port", "8000"]
