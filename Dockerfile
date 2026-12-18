FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FLASK_HOST=0.0.0.0 \
    FLASK_PORT=5000 \
    EMAIL_COOLDOWN_SECONDS=600

WORKDIR /app

# Runtime libraries required by OpenCV.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install -r requirements.txt

COPY . .

# Persist the receiver email saved from the UI:
# /app/data/alert_settings.json
RUN useradd --create-home --shell /usr/sbin/nologin appuser && \
    mkdir -p /app/data && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 5000

# Mount this path to a PersistentVolumeClaim in Kubernetes so the UI-saved
# receiver email remains available after Pod recreation.
VOLUME ["/app/data"]

CMD ["python", "app.py"]