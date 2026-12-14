# Serving image: only the runtime deps + the exported production model. No MLflow inside.
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    MODEL_DIR=/app/models \
    PREDICTION_LOG=/app/logs/predictions.jsonl

WORKDIR /app

# Dependencies first, so code changes don't bust this layer.
COPY requirements.txt .
RUN python -m pip install -r requirements.txt

COPY src/ src/
COPY models/model.joblib models/metadata.json models/

# Run as a non-root user (numeric UID works on any base image).
RUN python -c "import os; os.makedirs('/app/logs', exist_ok=True); os.chown('/app/logs', 1000, 1000)"
USER 1000

EXPOSE 8080
HEALTHCHECK --interval=5s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2).status == 200 else 1)"

CMD ["python", "-m", "uvicorn", "shipwright.serve:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]
