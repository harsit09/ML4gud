"""FastAPI model server.

Endpoints
  GET  /health   liveness + which model version is loaded
  GET  /schema   the exact feature names /predict expects
  POST /predict  {"instances": [{"mean radius": 14.1, ...}, ...]}
  GET  /metrics  Prometheus metrics

Config (env): MODEL_DIR (default "models"), PREDICTION_LOG (default "logs/predictions.jsonl";
set to "" to disable). Logged inputs feed the drift check.
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

log = logging.getLogger("shipwright")

PREDICTIONS = Counter("shipwright_predictions_total", "Predictions served", ["label"])
REQUESTS = Counter("shipwright_requests_total", "Predict requests", ["status"])
LATENCY = Histogram("shipwright_predict_latency_seconds", "Predict latency")
MODEL_VERSION = Gauge("shipwright_model_version", "Loaded model version")

MAX_BATCH = 1000


class PredictRequest(BaseModel):
    instances: list[dict[str, float]] = Field(..., min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    label: int
    label_name: str
    probability: float


class PredictResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


class ModelBundle:
    def __init__(self, model_dir: Path):
        self.model = joblib.load(model_dir / "model.joblib")
        self.meta = json.loads((model_dir / "metadata.json").read_text())
        self.features: list[str] = self.meta["feature_names"]
        self.targets: list[str] = self.meta["target_names"]
        self.version: str = self.meta["model_version"]

    def to_matrix(self, instances: list[dict[str, float]]) -> np.ndarray:
        expected = set(self.features)
        for i, row in enumerate(instances):
            missing, extra = expected - row.keys(), row.keys() - expected
            if missing or extra:
                raise HTTPException(
                    422,
                    detail={"instance": i, "missing": sorted(missing), "unexpected": sorted(extra)},
                )
        X = np.array([[row[f] for f in self.features] for row in instances], dtype=float)
        if not np.isfinite(X).all():
            raise HTTPException(422, detail="inputs must be finite numbers")
        return X


class PredictionLogger:
    def __init__(self, path: str):
        self.path = Path(path) if path else None
        self.lock = Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, X: np.ndarray, proba: np.ndarray, version: str) -> None:
        if not self.path:
            return
        ts = time.time()
        lines = "".join(
            json.dumps({"ts": ts, "model_version": version, "x": x.tolist(), "p": float(p)}) + "\n"
            for x, p in zip(X, proba, strict=True)
        )
        try:
            with self.lock, self.path.open("a") as fh:
                fh.write(lines)
        except OSError as exc:  # logging must never take down serving
            log.warning("prediction log write failed: %s", exc)


def create_app(model_dir: str | None = None, prediction_log: str | None = None) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        bundle = ModelBundle(Path(model_dir or os.getenv("MODEL_DIR", "models")))
        state["bundle"] = bundle
        state["logger"] = PredictionLogger(
            prediction_log
            if prediction_log is not None
            else os.getenv("PREDICTION_LOG", "logs/predictions.jsonl")
        )
        MODEL_VERSION.set(float(bundle.version))
        log.info("loaded model v%s", bundle.version)
        yield

    app = FastAPI(title="Shipwright", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        b: ModelBundle = state["bundle"]
        return {"status": "ok", "model_version": b.version, "metrics": b.meta["metrics"]}

    @app.get("/schema")
    def schema():
        b: ModelBundle = state["bundle"]
        return {"features": b.features, "targets": b.targets}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        b: ModelBundle = state["bundle"]
        start = time.perf_counter()
        try:
            X = b.to_matrix(req.instances)
        except HTTPException:
            REQUESTS.labels("invalid").inc()
            raise
        proba = b.model.predict_proba(X)[:, 1]
        labels = (proba >= 0.5).astype(int)
        LATENCY.observe(time.perf_counter() - start)
        REQUESTS.labels("ok").inc()
        for lbl in labels:
            PREDICTIONS.labels(b.targets[lbl]).inc()
        state["logger"].write(X, proba, b.version)
        return PredictResponse(
            model_version=b.version,
            predictions=[
                Prediction(label=int(lb), label_name=b.targets[lb], probability=round(float(p), 4))
                for lb, p in zip(labels, proba, strict=True)
            ],
        )

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
