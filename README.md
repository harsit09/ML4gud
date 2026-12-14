# ML4gud: Shipwright

A small but complete MLOps proof: **train → track → register → gate → package → serve → test → monitor**,
proven end to end by one command:

```bash
make all
```

`make all` succeeds only if every stage below works, including a real Docker container answering real requests.

The model is deliberately simple (scaled logistic regression on scikit-learn's bundled breast-cancer
dataset, so nothing needs downloading). The point of the project is the machinery around the model,
and that machinery doesn't care which model sits inside it.

---

## Quick start

Requires Python 3.12+, Docker and `make`.

```bash
make all                 # full pipeline, ~1-2 min on first run (installs deps)
make serve               # run the API locally with reload on :8080
docker compose up --build            # API in Docker on :8080
docker compose --profile ui up       # + MLflow UI on :5000
make mlflow-ui           # or the MLflow UI without Docker
```

```bash
curl localhost:8080/health
curl localhost:8080/schema                     # the 30 feature names /predict expects
curl -X POST localhost:8080/predict -H 'content-type: application/json' \
  -d '{"instances":[{"mean radius":14.1, "...": "all 30 features"}]}'
curl localhost:8080/metrics                    # Prometheus
```

---

## What each step does, and why

| # | Step | Where | Purpose | Goal / what "working" means |
|---|------|-------|---------|-----------------------------|
| 1 | **Config-driven, reproducible training** | `params.yaml`, `src/shipwright/data.py`, `train.py` | Every knob (seed, split, hyper-params, gate thresholds) lives in one file; data is validated before training (shape, NaN/inf, label set, class balance). | Same code + same params ⇒ identical metrics (tested). |
| 2 | **Experiment tracking** | MLflow, `sqlite:///mlflow.db` | Each run logs params, metrics, git SHA and the gate decision. | You can answer "which run produced the model in prod, and with what settings?" |
| 3 | **Model registry + quality gate** | `train.py: gate_decision` | A new model is registered, then promoted to the `@production` alias only if it (a) clears absolute floors (ROC-AUC ≥ 0.97, accuracy ≥ 0.93) and (b) is at least as good as the current production model **on the same test set**. | Bad models can't reach production. Below-floor ⇒ exit 1 (CI goes red); worse-than-prod ⇒ registered but not promoted. |
| 4 | **Export for serving** | `models/` | The production model is exported as `model.joblib` + `metadata.json` (version, metrics, feature names, git SHA) + `reference.npy` (training inputs for drift). | The serving image needs no MLflow, so it stays small and starts fast. |
| 5 | **Serving API** | `src/shipwright/serve.py` (FastAPI) | `/predict` validates inputs (missing/unknown features, non-numbers, empty or >1000-row batches ⇒ HTTP 422), returns label + probability + model version. `/health`, `/schema`, `/metrics`. Every prediction's inputs are logged to `logs/predictions.jsonl`. | Clients get clear errors, and every answer can be traced to a model version. |
| 6 | **Observability** | `/metrics` | Prometheus counters for requests (ok/invalid) and predictions per class, a latency histogram, and the loaded model version. | Can be scraped by Prometheus/Grafana as is. |
| 7 | **Containerisation** | `Dockerfile`, `docker-compose.yml` | Small image with dependencies in their own cached layer, runs as non-root (UID 1000), Docker `HEALTHCHECK`, 2 uvicorn workers. Compose adds a persistent log volume and an optional MLflow UI. | `docker run` gives a healthy, production-shaped service. |
| 8 | **Tests** | `tests/` (17 tests) | Data checks, reproducibility, gate logic (promote / keep / block), API behaviour including 422s and prediction logging, PSI maths. | Logic errors are caught before anything gets built. |
| 9 | **Container smoke test** | `scripts/smoke_test.py`, `make smoke` | Starts the **real image**, sends all 114 held-out rows through HTTP, checks accuracy ≥ floor, checks 422 handling and `/metrics`, and waits for Docker to report the container `healthy`. | Proves the shipped artefact works, not just the Python code. |
| 10 | **Drift monitoring** | `src/shipwright/drift.py`, `make drift-demo` | Population Stability Index per feature, comparing live inputs with training data. The demo sends normal traffic (must stay quiet) and then traffic scaled ×2.5 (must alarm). | Monitoring is shown to have no false alarm *and* to catch real shift. `make drift` checks real logged traffic (needs ≥ 200 rows). |
| 11 | **CI** | `.github/workflows/ci.yml` | Every push/PR runs `make all` on GitHub Actions and uploads the model metadata, drift reports and MLflow DB as artifacts. | `main` is always deployable. |

### Make targets

| Target | Does |
|---|---|
| `make all` | setup → lint → train (+gate) → test → build → smoke → drift-demo |
| `make train` | one training run through the gate |
| `make test` / `make lint` | pytest / ruff |
| `make build` | Docker image `shipwright:latest` (`BASE_IMAGE=` to override the base) |
| `make smoke` | run the container and test it over HTTP |
| `make drift` | drift report on real logged traffic → `reports/drift.json` |
| `make clean` | remove MLflow DB, artefacts, logs, reports, exported model |

### Try the gate yourself

```bash
sed -i 's/C: 1.0 /C: 0.002/' params.yaml && make train   # weaker model -> registered, production KEPT
sed -i 's/C: 0.002/C: 0.00001/' params.yaml && make train # far worse -> FAILED floor, exit 1
git checkout params.yaml
```

---

## Layout

```
params.yaml                 all run configuration
src/shipwright/data.py      load, validate, split
src/shipwright/train.py     train, evaluate, MLflow log/register, gate, export
src/shipwright/serve.py     FastAPI app + Prometheus metrics + prediction log
src/shipwright/drift.py     PSI drift detection (library + CLI)
scripts/smoke_test.py       black-box test of a running container
scripts/send_traffic.py     synthetic (optionally shifted) traffic generator
tests/                      pytest suite
Dockerfile, docker-compose.yml, Makefile, .github/workflows/ci.yml
```

## Next steps (not built yet)

- Push the image to a registry (GHCR) from CI and deploy it (Cloud Run / Fly.io / a k8s manifest).
- Swap in a real dataset and model; the gate, serving and monitoring stay the same.
- Schedule `make drift` and trigger retraining when it alarms.
- Shadow or canary deployment: serve two model versions and compare them.
