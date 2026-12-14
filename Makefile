# One command proves the whole loop:  make all
#   setup -> lint -> train (+gate) -> test -> docker build -> container smoke test -> drift demo
SHELL := /bin/bash
PY ?= .venv/bin/python
IMAGE ?= shipwright:latest
PORT ?= 8080
CONTAINER ?= shipwright-smoke
BASE_IMAGE ?= python:3.13-slim
DOCKER_BUILD_FLAGS ?=
export PYTHONPATH := src
export MLFLOW_DISABLE_TELEMETRY := true

.PHONY: all setup lint test train build smoke drift drift-demo serve mlflow-ui clean

all: setup lint train test build smoke drift-demo
	@echo "==> make all: EVERYTHING PASSED"

setup:
	@if [ "$(PY)" = ".venv/bin/python" ] && [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
	$(PY) -m pip install -q -r requirements-dev.txt

lint:
	$(PY) -m ruff check src tests scripts

train:
	$(PY) -m shipwright.train --params params.yaml --out models

test:
	$(PY) -m pytest -q

build:
	docker build $(DOCKER_BUILD_FLAGS) --build-arg BASE_IMAGE=$(BASE_IMAGE) -t $(IMAGE) .

# Start the real image, hit it with real requests, always clean up.
smoke:
	@rm -rf logs && mkdir -p logs && chmod 777 logs
	-@docker rm -f $(CONTAINER) >/dev/null 2>&1
	docker run -d --name $(CONTAINER) -p $(PORT):8080 -v $(CURDIR)/logs:/app/logs $(IMAGE)
	@$(PY) scripts/smoke_test.py --url http://localhost:$(PORT) \
		|| (docker logs $(CONTAINER); docker rm -f $(CONTAINER) >/dev/null; exit 1)
	@for i in $$(seq 1 30); do s=$$(docker inspect -f '{{.State.Health.Status}}' $(CONTAINER)); \
		[ "$$s" = healthy ] && break; sleep 1; done; echo "docker HEALTHCHECK: $$s"; \
		[ "$$s" = healthy ] || (docker rm -f $(CONTAINER) >/dev/null; exit 1)
	@docker rm -f $(CONTAINER) >/dev/null

drift:
	$(PY) -m shipwright.drift --log logs/predictions.jsonl --report reports/drift.json

# Proves monitoring works both ways, against the real container:
#   traffic that looks like training data -> must NOT flag drift
#   traffic scaled x2.5                   -> MUST flag drift
drift-demo:
	@rm -rf logs && mkdir -p logs && chmod 777 logs
	-@docker rm -f $(CONTAINER) >/dev/null 2>&1
	@docker run -d --name $(CONTAINER) -p $(PORT):8080 -v $(CURDIR)/logs:/app/logs $(IMAGE) >/dev/null
	@$(PY) scripts/smoke_test.py --url http://localhost:$(PORT) >/dev/null; rm -f logs/predictions.jsonl
	@$(PY) scripts/send_traffic.py --url http://localhost:$(PORT) --n 400 --shift 0
	@$(PY) -m shipwright.drift --report reports/drift_normal.json --fail-on-drift \
		|| (docker rm -f $(CONTAINER) >/dev/null; echo "FAIL: false drift alarm"; exit 1)
	@$(PY) scripts/send_traffic.py --url http://localhost:$(PORT) --n 800 --shift 1.5
	@if $(PY) -m shipwright.drift --report reports/drift_shifted.json --fail-on-drift; then \
		docker rm -f $(CONTAINER) >/dev/null; echo "FAIL: shifted traffic not detected"; exit 1; fi
	@docker rm -f $(CONTAINER) >/dev/null
	@echo "drift monitoring OK: quiet on normal traffic, alarms on shifted traffic"

serve:
	$(PY) -m uvicorn shipwright.serve:app --port $(PORT) --reload

mlflow-ui:
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

clean:
	rm -rf mlflow.db mlartifacts mlruns logs reports .pytest_cache .ruff_cache
	find models -type f ! -name .gitkeep -delete
