import json

import pytest
from fastapi.testclient import TestClient

from shipwright.serve import create_app


@pytest.fixture(scope="module")
def client(model_dir, tmp_path_factory):
    log = tmp_path_factory.mktemp("logs") / "pred.jsonl"
    with TestClient(create_app(str(model_dir), str(log))) as c:
        c.log_path = log
        yield c


def rows(dataset, n):
    feats = dataset.feature_names
    return [dict(zip(feats, map(float, r), strict=True)) for r in dataset.X_test[:n]]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_version"] == "1"


def test_predict_matches_labels(client, dataset):
    r = client.post("/predict", json={"instances": rows(dataset, 50)})
    assert r.status_code == 200
    preds = [p["label"] for p in r.json()["predictions"]]
    acc = sum(int(a == b) for a, b in zip(preds, dataset.y_test[:50], strict=True)) / 50
    assert acc >= 0.9
    assert all(0 <= p["probability"] <= 1 for p in r.json()["predictions"])


def test_predictions_are_logged_for_drift(client, dataset):
    client.post("/predict", json={"instances": rows(dataset, 3)})
    lines = client.log_path.read_text().strip().splitlines()
    assert len(lines) >= 3 and len(json.loads(lines[-1])["x"]) == 30


def test_missing_feature_is_422(client, dataset):
    bad = rows(dataset, 1)[0]
    bad.pop("mean radius")
    r = client.post("/predict", json={"instances": [bad]})
    assert r.status_code == 422 and "mean radius" in r.text


def test_empty_and_non_numeric_are_422(client, dataset):
    assert client.post("/predict", json={"instances": []}).status_code == 422
    bad = rows(dataset, 1)[0]
    bad["mean radius"] = "big"
    assert client.post("/predict", json={"instances": [bad]}).status_code == 422


def test_metrics_exposed(client):
    body = client.get("/metrics").text
    assert "shipwright_requests_total" in body and "shipwright_model_version" in body
