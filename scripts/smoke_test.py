"""Smoke test against a RUNNING server (the real container in `make smoke`).

Checks: health, schema, correct predictions on held-out data, input validation, metrics.
Usage: python scripts/smoke_test.py --url http://localhost:8080
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

import yaml

from shipwright.data import split


def call(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def wait_healthy(url: str, timeout: float) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            status, body = call(f"{url}/health")
            if status == 200:
                return json.loads(body)
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(1)
    raise SystemExit(f"FAIL: {url}/health not healthy after {timeout}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--timeout", type=float, default=60)
    args = ap.parse_args()
    url = args.url.rstrip("/")

    health = wait_healthy(url, args.timeout)
    print(f"ok  /health -> model v{health['model_version']}")

    _, body = call(f"{url}/schema")
    features = json.loads(body)["features"]
    assert len(features) == 30, features
    print(f"ok  /schema -> {len(features)} features")

    p = yaml.safe_load(open(args.params))
    ds = split(p["seed"], p["test_size"])
    instances = [dict(zip(features, map(float, row), strict=True)) for row in ds.X_test]
    status, body = call(f"{url}/predict", "POST", {"instances": instances})
    assert status == 200, (status, body)
    preds = [x["label"] for x in json.loads(body)["predictions"]]
    acc = sum(int(a == b) for a, b in zip(preds, ds.y_test, strict=True)) / len(preds)
    assert acc >= p["gate"]["min_accuracy"], f"accuracy through the API too low: {acc:.3f}"
    print(f"ok  /predict -> {len(preds)} held-out rows, accuracy {acc:.3f}")

    status, body = call(f"{url}/predict", "POST", {"instances": [{"mean radius": 1.0}]})
    assert status == 422, (status, body)
    status, _ = call(f"{url}/predict", "POST", {"instances": []})
    assert status == 422, status
    print("ok  /predict rejects malformed input with 422")

    _, body = call(f"{url}/metrics")
    assert "shipwright_requests_total" in body and "shipwright_predict_latency_seconds" in body
    print("ok  /metrics exposes Prometheus counters")
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
