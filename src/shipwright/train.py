"""Train -> evaluate -> log to MLflow -> register -> quality gate -> promote -> export.

Run:  python -m shipwright.train --params params.yaml --out models
Exit code 1 means the new model failed the absolute quality floors (CI should go red).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

import joblib  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from shipwright.data import Dataset, split  # noqa: E402


def build_model(params: dict) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=params["model"]["C"],
                    max_iter=params["model"]["max_iter"],
                    random_state=params["seed"],
                ),
            ),
        ]
    )


def evaluate(model, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
    }


def gate_decision(
    new: dict[str, float], current: dict[str, float] | None, gate: dict
) -> tuple[bool, bool, str]:
    """Return (passes_floors, promote, reason)."""
    if new["roc_auc"] < gate["min_roc_auc"] or new["accuracy"] < gate["min_accuracy"]:
        return False, False, (
            f"below floor (roc_auc={new['roc_auc']} min {gate['min_roc_auc']}, "
            f"accuracy={new['accuracy']} min {gate['min_accuracy']})"
        )
    if current is None:
        return True, True, "no production model yet"
    key = gate["metric"]
    if new[key] >= current[key]:
        return True, True, f"{key} {new[key]} >= production {current[key]}"
    return True, False, f"{key} {new[key]} < production {current[key]}; keeping production"


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def load_production(client: mlflow.MlflowClient, name: str, alias: str):
    try:
        mv = client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None, None
    return mv, mlflow.sklearn.load_model(f"models:/{name}@{alias}")


def export(model, version: str, run_id: str, metrics: dict, ds: Dataset, params: dict, out: Path):
    """Write what the serving container needs: model, metadata, and a drift reference."""
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    np.save(out / "reference.npy", ds.X_train)
    meta = {
        "model_name": params["mlflow"]["registered_model"],
        "model_version": str(version),
        "run_id": run_id,
        "metrics": metrics,
        "feature_names": ds.feature_names,
        "target_names": ds.target_names,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--out", default="models")
    args = ap.parse_args(argv)

    params = yaml.safe_load(Path(args.params).read_text())
    mcfg = params["mlflow"]
    np.random.seed(params["seed"])

    ds = split(params["seed"], params["test_size"])
    mlflow.set_tracking_uri(mcfg["tracking_uri"])
    mlflow.set_experiment(mcfg["experiment"])
    client = mlflow.MlflowClient()

    model = build_model(params).fit(ds.X_train, ds.y_train)
    metrics = evaluate(model, ds.X_test, ds.y_test)

    prod_mv, prod_model = load_production(client, mcfg["registered_model"], mcfg["alias"])
    prod_metrics = evaluate(prod_model, ds.X_test, ds.y_test) if prod_model else None
    passes, promote, reason = gate_decision(metrics, prod_metrics, params["gate"])

    with mlflow.start_run() as run:
        mlflow.log_params({"seed": params["seed"], "test_size": params["test_size"],
                           **{f"model.{k}": v for k, v in params["model"].items()}})
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"git_sha": git_sha(), "gate.passed": passes, "gate.promoted": promote,
                         "gate.reason": reason})
        if not passes:
            print(f"[gate] FAILED: {reason}", file=sys.stderr)
            return 1
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=mcfg["registered_model"],
            signature=infer_signature(ds.X_test, model.predict_proba(ds.X_test)),
        )
        version = info.registered_model_version

    if promote:
        client.set_registered_model_alias(mcfg["registered_model"], mcfg["alias"], version)
        export(model, version, run.info.run_id, metrics, ds, params, Path(args.out))
        print(f"[gate] PROMOTED v{version}: {reason}  metrics={metrics}")
    else:
        export(prod_model, prod_mv.version, prod_mv.run_id, prod_metrics, ds, params,
               Path(args.out))
        print(f"[gate] registered v{version} but KEPT production v{prod_mv.version}: {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
