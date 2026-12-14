"""Input-drift detection with the Population Stability Index (PSI).

PSI compares how a feature is distributed in live traffic against the training data.
Rule of thumb: < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant shift.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-6


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    # Bin edges from reference quantiles, so each reference bin holds ~equal mass.
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_frac = np.histogram(reference, edges)[0] / len(reference) + EPS
    cur_frac = np.histogram(current, edges)[0] / max(len(current), 1) + EPS
    return float(np.sum((cur_frac - ref_frac) * np.log(cur_frac / ref_frac)))


def drift_report(
    reference: np.ndarray, current: np.ndarray, feature_names: list[str], threshold: float
) -> dict:
    scores = {
        name: round(psi(reference[:, i], current[:, i]), 4) for i, name in enumerate(feature_names)
    }
    drifted = sorted((n for n, s in scores.items() if s > threshold), key=lambda n: -scores[n])
    return {
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "threshold": threshold,
        "drifted_features": drifted,
        "drift_detected": bool(drifted),
        "psi": scores,
    }


def load_logged_inputs(path: str) -> np.ndarray:
    import json

    rows = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line)["x"])
    return np.asarray(rows, dtype=float)


def main(argv: list[str] | None = None) -> int:
    """CLI: compare logged live inputs against the training reference and write a JSON report."""
    import argparse
    import json
    from pathlib import Path

    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--report", default="reports/drift.json")
    ap.add_argument("--min-samples", type=int, default=200)
    ap.add_argument("--fail-on-drift", action="store_true")
    args = ap.parse_args(argv)

    threshold = yaml.safe_load(Path(args.params).read_text())["drift"]["psi_threshold"]
    meta = json.loads((Path(args.model_dir) / "metadata.json").read_text())
    reference = np.load(Path(args.model_dir) / "reference.npy")
    if not Path(args.log).exists():
        print(f"[drift] no prediction log at {args.log}; nothing to check")
        return 0
    current = load_logged_inputs(args.log)
    if len(current) < args.min_samples:
        print(f"[drift] only {len(current)} logged rows (< {args.min_samples}); skipping")
        return 0

    report = drift_report(reference, current, meta["feature_names"], threshold)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2))
    top = sorted(report["psi"].items(), key=lambda kv: -kv[1])[:3]
    status = "DRIFT DETECTED" if report["drift_detected"] else "no significant drift"
    print(f"[drift] {status}: {len(report['drifted_features'])}/{len(report['psi'])} features "
          f"over PSI {threshold} (n={len(current)}). Top: {top}. Report: {args.report}")
    return 1 if (args.fail_on_drift and report["drift_detected"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
