"""Send synthetic traffic to a running server, optionally shifted, to demo drift detection.

python scripts/send_traffic.py --n 300 --shift 0.0   # looks like training data
python scripts/send_traffic.py --n 300 --shift 1.5   # every feature scaled x2.5 -> drift
"""

from __future__ import annotations

import argparse
import json
import urllib.request

import numpy as np

from shipwright.data import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--shift", type=float, default=0.0, help="multiply inputs by (1 + shift)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    X, _, features, _ = load_dataset()
    rng = np.random.default_rng(args.seed)
    rows = X[rng.integers(0, len(X), args.n)] * (1 + args.shift)
    body = json.dumps({"instances": [dict(zip(features, map(float, r), strict=True))
                                     for r in rows]}).encode()
    req = urllib.request.Request(f"{args.url.rstrip('/')}/predict", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        print(f"sent {args.n} rows (shift={args.shift}) -> HTTP {r.status}")


if __name__ == "__main__":
    main()
