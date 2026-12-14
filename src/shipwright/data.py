"""Data loading and splitting.

Uses scikit-learn's bundled breast-cancer dataset so the pipeline never depends on a download.
Swap `load_dataset` for your own source; everything downstream only needs (X, y, feature_names).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Dataset:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    target_names: list[str]


def load_dataset() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    raw = load_breast_cancer()
    X = np.asarray(raw.data, dtype=np.float64)
    y = np.asarray(raw.target, dtype=np.int64)
    return X, y, [str(f) for f in raw.feature_names], [str(t) for t in raw.target_names]


def validate(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> None:
    """Cheap data checks that fail loudly before we waste a training run."""
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError(f"shape mismatch: X={X.shape}, y={y.shape}")
    if X.shape[1] != len(feature_names):
        raise ValueError("feature_names does not match number of columns")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or inf")
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("expected binary labels 0/1")
    if min(np.bincount(y)) < 10:
        raise ValueError("a class has fewer than 10 rows")


def split(seed: int, test_size: float) -> Dataset:
    X, y, feature_names, target_names = load_dataset()
    validate(X, y, feature_names)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return Dataset(X_train, X_test, y_train, y_test, feature_names, target_names)
