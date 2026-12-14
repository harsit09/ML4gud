import numpy as np
import pytest

from shipwright.data import load_dataset, split, validate


def test_dataset_shape_and_quality():
    X, y, features, targets = load_dataset()
    assert X.shape == (569, 30)
    assert len(features) == 30 and targets == ["malignant", "benign"]
    validate(X, y, features)


def test_split_is_deterministic_and_stratified(params):
    a = split(params["seed"], params["test_size"])
    b = split(params["seed"], params["test_size"])
    np.testing.assert_array_equal(a.X_test, b.X_test)
    assert abs(a.y_train.mean() - a.y_test.mean()) < 0.02


def test_validate_rejects_nan():
    X, y, features, _ = load_dataset()
    X = X.copy()
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate(X, y, features)
