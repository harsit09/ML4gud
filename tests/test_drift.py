import numpy as np

from shipwright.drift import drift_report, psi


def test_psi_same_distribution_is_small():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(size=5000)) < 0.02


def test_psi_shifted_distribution_is_large():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(loc=1.0, size=5000)) > 0.2


def test_report_flags_only_shifted_feature():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(3000, 3))
    cur = rng.normal(size=(3000, 3))
    cur[:, 2] += 2
    rep = drift_report(ref, cur, ["a", "b", "c"], 0.2)
    assert rep["drifted_features"] == ["c"] and rep["drift_detected"]
