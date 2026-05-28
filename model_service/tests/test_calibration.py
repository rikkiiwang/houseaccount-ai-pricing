"""Tests for isotonic confidence calibration."""

import numpy as np

from pricing.calibration import ConfidenceCalibrator


def test_fit_predict_monotonic_and_bounded():
    rng = np.random.default_rng(0)
    raw = np.linspace(0, 1, 200)
    hits = (rng.random(200) < raw).astype(float)  # hit prob increases with raw
    cal = ConfidenceCalibrator().fit(raw, hits)
    grid = np.linspace(0, 1, 11)
    out = cal.predict(grid)
    assert out.min() >= 0.0
    assert out.max() <= 1.0
    assert np.all(np.diff(out) >= -1e-9)  # monotonic non-decreasing


def test_predict_scalar():
    raw = np.linspace(0, 1, 100)
    hits = (raw > 0.5).astype(float)
    cal = ConfidenceCalibrator().fit(raw, hits)
    val = cal.predict_one(0.9)
    assert 0.0 <= val <= 1.0


def test_identity_when_unfit_raises():
    cal = ConfidenceCalibrator()
    try:
        cal.predict_one(0.5)
        raised = False
    except RuntimeError:
        raised = True
    assert raised
