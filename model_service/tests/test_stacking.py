"""Tests for the stacking meta-learner."""

import numpy as np

from pricing.stacking import StackingMetaLearner


def test_fit_predict_recovers_linear_combination():
    rng = np.random.default_rng(0)
    n = 200
    gbm = rng.uniform(100, 1000, n)
    llm = gbm + rng.normal(0, 20, n)
    oe = gbm + rng.normal(0, 50, n)
    y = 0.6 * gbm + 0.3 * llm + 0.1 * oe
    meta = StackingMetaLearner().fit(gbm, llm, oe, y)
    pred = meta.predict(gbm, llm, oe)
    mape = np.mean(np.abs((pred - y) / y))
    assert mape < 0.05


def test_predict_scalar_inputs():
    rng = np.random.default_rng(1)
    n = 100
    gbm = rng.uniform(100, 1000, n)
    llm = gbm.copy()
    oe = gbm.copy()
    y = gbm.copy()
    meta = StackingMetaLearner().fit(gbm, llm, oe, y)
    val = meta.predict_one(500.0, 480.0, 520.0)
    assert val > 0


def test_predict_clips_to_positive():
    gbm = np.array([100.0, 200.0, 300.0])
    llm = np.array([110.0, 190.0, 310.0])
    oe = np.array([90.0, 210.0, 290.0])
    y = np.array([100.0, 200.0, 300.0])
    meta = StackingMetaLearner().fit(gbm, llm, oe, y)
    assert meta.predict_one(1.0, 1.0, 1.0) >= 1.0
