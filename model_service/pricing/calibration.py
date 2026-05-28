"""Isotonic confidence calibration.

Maps a raw confidence score in [0, 1] to a calibrated value whose magnitude
matches the empirical interval-hit rate observed in cross-validation: when the
calibrator outputs 0.8, the prediction interval covered the true price ~80% of
the time on held-out folds.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression


class ConfidenceCalibrator:
    def __init__(self) -> None:
        self.iso_: IsotonicRegression | None = None

    def fit(self, raw_scores: np.ndarray, hits: np.ndarray) -> "ConfidenceCalibrator":
        self.iso_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.iso_.fit(np.asarray(raw_scores, dtype=float), np.asarray(hits, dtype=float))
        return self

    def predict(self, raw_scores: np.ndarray) -> np.ndarray:
        if self.iso_ is None:
            raise RuntimeError("ConfidenceCalibrator must be fit before predict")
        return np.clip(self.iso_.predict(np.asarray(raw_scores, dtype=float)), 0.0, 1.0)

    def predict_one(self, raw_score: float) -> float:
        return float(self.predict(np.array([raw_score]))[0])
