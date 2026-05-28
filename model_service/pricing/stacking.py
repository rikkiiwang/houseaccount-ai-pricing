"""Stacking meta-learner: linear blend of GBM, RAG-LLM, and baseline midpoints.

Generalizes the v0.2.0 scalar blend (gbm vs original_estimate) to a learned linear
combination over three signals, fit on out-of-fold predictions.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression


class StackingMetaLearner:
    def __init__(self) -> None:
        self.lr_ = LinearRegression(positive=True)

    @staticmethod
    def _stack(gbm, llm, oe) -> np.ndarray:
        return np.column_stack([np.asarray(gbm), np.asarray(llm), np.asarray(oe)])

    def fit(self, gbm, llm, oe, y) -> "StackingMetaLearner":
        self.lr_.fit(self._stack(gbm, llm, oe), np.asarray(y))
        return self

    def predict(self, gbm, llm, oe) -> np.ndarray:
        return np.clip(self.lr_.predict(self._stack(gbm, llm, oe)), 1.0, None)

    def predict_one(self, gbm: float, llm: float, oe: float) -> float:
        return float(self.predict([gbm], [llm], [oe])[0])
