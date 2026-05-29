"""Inference: load trained artifacts and predict one request → response."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pricing.data import _normalize_category
from pricing.ood import ood_ceiling
from pricing.schemas import PredictRequest, PredictResponse


class InferenceEngine:
    def __init__(
        self,
        pipeline,
        model_bundle: dict,
        quantile_models: dict,
        median_training_range: float,
        blend_alpha: float,
        model_version: str,
        calibrator=None,
    ) -> None:
        self.pipeline = pipeline
        self.booster = model_bundle["booster"]
        self.log_target = model_bundle["log_target"]
        self.p10 = quantile_models["p10"]
        self.p90 = quantile_models["p90"]
        self.median_training_range = median_training_range
        self.blend_alpha = blend_alpha
        self.model_version = model_version
        self.calibrator = calibrator

    @classmethod
    def load(cls, artifact_dir: Path | str, model_version: str) -> "InferenceEngine":
        d = Path(artifact_dir)
        pipeline = joblib.load(d / "feature_pipeline.pkl")
        model_bundle = joblib.load(d / "model.pkl")
        quantile_models = joblib.load(d / "quantile_models.pkl")
        stats = json.loads((d / "training_stats.json").read_text())
        calibrator_path = d / "calibrator.pkl"
        calibrator = joblib.load(calibrator_path) if calibrator_path.exists() else None
        return cls(
            pipeline,
            model_bundle,
            quantile_models,
            stats["median_training_range"],
            stats.get("blend_alpha", 1.0),
            model_version,
            calibrator,
        )

    def predict(self, req: PredictRequest) -> PredictResponse:
        X = self.pipeline.transform(self._requests_to_frame([req]))
        gbm_mid = self._gbm_midpoints(X)
        gbm_lo = self.p10.predict(X)
        gbm_hi = self.p90.predict(X)
        return self._assemble(req, float(gbm_mid[0]), float(gbm_lo[0]), float(gbm_hi[0]))

    def predict_batch(self, reqs: list[PredictRequest]) -> list[PredictResponse]:
        """Score many requests in one pass. Transforms all rows together and runs the
        booster/quantile models vectorized, then applies the same per-row blend,
        clamp, confidence, and OOD logic as predict() — so results are identical to
        calling predict() on each request individually, just far cheaper."""
        if not reqs:
            return []
        X = self.pipeline.transform(self._requests_to_frame(reqs))
        gbm_mid = self._gbm_midpoints(X)
        gbm_lo = self.p10.predict(X)
        gbm_hi = self.p90.predict(X)
        return [
            self._assemble(req, float(gbm_mid[i]), float(gbm_lo[i]), float(gbm_hi[i]))
            for i, req in enumerate(reqs)
        ]

    def _gbm_midpoints(self, X) -> np.ndarray:
        raw = self.booster.predict(X)
        mids = np.expm1(raw) if self.log_target else raw
        return np.maximum(mids, 1.0)

    def _assemble(
        self, req: PredictRequest, gbm_midpoint: float, gbm_lo: float, gbm_hi: float
    ) -> PredictResponse:
        # Blend with original_estimate when present. GBM alone tends to add noise
        # around the AI-generated original_estimate baseline; the blend captures
        # signal where the GBM has it without losing baseline performance.
        oe = req.original_estimate
        if oe is not None and oe > 0:
            alpha = self.blend_alpha
            midpoint = alpha * gbm_midpoint + (1.0 - alpha) * float(oe)
            oe_lo = float(req.original_estimate_lo) if req.original_estimate_lo else float(oe) * 0.8
            oe_hi = float(req.original_estimate_hi) if req.original_estimate_hi else float(oe) * 1.2
            lo = alpha * gbm_lo + (1.0 - alpha) * oe_lo
            hi = alpha * gbm_hi + (1.0 - alpha) * oe_hi
        else:
            midpoint, lo, hi = gbm_midpoint, gbm_lo, gbm_hi

        # Enforce lo <= midpoint <= hi.
        lo = min(lo, midpoint)
        hi = max(hi, midpoint)
        lo = max(lo, 1.0)

        # Width relative to midpoint, normalized across price scales, then
        # isotonic-calibrated (if a calibrator is present) so the value matches
        # the empirical interval-hit rate. Finally capped by the OOD ceiling.
        width = hi - lo
        raw_conf = max(0.0, 1.0 - (width / max(midpoint * 1.5, 1.0)))
        raw_conf = min(raw_conf, 1.0)
        if self.calibrator is not None:
            raw_conf = self.calibrator.predict_one(raw_conf)

        cap = ood_ceiling(
            midpoint=midpoint, lo=lo, hi=hi,
            category_norm=_normalize_category(req.service_category),
            median_training_range=self.median_training_range,
        )
        confidence = min(raw_conf, cap)

        return PredictResponse(
            job_id=req.job_id,
            estimate_lo=round(lo, 2),
            estimate_hi=round(hi, 2),
            estimate_midpoint=round(midpoint, 2),
            confidence=round(confidence, 3),
            model_version=self.model_version,
        )

    def _requests_to_frame(self, reqs: list[PredictRequest]) -> pd.DataFrame:
        return pd.DataFrame([{
            "service_category": req.service_category,
            "service_category_norm": _normalize_category(req.service_category),
            "service_subtype": req.service_subtype,
            "zip_code": req.zip_code,
            "booking_month": req.booking_month,
            "job_description": req.job_description,
            "deadline": req.deadline,
            "original_estimate": req.original_estimate,
            "estimate_lo": req.original_estimate_lo,
            "estimate_hi": req.original_estimate_hi,
            "final_price": None,
        } for req in reqs])
