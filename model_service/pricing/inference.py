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
        model_version: str,
    ) -> None:
        self.pipeline = pipeline
        self.booster = model_bundle["booster"]
        self.log_target = model_bundle["log_target"]
        self.p10 = quantile_models["p10"]
        self.p90 = quantile_models["p90"]
        self.median_training_range = median_training_range
        self.model_version = model_version

    @classmethod
    def load(cls, artifact_dir: Path | str, model_version: str) -> "InferenceEngine":
        d = Path(artifact_dir)
        pipeline = joblib.load(d / "feature_pipeline.pkl")
        model_bundle = joblib.load(d / "model.pkl")
        quantile_models = joblib.load(d / "quantile_models.pkl")
        stats = json.loads((d / "training_stats.json").read_text())
        return cls(pipeline, model_bundle, quantile_models, stats["median_training_range"], model_version)

    def predict(self, req: PredictRequest) -> PredictResponse:
        row = self._request_to_row(req)
        X = self.pipeline.transform(row)
        raw_mid = float(self.booster.predict(X)[0])
        midpoint = float(np.expm1(raw_mid)) if self.log_target else raw_mid
        midpoint = max(midpoint, 1.0)
        lo = float(self.p10.predict(X)[0])
        hi = float(self.p90.predict(X)[0])
        # Enforce lo <= midpoint <= hi.
        lo = min(lo, midpoint)
        hi = max(hi, midpoint)
        lo = max(lo, 1.0)

        # Confidence v1: width-based score, capped by OOD ceiling.
        width = hi - lo
        raw_conf = max(0.0, 1.0 - (width / (2.0 * max(self.median_training_range, 1.0))))
        raw_conf = min(raw_conf, 1.0)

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

    def _request_to_row(self, req: PredictRequest) -> pd.DataFrame:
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
        }])
