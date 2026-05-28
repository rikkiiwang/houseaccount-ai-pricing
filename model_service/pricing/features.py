"""Stage-1 feature pipeline: category one-hot, subtype target-encoding,
deadline ordinal, booking_month cyclical, original_estimate features.

No external data, no embeddings, no TF-IDF. Those are added in later plans.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

DEADLINE_ORDINAL: dict[str, int] = {
    "As soon as possible": 3,
    "Within 1-2 weeks": 2,
    "Within 1 month": 1,
    "I'm flexible": 0,
}


def _deadline_to_ordinal(value: object) -> int:
    if isinstance(value, str):
        return DEADLINE_ORDINAL.get(value, 0)
    return 0


def _booking_month_to_int(value: object) -> int | None:
    if not isinstance(value, str) or len(value) < 7:
        return None
    try:
        return int(value[5:7])
    except ValueError:
        return None


class FeaturePipeline:
    """Fit-and-transform stateful pipeline for Stage-1 features."""

    def __init__(self, target_encoding_smoothing: float = 10.0) -> None:
        self.smoothing = target_encoding_smoothing
        self.categories_: list[str] = []
        self.subtype_means_: dict[str, float] = {}
        self.global_mean_: float = 0.0
        self.feature_names_: list[str] = []

    def fit(self, df: pd.DataFrame) -> FeaturePipeline:
        self.global_mean_ = float(df["final_price"].mean())
        self.categories_ = sorted(df["service_category_norm"].dropna().unique().tolist())

        # Target-encode subtype with smoothing (Bayesian).
        grouped = df.groupby("service_subtype")["final_price"].agg(["mean", "count"])
        smoothed = (grouped["mean"] * grouped["count"] + self.global_mean_ * self.smoothing) / (
            grouped["count"] + self.smoothing
        )
        self.subtype_means_ = smoothed.to_dict()

        # Lock the feature column order.
        self.feature_names_ = self._compose_feature_names()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)

        # Category one-hot
        for cat in self.categories_:
            out[f"cat__{cat}"] = (df["service_category_norm"] == cat).astype(int)

        # Subtype target-encoded (fallback to global mean for unknown subtypes)
        out["subtype_te"] = df["service_subtype"].map(self.subtype_means_).fillna(self.global_mean_)

        # Deadline ordinal
        out["deadline_ordinal"] = df["deadline"].map(_deadline_to_ordinal).fillna(0).astype(int)

        # Booking month cyclical
        months = df["booking_month"].map(_booking_month_to_int)
        out["month_sin"] = months.map(lambda m: math.sin(2 * math.pi * (m or 1) / 12)).astype(float)
        out["month_cos"] = months.map(lambda m: math.cos(2 * math.pi * (m or 1) / 12)).astype(float)

        # Original estimate (impute + flag)
        oe = df["original_estimate"]
        oe_lo = df.get("estimate_lo", pd.Series(index=df.index, dtype=float))
        oe_hi = df.get("estimate_hi", pd.Series(index=df.index, dtype=float))
        out["original_estimate_missing"] = oe.isna().astype(int)
        out["original_estimate"] = oe.fillna(0.0).astype(float)
        out["original_estimate_lo"] = oe_lo.fillna(0.0).astype(float)
        out["original_estimate_hi"] = oe_hi.fillna(0.0).astype(float)

        # Reorder columns to fit-time order.
        return out[self.feature_names_]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def _compose_feature_names(self) -> list[str]:
        cols = [f"cat__{c}" for c in self.categories_]
        cols += [
            "subtype_te",
            "deadline_ordinal",
            "month_sin",
            "month_cos",
            "original_estimate_missing",
            "original_estimate",
            "original_estimate_lo",
            "original_estimate_hi",
        ]
        return cols
