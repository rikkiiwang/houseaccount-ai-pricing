"""Feature pipeline: base Stage-1 features plus optional, ablatable sub-builders
(Census demographics, TF-IDF, sentence embeddings).

Each sub-builder exposes fit(df) / transform(df) -> DataFrame / feature_names_.
The pipeline concatenates base features then each enabled sub-builder's output,
in a fixed order, and locks the full column order at fit time.
"""

from __future__ import annotations

import math
from pathlib import Path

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
    """Composes base Stage-1 features with optional sub-builders."""

    def __init__(
        self,
        target_encoding_smoothing: float = 10.0,
        use_census: bool = False,
        census_parquet: str | Path | None = None,
        use_tfidf: bool = False,
        tfidf_max_features: int = 200,
        use_embeddings: bool = False,
        embedding_components: int = 32,
        use_scope: bool = False,
        scope_cache_path: str | Path | None = None,
    ) -> None:
        self.smoothing = target_encoding_smoothing
        self.use_census = use_census
        self.census_parquet = census_parquet
        self.use_tfidf = use_tfidf
        self.tfidf_max_features = tfidf_max_features
        self.use_embeddings = use_embeddings
        self.embedding_components = embedding_components
        self.use_scope = use_scope
        self.scope_cache_path = scope_cache_path

        # Base state
        self.categories_: list[str] = []
        self.subtype_means_: dict[str, float] = {}
        self.global_mean_: float = 0.0
        self.base_feature_names_: list[str] = []

        # Sub-builders (constructed at fit)
        self.census_ = None
        self.tfidf_ = None
        self.embeddings_ = None
        self.scope_ = None

        self.feature_names_: list[str] = []

    # ----- base features -----

    def _fit_base(self, df: pd.DataFrame) -> None:
        self.global_mean_ = float(df["final_price"].mean())
        self.categories_ = sorted(df["service_category_norm"].dropna().unique().tolist())
        grouped = df.groupby("service_subtype")["final_price"].agg(["mean", "count"])
        smoothed = (grouped["mean"] * grouped["count"] + self.global_mean_ * self.smoothing) / (
            grouped["count"] + self.smoothing
        )
        self.subtype_means_ = smoothed.to_dict()
        self.base_feature_names_ = [f"cat__{c}" for c in self.categories_] + [
            "subtype_te",
            "deadline_ordinal",
            "month_sin",
            "month_cos",
            "original_estimate_missing",
            "original_estimate",
            "original_estimate_lo",
            "original_estimate_hi",
        ]

    def _transform_base(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for cat in self.categories_:
            out[f"cat__{cat}"] = (df["service_category_norm"] == cat).astype(int)
        out["subtype_te"] = df["service_subtype"].map(self.subtype_means_).fillna(self.global_mean_)
        out["deadline_ordinal"] = df["deadline"].map(_deadline_to_ordinal).fillna(0).astype(int)
        months = df["booking_month"].map(_booking_month_to_int)
        out["month_sin"] = months.map(lambda m: math.sin(2 * math.pi * (m or 1) / 12)).astype(float)
        out["month_cos"] = months.map(lambda m: math.cos(2 * math.pi * (m or 1) / 12)).astype(float)
        oe = pd.to_numeric(df["original_estimate"], errors="coerce")
        oe_lo = pd.to_numeric(df.get("estimate_lo", pd.Series(index=df.index, dtype=float)), errors="coerce")
        oe_hi = pd.to_numeric(df.get("estimate_hi", pd.Series(index=df.index, dtype=float)), errors="coerce")
        out["original_estimate_missing"] = oe.isna().astype(int)
        out["original_estimate"] = oe.fillna(0.0).astype(float)
        out["original_estimate_lo"] = oe_lo.fillna(0.0).astype(float)
        out["original_estimate_hi"] = oe_hi.fillna(0.0).astype(float)
        return out[self.base_feature_names_]

    # ----- composition -----

    def fit(self, df: pd.DataFrame) -> "FeaturePipeline":
        self._fit_base(df)
        names = list(self.base_feature_names_)

        if self.use_census:
            from pricing.external.census import CensusFeatures

            if self.census_parquet is None:
                raise ValueError("use_census=True requires census_parquet path")
            self.census_ = CensusFeatures.from_parquet(self.census_parquet)
            names += self.census_.feature_names_

        if self.use_tfidf:
            from pricing.text.tfidf import TfidfFeatures

            self.tfidf_ = TfidfFeatures(max_features=self.tfidf_max_features).fit(df)
            names += self.tfidf_.feature_names_

        if self.use_embeddings:
            from pricing.text.embeddings import EmbeddingFeatures

            self.embeddings_ = EmbeddingFeatures(n_components=self.embedding_components).fit(df)
            names += self.embeddings_.feature_names_

        if self.use_scope:
            from pricing.scope.features import ScopeFeatures

            if self.scope_cache_path is None:
                raise ValueError("use_scope=True requires scope_cache_path")
            self.scope_ = ScopeFeatures(self.scope_cache_path).fit(df)
            names += self.scope_.feature_names_

        self.feature_names_ = names
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        parts = [self._transform_base(df)]
        if self.census_ is not None:
            parts.append(self.census_.transform(df))
        if self.tfidf_ is not None:
            parts.append(self.tfidf_.transform(df))
        if self.embeddings_ is not None:
            parts.append(self.embeddings_.transform(df))
        if self.scope_ is not None:
            parts.append(self.scope_.transform(df))
        out = pd.concat(parts, axis=1)
        return out[self.feature_names_]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
