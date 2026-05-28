"""ScopeFeatures sub-builder: project cached LLM scope extractions to numeric columns.

Offline by design — reads the committed scope_extractions.json cache built by
scripts/build_scope_features.py. Cache misses fall back to neutral defaults so the
training/eval path never makes an LLM call.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from pricing.scope.extractor import ScopeExtractor
from pricing.scope.schemas import default_scope, scope_feature_columns, scope_to_features


class ScopeFeatures:
    def __init__(self, cache_path: str | Path) -> None:
        self.cache_path = Path(cache_path)
        self.feature_names_ = scope_feature_columns()
        self._cache: dict[str, dict] = {}
        if self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text())

    def fit(self, df: pd.DataFrame) -> "ScopeFeatures":  # noqa: ARG002 (stateless)
        return self

    def _features_for(self, category_norm: str, description: str) -> dict[str, float]:
        if not isinstance(description, str) or not description.strip():
            return default_scope(category_norm)
        key = ScopeExtractor._key(category_norm, description)
        scope = self._cache.get(key)
        return scope_to_features(scope) if scope is not None else default_scope(category_norm)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        records = [
            self._features_for(c, d)
            for c, d in zip(df["service_category_norm"], df["job_description"])
        ]
        return pd.DataFrame(records, index=df.index, columns=self.feature_names_)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
