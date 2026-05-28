"""Tests for the ScopeFeatures sub-builder (offline, cache-backed)."""

import json

import pandas as pd

from pricing.scope.features import ScopeFeatures
from pricing.scope.schemas import scope_feature_columns


def _write_cache(tmp_path, entries):
    p = tmp_path / "scope.json"
    p.write_text(json.dumps(entries))
    return p


def test_transform_emits_fixed_numeric_columns(tmp_path):
    from pricing.scope.extractor import ScopeExtractor
    k = ScopeExtractor._key("plumbing", "leak under sink")
    cache = _write_cache(tmp_path, {k: {"urgency_signal": "high", "scope_complexity_1_5": 4}})

    sf = ScopeFeatures(cache_path=cache)
    df = pd.DataFrame([{"service_category_norm": "plumbing", "job_description": "leak under sink"}])
    out = sf.fit(df).transform(df)
    assert list(out.columns) == scope_feature_columns()
    assert out["scope_urgency"].iloc[0] == 2.0


def test_missing_from_cache_uses_neutral_defaults(tmp_path):
    cache = _write_cache(tmp_path, {})
    sf = ScopeFeatures(cache_path=cache)
    df = pd.DataFrame([{"service_category_norm": "plumbing", "job_description": "novel job"}])
    out = sf.fit(df).transform(df)
    assert list(out.columns) == scope_feature_columns()
    assert not out.isna().any().any()


def test_feature_names_match_columns(tmp_path):
    sf = ScopeFeatures(cache_path=_write_cache(tmp_path, {}))
    assert sf.feature_names_ == scope_feature_columns()
