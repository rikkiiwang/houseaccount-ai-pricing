"""Tests for FeaturePipeline composition with optional sub-builders."""

from pathlib import Path

import pytest

from pricing.data import load_dataset
from pricing.features import FeaturePipeline

CENSUS_PARQUET = Path(__file__).resolve().parents[2] / "data" / "external" / "census_acs.parquet"


def test_base_only_matches_v1_columns(data_csv_path):
    df = load_dataset(data_csv_path)
    priced = df[df["is_priced"]].copy()
    pipe = FeaturePipeline()  # all sub-builders default OFF
    X = pipe.fit_transform(priced)
    assert "original_estimate_hi" in X.columns
    assert not any(c.startswith("census_") for c in X.columns)
    assert not any(c.startswith("tfidf_") for c in X.columns)
    assert not any(c.startswith("emb_") for c in X.columns)


def test_tfidf_columns_present_when_enabled(data_csv_path):
    df = load_dataset(data_csv_path)
    priced = df[df["is_priced"]].copy()
    pipe = FeaturePipeline(use_tfidf=True, tfidf_max_features=50)
    X = pipe.fit_transform(priced)
    assert any(c.startswith("tfidf_") for c in X.columns)


def test_census_columns_present_when_enabled(data_csv_path):
    if not CENSUS_PARQUET.exists():
        pytest.skip("Census parquet not present.")
    df = load_dataset(data_csv_path)
    priced = df[df["is_priced"]].copy()
    pipe = FeaturePipeline(use_census=True, census_parquet=CENSUS_PARQUET)
    X = pipe.fit_transform(priced)
    assert "census_median_income" in X.columns


def test_all_enabled_columns_align_fit_and_transform(data_csv_path):
    pytest.importorskip("sentence_transformers")
    df = load_dataset(data_csv_path)
    priced = df[df["is_priced"]].copy()
    kwargs = dict(use_tfidf=True, tfidf_max_features=50, use_embeddings=True, embedding_components=8)
    if CENSUS_PARQUET.exists():
        kwargs.update(use_census=True, census_parquet=CENSUS_PARQUET)
    pipe = FeaturePipeline(**kwargs)
    X_fit = pipe.fit_transform(priced.head(40))
    X_tx = pipe.transform(priced.head(40))
    assert list(X_fit.columns) == list(X_tx.columns) == list(pipe.feature_names_)
    assert X_fit.dtypes.apply(lambda d: d.kind in "biufc").all()
