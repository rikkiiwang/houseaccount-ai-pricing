"""Tests for Stage-1 feature pipeline."""

import pandas as pd

from pricing.data import load_dataset
from pricing.features import FeaturePipeline


def test_pipeline_fit_transform_shape(data_csv_path):
    df = load_dataset(data_csv_path)
    priced = df[df["is_priced"]].copy()
    pipe = FeaturePipeline()
    X = pipe.fit_transform(priced)
    assert X.shape[0] == len(priced)
    assert X.shape[1] > 20  # one-hot categories + numerics
    assert X.dtypes.apply(lambda d: d.kind in "biufc").all()


def test_pipeline_transform_unseen_category(data_csv_path):
    df = load_dataset(data_csv_path)
    priced = df[df["is_priced"]].copy()
    pipe = FeaturePipeline()
    pipe.fit(priced)
    # Build a one-row dataframe with an unseen category.
    unseen = priced.head(1).copy()
    unseen["service_category_norm"] = "underwater-basketweaving"
    X = pipe.transform(unseen)
    assert X.shape == (1, len(pipe.feature_names_))
    # All category one-hots should be 0 for an unseen category.
    cat_cols = [c for c in pipe.feature_names_ if c.startswith("cat__")]
    assert (X[cat_cols].iloc[0] == 0).all()


def test_pipeline_deadline_ordinal_known_values(data_csv_path):
    df = load_dataset(data_csv_path)
    priced = df[df["is_priced"]].head(4).copy()
    priced["deadline"] = [
        "As soon as possible", "Within 1-2 weeks", "Within 1 month", "I'm flexible",
    ]
    pipe = FeaturePipeline()
    pipe.fit(priced)
    X = pipe.transform(priced)
    assert list(X["deadline_ordinal"]) == [3, 2, 1, 0]


def test_pipeline_booking_month_cyclical(data_csv_path):
    df = load_dataset(data_csv_path)
    priced = df[df["is_priced"]].head(3).copy()
    priced["booking_month"] = ["2026-01", "2026-04", "2026-12"]
    pipe = FeaturePipeline()
    pipe.fit(priced)
    X = pipe.transform(priced)
    # Sin/cos columns exist and are in [-1, 1].
    assert "month_sin" in X.columns
    assert "month_cos" in X.columns
    assert X["month_sin"].between(-1, 1).all()
    assert X["month_cos"].between(-1, 1).all()


def test_pipeline_original_estimate_imputed_and_flagged(data_csv_path):
    df = load_dataset(data_csv_path)
    priced = df[df["is_priced"]].head(2).copy()
    priced.loc[priced.index[0], "original_estimate"] = None
    pipe = FeaturePipeline()
    pipe.fit(priced)
    X = pipe.transform(priced)
    assert X["original_estimate_missing"].iloc[0] == 1
    assert X["original_estimate_missing"].iloc[1] == 0
    assert X["original_estimate"].iloc[0] == 0.0  # imputed with 0
