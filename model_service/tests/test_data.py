"""Tests for data loading and train/holdout split."""

import pandas as pd

from pricing.data import load_dataset, split_real_only_holdout


def test_load_dataset_returns_dataframe(data_csv_path):
    df = load_dataset(data_csv_path)
    assert isinstance(df, pd.DataFrame)
    assert len(df) >= 1400
    expected_cols = {
        "job_id", "service_category", "service_subtype", "zip_code",
        "booking_month", "job_description", "estimate_lo", "estimate_hi",
        "original_estimate", "final_price", "deadline",
    }
    assert expected_cols.issubset(df.columns)


def test_load_dataset_normalizes_categories(data_csv_path):
    df = load_dataset(data_csv_path)
    # Categories should all be lowercased canonical form after normalization.
    assert df["service_category_norm"].str.islower().all()


def test_split_returns_priced_and_holdout(data_csv_path):
    df = load_dataset(data_csv_path)
    train, holdout = split_real_only_holdout(df, holdout_size=27, seed=42)
    assert len(holdout) == 27
    assert holdout["final_price"].notna().all()
    assert train["final_price"].notna().all()
    assert len(train) + len(holdout) == df["final_price"].notna().sum()
    # No overlap by job_id
    assert set(train["job_id"]).isdisjoint(set(holdout["job_id"]))


def test_holdout_prefers_human_priced_rows(data_csv_path):
    df = load_dataset(data_csv_path)
    train, holdout = split_real_only_holdout(df, holdout_size=27, seed=42)
    # Holdout rows should have meaningful deviation from original_estimate
    # (signal of human pricing rather than AI-echoed).
    deviation = (holdout["final_price"] - holdout["original_estimate"]).abs() / holdout["original_estimate"]
    assert (deviation > 0.05).mean() >= 0.8  # At least 80% have >5% deviation.
