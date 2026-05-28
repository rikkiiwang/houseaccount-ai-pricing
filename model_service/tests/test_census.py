"""Tests for the Census feature builder."""

from pathlib import Path

import pandas as pd
import pytest

from pricing.external.census import CensusFeatures

CENSUS_PARQUET = Path(__file__).resolve().parents[2] / "data" / "external" / "census_acs.parquet"


@pytest.fixture(scope="module")
def census():
    if not CENSUS_PARQUET.exists():
        pytest.skip(f"Census parquet not present at {CENSUS_PARQUET}. Run build_census_features.py.")
    return CensusFeatures.from_parquet(CENSUS_PARQUET)


def test_feature_names_are_five_numeric(census):
    assert census.feature_names_ == [
        "census_median_income",
        "census_housing_units",
        "census_owner_occupied_pct",
        "census_median_home_value",
        "census_population",
    ]


def test_known_zip_returns_real_values(census):
    # 78704 is a real, populous Austin ZIP — should have non-null demographics.
    df = pd.DataFrame([{"zip_code": "78704"}])
    out = census.transform(df)
    assert out.shape == (1, 5)
    assert out["census_median_income"].iloc[0] > 0
    assert out["census_population"].iloc[0] > 0


def test_unknown_zip_falls_back_to_national_median(census):
    df = pd.DataFrame([{"zip_code": "00000"}])
    out = census.transform(df)
    assert out.shape == (1, 5)
    # Fallback fills with national medians, which are positive.
    assert out["census_median_income"].iloc[0] == pytest.approx(census.national_median_["census_median_income"])


def test_transform_preserves_row_order_and_index(census):
    df = pd.DataFrame({"zip_code": ["78704", "00000", "75062"]}, index=[10, 20, 30])
    out = census.transform(df)
    assert list(out.index) == [10, 20, 30]
    assert len(out) == 3
