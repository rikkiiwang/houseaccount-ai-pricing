"""Shared pytest fixtures."""

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def data_csv_path() -> Path:
    """Path to the raw HouseAccount pricing CSV."""
    p = Path(__file__).resolve().parents[2] / "data" / "raw" / "houseaccount_pricing_sample.csv"
    if not p.exists():
        pytest.skip(f"Dataset not present at {p}. Run scripts/download_dataset.sh first.")
    return p
