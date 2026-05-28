"""Census ACS feature builder: join 5-digit zip_code to ZCTA demographics.

ZIP→ZCTA is approximated by treating the 5-digit ZIP as its own ZCTA (the
standard approximation for ACS joins). ZIPs with no matching ZCTA fall back to
national medians, so the GBM never receives a NaN.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

_SOURCE_COLS = [
    "median_income",
    "housing_units",
    "owner_occupied_pct",
    "median_home_value",
    "population",
]
_FEATURE_COLS = [f"census_{c}" for c in _SOURCE_COLS]


class CensusFeatures:
    """Stateless after construction: looks up demographics by ZIP."""

    def __init__(self, lookup: dict[str, dict[str, float]], national_median: dict[str, float]) -> None:
        self.lookup_ = lookup
        self.national_median_ = national_median
        self.feature_names_ = _FEATURE_COLS

    @classmethod
    def from_parquet(cls, path: Path | str) -> "CensusFeatures":
        df = pd.read_parquet(path)
        df["zcta"] = df["zcta"].astype(str).str.zfill(5)

        national_median = {
            f"census_{c}": float(df[c].median(skipna=True)) for c in _SOURCE_COLS
        }

        lookup: dict[str, dict[str, float]] = {}
        for row in df.itertuples(index=False):
            feats = {}
            for src, feat in zip(_SOURCE_COLS, _FEATURE_COLS):
                val = getattr(row, src)
                feats[feat] = float(val) if pd.notna(val) else national_median[feat]
            lookup[row.zcta] = feats
        return cls(lookup, national_median)

    def fit(self, df: pd.DataFrame) -> "CensusFeatures":  # noqa: ARG002 (stateless)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        records = []
        for zip_code in df["zip_code"].astype(str).str.zfill(5):
            records.append(self.lookup_.get(zip_code, self.national_median_))
        return pd.DataFrame(records, index=df.index, columns=self.feature_names_)
