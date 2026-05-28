"""One-time builder: download ACS 5-year demographics by ZCTA → parquet.

Requires a free Census API key (instant signup, no cost, no approval):
https://api.census.gov/data/key_signup.html — set it as CENSUS_API_KEY.

The Census Bureau deprecated key-free ZCTA wildcard queries, so this script
exits gracefully (no parquet written) when CENSUS_API_KEY is unset. Census
features are therefore opt-in: the rest of the pipeline (TF-IDF, embeddings)
runs without them, and the eval ablation reports whether Census helps.

Variables pulled (ZCTA level, ACS 5-year 2022):
  B19013_001E  median household income
  B25001_001E  total housing units
  B25003_001E  occupied units (denominator for owner-occupied %)
  B25003_002E  owner-occupied units
  B25077_001E  median home value
  B01003_001E  total population

Output columns in the parquet:
  zcta, median_income, housing_units, owner_occupied_pct, median_home_value, population
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import requests

ACS_YEAR = 2022
BASE = f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5"
VARS = [
    "B19013_001E",  # median household income
    "B25001_001E",  # total housing units
    "B25003_001E",  # occupied units
    "B25003_002E",  # owner-occupied units
    "B25077_001E",  # median home value
    "B01003_001E",  # total population
]

DEST = Path(__file__).resolve().parents[2] / "data" / "external" / "census_acs.parquet"


def fetch(api_key: str) -> pd.DataFrame:
    params = {
        "get": ",".join(VARS),
        "for": "zip code tabulation area:*",
        "key": api_key,
    }
    resp = requests.get(BASE, params=params, timeout=60)
    resp.raise_for_status()
    rows = resp.json()
    header, data = rows[0], rows[1:]
    df = pd.DataFrame(data, columns=header)

    # The ZCTA column name varies; find it.
    zcta_col = next(c for c in df.columns if "zip code tabulation area" in c)
    out = pd.DataFrame()
    out["zcta"] = df[zcta_col].astype(str).str.zfill(5)

    num = lambda col: pd.to_numeric(df[col], errors="coerce")  # noqa: E731
    out["median_income"] = num("B19013_001E")
    out["housing_units"] = num("B25001_001E")
    occupied = num("B25003_001E")
    owner = num("B25003_002E")
    out["owner_occupied_pct"] = (owner / occupied).where(occupied > 0)
    out["median_home_value"] = num("B25077_001E")
    out["population"] = num("B01003_001E")

    # Census uses large negative sentinels for missing/suppressed values.
    for col in ["median_income", "median_home_value"]:
        out.loc[out[col] < 0, col] = pd.NA
    return out


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Census parquet already exists at {DEST}. Delete to rebuild.")
        return
    api_key = os.environ.get("CENSUS_API_KEY", "").strip()
    if not api_key:
        print(
            "CENSUS_API_KEY not set — skipping Census build. "
            "Get a free key at https://api.census.gov/data/key_signup.html, "
            "then: CENSUS_API_KEY=... python scripts/build_census_features.py",
            file=sys.stderr,
        )
        return
    df = fetch(api_key)
    df.to_parquet(DEST, index=False)
    print(f"Wrote {DEST} ({len(df)} ZCTAs)")


if __name__ == "__main__":
    main()
