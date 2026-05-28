"""Data loading and train/holdout split for the pricing dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# 10 production verticals (kebab-case canonical form per the API contract).
PRODUCTION_VERTICALS = frozenset({
    "electrical", "exterior-cleaning", "handyman", "hvac", "indoor-cleaning",
    "irrigation", "landscaping-lawn", "pest-control", "plumbing", "tick-mosquito-treatment",
})

# Dataset uses Title-Case category labels; production seed uses kebab-case.
# Map known dataset values to kebab-case canonical form.
_CATEGORY_NORMALIZATION: dict[str, str] = {
    "appliance repair": "appliance-repair",
    "auto": "auto",
    "chimney": "chimney",
    "cleaning": "indoor-cleaning",
    "electrical": "electrical",
    "exterior": "exterior-cleaning",
    "flooring": "flooring",
    "general contractor": "general-contractor",
    "handyman": "handyman",
    "hvac": "hvac",
    "landscaping": "landscaping-lawn",
    "moving": "moving",
    "painting": "painting",
    "pest control": "pest-control",
    "plumbing": "plumbing",
    "pool": "pool",
    "remodeling": "remodeling",
    "roofing": "roofing",
}


def _normalize_category(raw: str) -> str:
    """Lowercase + kebab-case mapping. Unknown categories pass through lowercased."""
    if not isinstance(raw, str):
        return ""
    key = raw.strip().lower()
    return _CATEGORY_NORMALIZATION.get(key, key.replace(" ", "-"))


def load_dataset(path: Path | str) -> pd.DataFrame:
    """Load the HouseAccount pricing CSV.

    Adds derived columns:
      - service_category_norm: kebab-case normalized category
      - is_priced: bool, final_price not null
    """
    df = pd.read_csv(path)
    df["service_category_norm"] = df["service_category"].map(_normalize_category)
    df["is_priced"] = df["final_price"].notna()
    return df


def split_real_only_holdout(
    df: pd.DataFrame,
    holdout_size: int = 27,
    seed: int = 42,
    deviation_threshold: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split priced rows into (train, real_only_holdout).

    Holdout selection prefers rows where |final_price - original_estimate| / original_estimate
    is large — i.e., rows most likely to have been human-priced rather than AI-echoed.

    The actual grader's real-only subset is private; this proxy is for our internal eval.
    """
    priced = df[df["is_priced"]].copy()

    # Compute deviation; rows without original_estimate get inf so they're prioritized.
    deviation = (priced["final_price"] - priced["original_estimate"]).abs() / priced["original_estimate"]
    priced["_deviation"] = deviation.fillna(np.inf)

    # Pool of candidates: rows with deviation > threshold.
    candidates = priced[priced["_deviation"] > deviation_threshold]

    if len(candidates) < holdout_size:
        # Not enough candidates with high deviation; fall back to the most-deviated overall.
        candidates = priced.sort_values("_deviation", ascending=False).head(holdout_size * 2)

    rng = np.random.default_rng(seed)
    idx = rng.choice(candidates.index.values, size=holdout_size, replace=False)
    holdout = priced.loc[idx].drop(columns=["_deviation"]).copy()
    train = priced.drop(index=idx).drop(columns=["_deviation"]).copy()
    return train, holdout
