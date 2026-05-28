"""Out-of-distribution ceiling rules from the project brief.

Cap confidence at OOD_CONFIDENCE_CAP if any of:
  - midpoint > $5,000
  - (hi - lo) > 3 * median_training_range
  - category outside the 10 production verticals
"""

from __future__ import annotations

from pricing.data import PRODUCTION_VERTICALS

OOD_CONFIDENCE_CAP = 0.49
OOD_MIDPOINT_THRESHOLD = 5_000.0
OOD_RANGE_MULTIPLIER = 3.0


def ood_ceiling(
    midpoint: float,
    lo: float,
    hi: float,
    category_norm: str,
    median_training_range: float,
) -> float:
    """Return the maximum allowed confidence given OOD signals."""
    if midpoint > OOD_MIDPOINT_THRESHOLD:
        return OOD_CONFIDENCE_CAP
    if (hi - lo) > OOD_RANGE_MULTIPLIER * median_training_range:
        return OOD_CONFIDENCE_CAP
    if category_norm not in PRODUCTION_VERTICALS:
        return OOD_CONFIDENCE_CAP
    return 1.0
