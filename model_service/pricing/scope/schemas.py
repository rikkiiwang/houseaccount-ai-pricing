"""Per-category scope schemas for LLM extraction + their numeric feature projection.

Two concerns:
  1. schema_for_category(cat) → JSON schema handed to the LLM (universal + per-category).
  2. scope_feature_columns() / scope_to_features(scope) → fixed numeric vector for the GBM.

The feature projection is intentionally small and category-agnostic so the GBM sees a
stable column set regardless of which category-specific fields were extracted.
"""

from __future__ import annotations

UNIVERSAL_FIELDS = {
    "urgency_signal": {"type": "string", "enum": ["high", "med", "low"]},
    "materials_provided_by_customer": {"type": "boolean"},
    "two_story": {"type": "boolean"},
    "weekend_or_evening_required": {"type": "boolean"},
    "accessibility_concerns": {"type": "boolean"},
    "scope_complexity_1_5": {"type": "integer"},
}

_CATEGORY_FIELDS: dict[str, dict] = {
    "plumbing": {
        "fixture_type": {"type": "string"},
        "problem_type": {"type": "string"},
        "permit_likely": {"type": "boolean"},
    },
    "electrical": {
        "work_type": {"type": "string"},
        "fixture_count": {"type": "integer"},
        "panel_work_required": {"type": "boolean"},
    },
    "hvac": {
        "system_type": {"type": "string"},
        "work_type": {"type": "string"},
        "age_years": {"type": "integer"},
    },
    "indoor-cleaning": {
        "bedroom_count": {"type": "integer"},
        "bathroom_count": {"type": "integer"},
        "deep_clean": {"type": "boolean"},
        "has_pets": {"type": "boolean"},
    },
    "exterior-cleaning": {
        "surface_count": {"type": "integer"},
        "two_story": {"type": "boolean"},
    },
    "handyman": {
        "task_count": {"type": "integer"},
        "estimated_hours": {"type": "number"},
    },
    "landscaping-lawn": {
        "lot_sqft": {"type": "number"},
        "work_type": {"type": "string"},
    },
    "painting": {
        "surface_type": {"type": "string"},
        "room_count": {"type": "integer"},
        "prep_required": {"type": "boolean"},
    },
    "pest-control": {
        "pest_type": {"type": "string"},
        "property_sqft": {"type": "number"},
    },
}

_DEFAULT_FIELDS = {
    "work_type": {"type": "string"},
    "estimated_hours": {"type": "number"},
    "materials_needed": {"type": "boolean"},
}

# Fixed numeric feature projection — the only scope signal the GBM sees.
_FEATURE_COLUMNS = [
    "scope_urgency",          # high=2, med=1, low=0
    "scope_complexity",       # 1..5
    "scope_two_story",        # 0/1
    "scope_materials_byo",    # 0/1
    "scope_weekend_evening",  # 0/1
    "scope_accessibility",    # 0/1
    "scope_count_hint",       # fixture/task/room/bedroom count if present, else 0
    "scope_hours_hint",       # estimated_hours if present, else 0
]

_URGENCY = {"high": 2, "med": 1, "low": 0}


def schema_for_category(category_norm: str) -> dict:
    fields = dict(UNIVERSAL_FIELDS)
    fields.update(_CATEGORY_FIELDS.get(category_norm, _DEFAULT_FIELDS))
    return {"type": "object", "properties": fields, "required": []}


def scope_feature_columns() -> list[str]:
    return list(_FEATURE_COLUMNS)


def _num(value, fallback=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(fallback)


def scope_to_features(scope: dict) -> dict[str, float]:
    """Project an extracted scope dict to the fixed numeric feature columns."""
    count_keys = ["fixture_count", "task_count", "room_count", "bedroom_count", "surface_count"]
    count_hint = 0.0
    for k in count_keys:
        if k in scope and scope[k] is not None:
            count_hint = _num(scope[k])
            break
    return {
        "scope_urgency": float(_URGENCY.get(str(scope.get("urgency_signal", "low")), 0)),
        "scope_complexity": _num(scope.get("scope_complexity_1_5", 3), 3),
        "scope_two_story": 1.0 if scope.get("two_story") else 0.0,
        "scope_materials_byo": 1.0 if scope.get("materials_provided_by_customer") else 0.0,
        "scope_weekend_evening": 1.0 if scope.get("weekend_or_evening_required") else 0.0,
        "scope_accessibility": 1.0 if scope.get("accessibility_concerns") else 0.0,
        "scope_count_hint": count_hint,
        "scope_hours_hint": _num(scope.get("estimated_hours", 0.0)),
    }


def default_scope(category_norm: str) -> dict[str, float]:  # noqa: ARG001
    """Feature vector used when no extraction is available (all neutral)."""
    return scope_to_features({"urgency_signal": "low", "scope_complexity_1_5": 3})
