"""Tests for per-category scope schemas."""

from pricing.scope.schemas import (
    UNIVERSAL_FIELDS,
    default_scope,
    schema_for_category,
    scope_feature_columns,
)


def test_universal_fields_present_in_every_schema():
    for cat in ["plumbing", "electrical", "hvac", "unknown-category"]:
        schema = schema_for_category(cat)
        props = schema["properties"]
        for f in UNIVERSAL_FIELDS:
            assert f in props


def test_plumbing_has_category_specific_fields():
    props = schema_for_category("plumbing")["properties"]
    assert "fixture_type" in props
    assert "problem_type" in props


def test_unknown_category_uses_default_schema():
    props = schema_for_category("underwater-basketweaving")["properties"]
    assert "work_type" in props
    assert "fixture_type" not in props


def test_default_scope_fills_all_numeric_feature_columns():
    cols = scope_feature_columns()
    d = default_scope("plumbing")
    for c in cols:
        assert c in d
        assert isinstance(d[c], (int, float))


def test_scope_feature_columns_are_stable_and_prefixed():
    cols = scope_feature_columns()
    assert all(c.startswith("scope_") for c in cols)
    assert cols == scope_feature_columns()
