"""Tests for OOD ceiling rules."""

from pricing.ood import OOD_CONFIDENCE_CAP, ood_ceiling


def test_inside_distribution_returns_one():
    cap = ood_ceiling(
        midpoint=300.0, lo=200.0, hi=400.0,
        category_norm="plumbing", median_training_range=500.0,
    )
    assert cap == 1.0


def test_midpoint_over_5k_caps_confidence():
    cap = ood_ceiling(
        midpoint=5500.0, lo=4000.0, hi=7000.0,
        category_norm="plumbing", median_training_range=500.0,
    )
    assert cap == OOD_CONFIDENCE_CAP


def test_wide_interval_caps_confidence():
    cap = ood_ceiling(
        midpoint=300.0, lo=100.0, hi=2000.0,  # range 1900, > 3*500
        category_norm="plumbing", median_training_range=500.0,
    )
    assert cap == OOD_CONFIDENCE_CAP


def test_non_production_category_caps_confidence():
    cap = ood_ceiling(
        midpoint=300.0, lo=200.0, hi=400.0,
        category_norm="roofing", median_training_range=500.0,
    )
    assert cap == OOD_CONFIDENCE_CAP


def test_multiple_violations_still_cap_at_same_value():
    cap = ood_ceiling(
        midpoint=10000.0, lo=1.0, hi=20000.0,
        category_norm="auto", median_training_range=500.0,
    )
    assert cap == OOD_CONFIDENCE_CAP
