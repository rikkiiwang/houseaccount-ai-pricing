"""Tests for inference module."""

import subprocess

import pytest

from pricing.inference import InferenceEngine
from pricing.schemas import PredictRequest


@pytest.fixture(scope="module")
def trained_artifacts(tmp_path_factory, data_csv_path):
    out_dir = tmp_path_factory.mktemp("artifacts")
    subprocess.run(
        ["python", "-m", "pricing.train",
         "--data", str(data_csv_path),
         "--out", str(out_dir),
         "--cv-folds", "3",
         "--num-boost-rounds", "50"],
        check=True,
    )
    return out_dir


def test_predict_returns_well_formed_response(trained_artifacts):
    engine = InferenceEngine.load(trained_artifacts, model_version="rikki-pricing-v0.1.0")
    req = PredictRequest(
        job_id="abc",
        service_category="Plumbing",
        service_subtype="Water Heater Replacement",
        zip_code="78704",
        job_description="50-gallon gas water heater stopped working",
        deadline="Within 1-2 weeks",
        booking_month="2026-05",
        original_estimate=1850,
    )
    resp = engine.predict(req)
    assert resp.job_id == "abc"
    assert resp.estimate_lo > 0
    assert resp.estimate_hi >= resp.estimate_lo
    assert resp.estimate_lo <= resp.estimate_midpoint <= resp.estimate_hi
    assert 0.0 <= resp.confidence <= 1.0
    assert resp.model_version == "rikki-pricing-v0.1.0"


def test_ood_category_caps_confidence(trained_artifacts):
    engine = InferenceEngine.load(trained_artifacts, model_version="v")
    req = PredictRequest(
        job_id="ood",
        service_category="Roofing",  # not a production vertical
        zip_code="78704",
        job_description="reshingle roof",
    )
    resp = engine.predict(req)
    assert resp.confidence < 0.5


def test_high_midpoint_caps_confidence(trained_artifacts):
    engine = InferenceEngine.load(trained_artifacts, model_version="v")
    req = PredictRequest(
        job_id="big",
        service_category="Remodeling",
        zip_code="78704",
        job_description="full bathroom remodel",
        original_estimate=15000,
        original_estimate_lo=10000,
        original_estimate_hi=20000,
    )
    resp = engine.predict(req)
    assert resp.confidence < 0.5
