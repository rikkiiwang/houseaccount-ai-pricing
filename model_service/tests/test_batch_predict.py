"""Tests for InferenceEngine.predict_batch — must match per-row predict() exactly."""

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


def _sample_requests():
    return [
        # Blended path (original_estimate present).
        PredictRequest(
            job_id="a",
            service_category="Plumbing",
            zip_code="78704",
            job_description="50-gallon gas water heater replacement",
            original_estimate=1850,
            original_estimate_lo=1500,
            original_estimate_hi=2200,
        ),
        # GBM-only path (no original_estimate).
        PredictRequest(
            job_id="b",
            service_category="Electrical",
            zip_code="78704",
            job_description="install ceiling fan",
        ),
        # OOD category — confidence should be capped.
        PredictRequest(
            job_id="c",
            service_category="Roofing",
            zip_code="99501",
            job_description="full roof replacement",
            original_estimate=12000,
        ),
    ]


def test_batch_matches_per_row_predict(trained_artifacts):
    engine = InferenceEngine.load(trained_artifacts, model_version="rikki-pricing-v0.1.0")
    reqs = _sample_requests()

    batch = engine.predict_batch(reqs)
    one_by_one = [engine.predict(r) for r in reqs]

    assert batch == one_by_one  # pydantic models compare field-by-field
    assert [r.job_id for r in batch] == ["a", "b", "c"]


def test_batch_empty_returns_empty(trained_artifacts):
    engine = InferenceEngine.load(trained_artifacts, model_version="v")
    assert engine.predict_batch([]) == []


def test_batch_large_input(trained_artifacts):
    engine = InferenceEngine.load(trained_artifacts, model_version="v")
    base = _sample_requests()[0]
    reqs = [base.model_copy(update={"job_id": f"job-{i}"}) for i in range(400)]
    out = engine.predict_batch(reqs)
    assert len(out) == 400
    assert out[0].job_id == "job-0"
    assert out[-1].job_id == "job-399"
