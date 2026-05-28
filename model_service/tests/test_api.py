"""Tests for the FastAPI service."""

import os
import subprocess

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory, data_csv_path):
    out_dir = tmp_path_factory.mktemp("artifacts")
    subprocess.run(
        ["python", "-m", "pricing.train",
         "--data", str(data_csv_path),
         "--out", str(out_dir),
         "--cv-folds", "3",
         "--num-boost-rounds", "50"],
        check=True,
    )
    os.environ["PRICING_ARTIFACT_DIR"] = str(out_dir)
    os.environ["MODEL_VERSION"] = "rikki-pricing-test-v1"
    import importlib

    import pricing.api as api_mod
    importlib.reload(api_mod)
    return TestClient(api_mod.app)


def test_health_endpoint(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_endpoint_valid_payload(client):
    payload = {
        "job_id": "x1",
        "service_category": "Plumbing",
        "service_subtype": "Water Heater Replacement",
        "zip_code": "78704",
        "job_description": "50-gallon gas water heater stopped working",
        "deadline": "Within 1-2 weeks",
        "booking_month": "2026-05",
        "original_estimate": 1850,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["job_id"] == "x1"
    assert body["estimate_lo"] > 0
    assert body["estimate_hi"] >= body["estimate_lo"]
    assert 0 <= body["confidence"] <= 1
    assert body["model_version"] == "rikki-pricing-test-v1"


def test_predict_endpoint_minimal_required_payload(client):
    payload = {
        "job_id": "x2",
        "service_category": "Plumbing",
        "zip_code": "78704",
        "job_description": "fix leaky faucet",
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200


def test_predict_endpoint_missing_required_field(client):
    payload = {"job_id": "x3", "service_category": "Plumbing", "zip_code": "78704"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422  # FastAPI validation error
