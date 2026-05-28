"""Tests for training script."""

import json
import subprocess
from pathlib import Path

import joblib


def test_train_writes_artifacts(tmp_path, data_csv_path):
    out_dir = tmp_path / "artifacts"
    result = subprocess.run(
        ["python", "-m", "pricing.train",
         "--data", str(data_csv_path),
         "--out", str(out_dir),
         "--cv-folds", "3",
         "--num-boost-rounds", "50",
         "--seed", "42"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (out_dir / "model.pkl").exists()
    assert (out_dir / "feature_pipeline.pkl").exists()
    assert (out_dir / "training_stats.json").exists()
    stats = json.loads((out_dir / "training_stats.json").read_text())
    assert "cv_mape" in stats
    assert "best_target" in stats  # "linear" or "log"
    assert stats["best_target"] in {"linear", "log"}


def test_trained_model_loads_and_predicts(tmp_path, data_csv_path):
    out_dir = tmp_path / "artifacts"
    subprocess.run(
        ["python", "-m", "pricing.train",
         "--data", str(data_csv_path),
         "--out", str(out_dir),
         "--cv-folds", "3",
         "--num-boost-rounds", "50"],
        check=True,
    )
    model = joblib.load(out_dir / "model.pkl")
    pipeline = joblib.load(out_dir / "feature_pipeline.pkl")
    # Predict on the same training data; predictions should be positive.
    from pricing.data import load_dataset
    df = load_dataset(data_csv_path)
    X = pipeline.transform(df[df["is_priced"]].head(5))
    booster = model["booster"]
    raw = booster.predict(X)
    import numpy as np
    preds = np.expm1(raw) if model["log_target"] else raw
    assert (preds > 0).all()
