"""Tests for quantile regressor training."""

import subprocess

import joblib


def test_train_emits_quantile_models(tmp_path, data_csv_path):
    out_dir = tmp_path / "artifacts"
    subprocess.run(
        ["python", "-m", "pricing.train",
         "--data", str(data_csv_path),
         "--out", str(out_dir),
         "--cv-folds", "3",
         "--num-boost-rounds", "50"],
        check=True,
    )
    qmodels = joblib.load(out_dir / "quantile_models.pkl")
    assert "p10" in qmodels
    assert "p90" in qmodels


def test_quantile_bounds_order(tmp_path, data_csv_path):
    out_dir = tmp_path / "artifacts"
    subprocess.run(
        ["python", "-m", "pricing.train",
         "--data", str(data_csv_path),
         "--out", str(out_dir),
         "--cv-folds", "3",
         "--num-boost-rounds", "50"],
        check=True,
    )
    from pricing.data import load_dataset
    pipeline = joblib.load(out_dir / "feature_pipeline.pkl")
    qmodels = joblib.load(out_dir / "quantile_models.pkl")
    df = load_dataset(data_csv_path)
    X = pipeline.transform(df[df["is_priced"]].head(10))
    p10 = qmodels["p10"].predict(X)
    p90 = qmodels["p90"].predict(X)
    # On the majority of rows, p10 < p90.
    assert (p10 < p90).mean() >= 0.8
