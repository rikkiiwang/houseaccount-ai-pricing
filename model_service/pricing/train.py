"""Train Stage-1 GBM on the 411 priced rows.

Trains two LightGBM regressors (linear final_price and log(final_price)),
selects the better one by 5-fold CV MAPE, then refits on the full training set
(excluding the real-only holdout). Writes:

  artifacts/
    feature_pipeline.pkl
    model.pkl
    quantile_models.pkl
    training_stats.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from pricing.data import load_dataset, split_real_only_holdout
from pricing.features import FeaturePipeline


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs((y_pred - y_true) / y_true)))


def _train_one(
    X: pd.DataFrame,
    y: np.ndarray,
    log_target: bool,
    num_boost_rounds: int,
    seed: int,
) -> lgb.Booster:
    y_train = np.log1p(y) if log_target else y
    params = {
        "objective": "regression",
        "metric": "mape" if not log_target else "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_data_in_leaf": 5,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "verbosity": -1,
        "seed": seed,
    }
    dataset = lgb.Dataset(X, label=y_train)
    return lgb.train(params, dataset, num_boost_round=num_boost_rounds)


def _train_quantile(
    X: pd.DataFrame,
    y: np.ndarray,
    quantile: float,
    num_boost_rounds: int,
    seed: int,
) -> lgb.Booster:
    params = {
        "objective": "quantile",
        "alpha": quantile,
        "metric": "quantile",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 5,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "verbosity": -1,
        "seed": seed,
    }
    dataset = lgb.Dataset(X, label=y)
    return lgb.train(params, dataset, num_boost_round=num_boost_rounds)


def _cv_mape(
    X: pd.DataFrame,
    y: np.ndarray,
    log_target: bool,
    cv_folds: int,
    num_boost_rounds: int,
    seed: int,
) -> float:
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    preds = np.zeros_like(y, dtype=float)
    for train_idx, val_idx in kf.split(X):
        Xt = X.iloc[train_idx]
        yt = y[train_idx]
        booster = _train_one(Xt, yt, log_target, num_boost_rounds, seed)
        raw = booster.predict(X.iloc[val_idx])
        preds[val_idx] = np.expm1(raw) if log_target else raw
    preds = np.clip(preds, 1.0, None)
    return _mape(y, preds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--num-boost-rounds", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-size", type=int, default=27)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data)
    train_df, holdout_df = split_real_only_holdout(df, args.holdout_size, args.seed)

    pipeline = FeaturePipeline()
    X = pipeline.fit_transform(train_df)
    y = train_df["final_price"].to_numpy()

    cv_linear = _cv_mape(X, y, False, args.cv_folds, args.num_boost_rounds, args.seed)
    cv_log = _cv_mape(X, y, True, args.cv_folds, args.num_boost_rounds, args.seed)

    log_target = cv_log < cv_linear
    best_target = "log" if log_target else "linear"
    best_cv_mape = min(cv_linear, cv_log)

    booster = _train_one(X, y, log_target, args.num_boost_rounds, args.seed)

    joblib.dump(pipeline, args.out / "feature_pipeline.pkl")
    joblib.dump({"booster": booster, "log_target": log_target}, args.out / "model.pkl")

    # Quantile regressors for lo/hi bounds.
    p10 = _train_quantile(X, y, 0.10, args.num_boost_rounds, args.seed)
    p90 = _train_quantile(X, y, 0.90, args.num_boost_rounds, args.seed)
    joblib.dump({"p10": p10, "p90": p90}, args.out / "quantile_models.pkl")

    median_training_range = float(
        (train_df["estimate_hi"] - train_df["estimate_lo"]).dropna().median()
    )

    stats = {
        "best_target": best_target,
        "cv_mape": best_cv_mape,
        "cv_mape_linear": cv_linear,
        "cv_mape_log": cv_log,
        "n_train": len(train_df),
        "n_holdout": len(holdout_df),
        "holdout_job_ids": holdout_df["job_id"].tolist(),
        "median_training_range": median_training_range,
    }
    (args.out / "training_stats.json").write_text(json.dumps(stats, indent=2))

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
