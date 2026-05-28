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

from pricing.calibration import ConfidenceCalibrator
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


def _learn_blend_alpha(
    train_df: pd.DataFrame,
    log_target: bool,
    cv_folds: int,
    num_boost_rounds: int,
    seed: int,
    pipeline_kwargs: dict,
) -> float:
    """Find the GBM/original_estimate blend that minimizes CV MAPE.

    Returns alpha ∈ [0.0, 1.0] where the final midpoint at inference is
    alpha * gbm_pred + (1 - alpha) * original_estimate.
    """
    y = train_df["final_price"].to_numpy()
    oe = train_df["original_estimate"].to_numpy()
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    oof = np.zeros_like(y, dtype=float)
    for tr, va in kf.split(train_df):
        fold_pipe = FeaturePipeline(**pipeline_kwargs)
        fold_pipe.fit(train_df.iloc[tr])
        Xt = fold_pipe.transform(train_df.iloc[tr])
        Xv = fold_pipe.transform(train_df.iloc[va])
        booster = _train_one(Xt, y[tr], log_target, num_boost_rounds, seed)
        raw = booster.predict(Xv)
        oof[va] = np.expm1(raw) if log_target else raw
    oof = np.clip(oof, 1.0, None)

    # Skip rows where original_estimate is null for the alpha search.
    mask = ~np.isnan(oe)
    if mask.sum() == 0:
        return 1.0
    best_alpha, best_mape = 1.0, float("inf")
    for alpha in np.arange(0.0, 1.005, 0.05):
        blend = alpha * oof[mask] + (1.0 - alpha) * oe[mask]
        m = float(np.mean(np.abs((blend - y[mask]) / y[mask])))
        if m < best_mape:
            best_alpha, best_mape = float(alpha), m
    return round(best_alpha, 2)


def _fit_calibrator(
    train_df: pd.DataFrame,
    log_target: bool,
    cv_folds: int,
    num_boost_rounds: int,
    seed: int,
    pipeline_kwargs: dict,
) -> ConfidenceCalibrator:
    """Fit isotonic calibration mapping raw width-confidence → interval hit rate."""
    y = train_df["final_price"].to_numpy()
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    raw_conf = np.zeros_like(y, dtype=float)
    hits = np.zeros_like(y, dtype=float)
    for tr, va in kf.split(train_df):
        fp = FeaturePipeline(**pipeline_kwargs)
        fp.fit(train_df.iloc[tr])
        Xt = fp.transform(train_df.iloc[tr])
        Xv = fp.transform(train_df.iloc[va])
        p10 = _train_quantile(Xt, y[tr], 0.10, num_boost_rounds, seed)
        p90 = _train_quantile(Xt, y[tr], 0.90, num_boost_rounds, seed)
        lo = np.clip(p10.predict(Xv), 1.0, None)
        hi = np.clip(p90.predict(Xv), 1.0, None)
        mid = np.maximum((lo + hi) / 2.0, 1.0)
        width = hi - lo
        rc = np.clip(1.0 - (width / np.maximum(mid * 1.5, 1.0)), 0.0, 1.0)
        yv = y[va]
        raw_conf[va] = rc
        hits[va] = ((yv >= lo) & (yv <= hi)).astype(float)
    return ConfidenceCalibrator().fit(raw_conf, hits)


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
    parser.add_argument("--use-census", action="store_true")
    parser.add_argument("--census-parquet", type=Path, default=Path("../data/external/census_acs.parquet"))
    parser.add_argument("--use-tfidf", action="store_true")
    parser.add_argument("--tfidf-max-features", type=int, default=200)
    parser.add_argument("--use-embeddings", action="store_true")
    parser.add_argument("--embedding-components", type=int, default=32)
    parser.add_argument("--use-scope", action="store_true")
    parser.add_argument("--scope-cache-path", type=Path, default=Path("../data/external/scope_extractions.json"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data)
    train_df, holdout_df = split_real_only_holdout(df, args.holdout_size, args.seed)

    pipeline_kwargs = {
        "use_census": args.use_census,
        "census_parquet": args.census_parquet if args.use_census else None,
        "use_tfidf": args.use_tfidf,
        "tfidf_max_features": args.tfidf_max_features,
        "use_embeddings": args.use_embeddings,
        "embedding_components": args.embedding_components,
        "use_scope": args.use_scope,
        "scope_cache_path": args.scope_cache_path if args.use_scope else None,
    }
    pipeline = FeaturePipeline(**pipeline_kwargs)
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

    # Learn the blend weight between GBM and original_estimate via CV.
    # Final midpoint = blend_alpha * gbm_pred + (1 - blend_alpha) * original_estimate.
    # When original_estimate is null at inference, blend_alpha is treated as 1.0.
    blend_alpha = _learn_blend_alpha(
        train_df, log_target, args.cv_folds, args.num_boost_rounds, args.seed, pipeline_kwargs
    )

    # Isotonic confidence calibration fit on CV interval-hit rates.
    calibrator = _fit_calibrator(
        train_df, log_target, args.cv_folds, args.num_boost_rounds, args.seed, pipeline_kwargs
    )
    joblib.dump(calibrator, args.out / "calibrator.pkl")

    stats = {
        "best_target": best_target,
        "cv_mape": best_cv_mape,
        "cv_mape_linear": cv_linear,
        "cv_mape_log": cv_log,
        "n_train": len(train_df),
        "n_holdout": len(holdout_df),
        "holdout_job_ids": holdout_df["job_id"].tolist(),
        "median_training_range": median_training_range,
        "blend_alpha": blend_alpha,
    }
    (args.out / "training_stats.json").write_text(json.dumps(stats, indent=2))

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
