"""Eval harness: report blended MAPE (via CV) and real-only MAPE (on holdout)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import KFold

from pricing.data import load_dataset, split_real_only_holdout
from pricing.features import FeaturePipeline
from pricing.train import _train_one

BLENDED_BASELINE = 0.116
REAL_ONLY_BASELINE = 0.40


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs((y_pred - y_true) / y_true)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-size", type=int, default=27)
    args = parser.parse_args()

    df = load_dataset(args.data)
    train_df, holdout_df = split_real_only_holdout(df, args.holdout_size, args.seed)

    pipeline_full: FeaturePipeline = joblib.load(args.model / "feature_pipeline.pkl")
    model_bundle = joblib.load(args.model / "model.pkl")
    log_target = model_bundle["log_target"]

    # Blended MAPE: CV out-of-fold predictions on the priced training set.
    y_train = train_df["final_price"].to_numpy()
    kf = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    blended_preds = np.zeros_like(y_train, dtype=float)
    for tr, va in kf.split(train_df):
        fold_pipe = FeaturePipeline()
        fold_pipe.fit(train_df.iloc[tr])
        Xt = fold_pipe.transform(train_df.iloc[tr])
        Xv = fold_pipe.transform(train_df.iloc[va])
        booster = _train_one(Xt, y_train[tr], log_target, 300, args.seed)
        raw = booster.predict(Xv)
        blended_preds[va] = np.expm1(raw) if log_target else raw
    blended_preds = np.clip(blended_preds, 1.0, None)

    # Holdout predictions using the full trained model.
    X_hold = pipeline_full.transform(holdout_df)
    raw_h = model_bundle["booster"].predict(X_hold)
    hold_preds = np.expm1(raw_h) if log_target else raw_h
    hold_preds = np.clip(hold_preds, 1.0, None)
    y_hold = holdout_df["final_price"].to_numpy()

    blended_y = np.concatenate([y_train, y_hold])
    blended_pred_all = np.concatenate([blended_preds, hold_preds])

    blended_mape = _mape(blended_y, blended_pred_all)
    real_only_mape = _mape(y_hold, hold_preds)

    report = {
        "blended_mape": blended_mape,
        "real_only_mape": real_only_mape,
        "blended_baseline": BLENDED_BASELINE,
        "real_only_baseline": REAL_ONLY_BASELINE,
        "blended_beat": blended_mape < BLENDED_BASELINE,
        "real_only_beat": real_only_mape < REAL_ONLY_BASELINE,
        "n_blended": int(len(blended_y)),
        "n_real_only": int(len(y_hold)),
    }
    print(json.dumps(report, indent=2))
    return 0 if (report["blended_beat"] and report["real_only_beat"]) else 1


if __name__ == "__main__":
    sys.exit(main())
