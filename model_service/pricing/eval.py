"""Eval harness: report blended MAPE (CV across all 411 priced rows) and
real-only MAPE (on the 27-row holdout subset).

Both metrics are computed from 5-fold CV out-of-fold predictions on all
priced rows. Real-only MAPE filters the OOF predictions to the 27 rows
identified as most likely human-priced (high deviation from original_estimate).

This protocol gives every prediction in both metrics the same out-of-fold
guarantee — no prediction comes from a model trained on its own row.
"""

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
    parser.add_argument("--num-boost-rounds", type=int, default=300)
    parser.add_argument("--use-census", action="store_true")
    parser.add_argument("--census-parquet", type=Path, default=Path("../data/external/census_acs.parquet"))
    parser.add_argument("--use-tfidf", action="store_true")
    parser.add_argument("--tfidf-max-features", type=int, default=200)
    parser.add_argument("--use-embeddings", action="store_true")
    parser.add_argument("--embedding-components", type=int, default=32)
    parser.add_argument("--use-scope", action="store_true")
    parser.add_argument("--scope-cache-path", type=Path, default=Path("../data/external/scope_extractions.json"))
    args = parser.parse_args()

    df = load_dataset(args.data)
    # Re-derive the 27-row "real-only" subset for the real-only metric.
    _, holdout_df = split_real_only_holdout(df, args.holdout_size, args.seed)
    real_only_job_ids = set(holdout_df["job_id"].tolist())

    model_bundle = joblib.load(args.model / "model.pkl")
    log_target = model_bundle["log_target"]
    stats = json.loads((args.model / "training_stats.json").read_text())
    blend_alpha = float(stats.get("blend_alpha", 1.0))

    # All 411 priced rows participate in CV.
    priced = df[df["is_priced"]].reset_index(drop=True).copy()
    y = priced["final_price"].to_numpy()
    oe = priced["original_estimate"].to_numpy()

    kf = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    oof_preds = np.zeros_like(y, dtype=float)
    for tr, va in kf.split(priced):
        fold_pipe = FeaturePipeline(
            use_census=args.use_census,
            census_parquet=args.census_parquet if args.use_census else None,
            use_tfidf=args.use_tfidf,
            tfidf_max_features=args.tfidf_max_features,
            use_embeddings=args.use_embeddings,
            embedding_components=args.embedding_components,
            use_scope=args.use_scope,
            scope_cache_path=args.scope_cache_path if args.use_scope else None,
        )
        fold_pipe.fit(priced.iloc[tr])
        Xt = fold_pipe.transform(priced.iloc[tr])
        Xv = fold_pipe.transform(priced.iloc[va])
        booster = _train_one(Xt, y[tr], log_target, args.num_boost_rounds, args.seed)
        raw = booster.predict(Xv)
        oof_preds[va] = np.expm1(raw) if log_target else raw
    oof_preds = np.clip(oof_preds, 1.0, None)

    # Apply the blend with original_estimate to match inference behavior.
    blended_preds = oof_preds.copy()
    mask = ~np.isnan(oe)
    blended_preds[mask] = blend_alpha * oof_preds[mask] + (1.0 - blend_alpha) * oe[mask]

    blended_mape = _mape(y, blended_preds)
    oof_preds = blended_preds

    # Real-only subset metric: filter OOF preds to the real-only rows.
    real_mask = priced["job_id"].isin(real_only_job_ids).to_numpy()
    real_only_mape = _mape(y[real_mask], oof_preds[real_mask])

    report = {
        "blended_mape": blended_mape,
        "real_only_mape": real_only_mape,
        "blended_baseline": BLENDED_BASELINE,
        "real_only_baseline": REAL_ONLY_BASELINE,
        "blended_beat": blended_mape < BLENDED_BASELINE,
        "real_only_beat": real_only_mape < REAL_ONLY_BASELINE,
        "n_blended": int(len(y)),
        "n_real_only": int(real_mask.sum()),
    }
    print(json.dumps(report, indent=2))
    return 0 if (report["blended_beat"] and report["real_only_beat"]) else 1


if __name__ == "__main__":
    sys.exit(main())
