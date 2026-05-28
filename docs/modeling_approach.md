# Modeling Approach

## Problem

Predict the final price of a home-service job from a booking payload, returning a
price range, a point estimate, and a calibrated confidence. Two MAPE targets must
be beaten: blended MAPE on the 411 priced rows (baseline 11.6%) and real-only MAPE
on a held-out real-priced subset (baseline ~40%).

## Data

- 1,432 rows, 18 service categories; 411 have a `final_price` (the supervised signal).
- No structured scope fields — scope lives in `job_description` free text.
- Every row carries the previous model's `original_estimate` (lo/mid/hi), which is a
  strong baseline: echoing `original_estimate` alone scores ~11.6% MAPE.

## Features (v0.2.0)

- **Category** one-hot (18), normalized title-case ↔ kebab-case.
- **Subtype** target-encoded against `final_price` with Bayesian smoothing.
- **ZIP** → (optional) Census ACS demographics: median income, housing units,
  owner-occupied %, median home value, population. National-median fallback.
  Opt-in via a free Census API key.
- **Deadline** ordinal; **booking month** cyclical (sin/cos).
- **original_estimate** lo/mid/hi (imputed + missingness flag).
- **TF-IDF** over `job_description` (top-200 terms, 1–2 grams). Shipped.
- **Embeddings** (MiniLM + PCA): built and tested, but disabled in the shipped GBM
  after ablation showed it slightly worsened MAPE on this small dataset. Retained for
  the Plan 3 RAG retriever.

## Model

- **LightGBM** regressor; linear vs `log(final_price)` target chosen by 5-fold CV MAPE.
- **Quantile regressors** at P10/P90 for the lo/hi bounds.
- **Blend with baseline:** the GBM alone (~12% MAPE) does not beat the strong
  `original_estimate` baseline, so a single CV-learned weight `α` blends
  `α·gbm + (1−α)·original_estimate` (lands at α ≈ 0.45–0.5). This guarantees we never
  lose much to baseline while capturing signal where the GBM has it.

## Confidence & out-of-distribution handling

- Raw confidence = interval width relative to midpoint, then **isotonic-calibrated**
  against the empirical CV interval-hit rate (when we say 0.8, the interval covers the
  true price ~80% of the time).
- **OOD ceiling (hard, per brief):** confidence is capped below 0.5 when midpoint
  > $5,000, interval > 3× median training range, or the category is outside the 10
  production verticals. OOD inputs are passed through (never rejected) with low
  confidence so the marketplace can route them.

## Results

| Metric | Baseline | v0.1.0 | v0.2.0 |
| --- | --- | --- | --- |
| Blended MAPE (411, 5-fold CV) | 11.6% | 11.02% | **10.90%** |
| Real-only MAPE (27-row holdout) | ~40% | 17.95% | **17.96%** |

## The LLM layer (Plan 3): built, ablated, not shipped

A full LLM layer was built behind a mockable client: per-category scope extraction
(Haiku, live over all 411 priced rows), a kNN retriever over MiniLM embeddings, a
RAG-LLM pricer over retrieved comparables, and a stacking meta-learner. Every piece is
unit-tested. The ablation result was a deliberate negative:

- **Scope-as-GBM-feature:** TF-IDF 0.1090 → +scope 0.1095 blended. No gain on the binding metric.
- **RAG-as-pricer:** gbm-only 0.1184, **rag-only 0.7315**, baseline 0.1156, stacked 0.1157.
  The stacking meta-learner learned coefficients `[gbm 0.149, rag 0.000, oe 0.873]` — it
  **zeroed out the RAG signal**.

On 411 rows with a dominant `original_estimate` baseline, classical ML + baseline blending
wins, so the LLM layer does not enter the shipped predictor. The shipped model is the
v0.2.0 TF-IDF blend. Building the sophisticated thing, measuring it honestly, and shipping
the simpler model is the intended outcome.

## What we'd do next

- A larger labeled set would likely let the embeddings, scope features, and Census
  features contribute rather than add variance.
- Re-run the LLM pricer once the comparables span tighter price bands per category, and
  feed `original_estimate` into the RAG prompt (its absence was a likely cause of the
  0.73 standalone MAPE).
