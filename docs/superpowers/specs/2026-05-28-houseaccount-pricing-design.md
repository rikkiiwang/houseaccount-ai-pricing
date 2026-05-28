# HouseAccount AI Pricing Model — Design Spec

**Date:** 2026-05-28
**Status:** Draft, pending user review
**Target submission:** Gauntlet capstone, ~10-day build

## 1. Goals & Non-Goals

### Goals

Ship `POST /.netlify/functions/pricing-estimate` that:

- Accepts the booking payload defined in Appendix A of the project brief.
- Returns `estimate_lo`, `estimate_hi`, `estimate_midpoint`, `confidence ∈ [0,1]`, `model_version`, and the wrapper `{ ok: true, job_id: ... }` on success.
- Beats blended MAPE 11.6% on the full 411-row priced subset.
- Beats real-only MAPE ~40% on the 27-row held-out real subset.
- Returns `confidence < 0.5` for out-of-distribution inputs per the brief's definition (midpoint > $5K, range > 3× median, or category outside the 10 production verticals).
- Adheres to the HouseAccount Rails style guide.
- Has a README that a new engineer can clone and run in under 15 minutes.
- Integrates with the HouseAccount staging endpoint end-to-end.

### Non-goals

- Browser frontend, CORS-aware UI.
- Multi-tenant auth, per-candidate scoping.
- Async webhook pattern.
- Sustained-load benchmarking beyond the per-request 2s target.
- Cache controls (`ETag`, `Cache-Control`) on the response.

## 2. Architecture

Two co-located processes, run by `docker-compose` for dev and as a single Fly.io app with two processes for prod.

```
       ┌─────────────────────────────────────────────┐
       │  Rails 7 API (port 3000)                    │
       │  - Bearer auth (constant-time compare)      │
       │  - Validates payload per Appendix A         │
       │  - Idempotency check (Postgres on job_id)   │
       │  - Calls Python model service (loopback)    │
       │  - Maps response → HouseAccount schema      │
       │  - Logs prediction for eval                 │
       └────────────────┬────────────────────────────┘
                        │ HTTP (loopback, port 8001)
                        ▼
       ┌─────────────────────────────────────────────┐
       │  Python Model Service (FastAPI, port 8001)  │
       │  - Loads pickled GBM + quantile regressors  │
       │  - Loads sentence-transformer model         │
       │  - Loads training corpus for kNN retrieval  │
       │  - LLM scope extractor (cached) + RAG       │
       │  - Returns lo/hi/midpoint/confidence/parts  │
       └─────────────────────────────────────────────┘
```

### Why two processes, not Rails-only

Ruby lacks production-grade XGBoost/LightGBM and sentence-transformers. PyCall in-process is fragile. A sidecar with a tiny HTTP contract is cleaner and matches the brief's "Clear separation between data layer, model layer, and API layer."

### Why Rails fronts the public endpoint

Brief explicitly prefers Rails. The style guide applies to the API surface. Rails handles auth, validation, idempotency, audit logging — areas where convention matters and Rails is most idiomatic. Python serves a single internal endpoint with the model.

### Endpoint path

Rails routes `POST /.netlify/functions/pricing-estimate` as a literal path alias to preserve Appendix A's contract.

## 3. Model Architecture (Stacked: GBM + LLM)

### Stage 1 — GBM baseline (days 1–3)

**Features:**

- `service_category`: one-hot, 18 dimensions.
- `service_subtype`: target-encoded against `final_price` with leave-one-out smoothing.
- `zip_code` → Census ACS join: median household income, housing unit count, urban/rural classification, owner-occupied %, median home value (5 numeric features).
- `booking_month` → month-of-year cyclical (sin/cos).
- `deadline` → ordinal: ASAP=3, 1–2 weeks=2, 1 month=1, flexible=0.
- `original_estimate`, `original_estimate_lo`, `original_estimate_hi` as 3 features (null-imputed and flagged).
- `job_description`: TF-IDF top-200 + character length + word count.

**Models:**

- Two LightGBM regressors: one on `final_price`, one on `log(final_price)`. Pick by CV MAPE.
- Quantile regression at P10 and P90 for `estimate_lo` / `estimate_hi`.

**Training set:** 411 priced rows (have `final_price`). The other 1,021 rows are reserved for unsupervised use (TF-IDF fit, embedding corpus) only.

**Blend-with-baseline (added during Plan 1 implementation):** With Stage-1 features alone, the GBM's MAPE is ~12% — worse than just echoing `original_estimate` (the 11.6% baseline). The training pipeline therefore learns a single scalar `blend_alpha ∈ [0, 1]` via CV grid search that minimizes MAPE of `alpha * gbm_pred + (1 - alpha) * original_estimate`. Inference applies this blend whenever `original_estimate` is present in the request (so the lo/hi/midpoint blend toward baseline by `(1 - alpha)`), guaranteeing we never lose to baseline by more than the slack the blend introduces. Empirically lands at alpha ≈ 0.45 on this dataset, dropping blended MAPE to 11.02%. Plan 2 will replace this with the stacked meta-learner that also includes LLM-derived features.

### Stage 2 — LLM scope features (days 4–6)

**Scope extractor (Claude Haiku):**

Category-aware extraction. Mirrors the per-category questionnaires that Thumbtack and Yelp's Request-a-Quote use in their UI — same proven scope signals, captured from free text instead of a form.

Two-layer schema. The extractor always emits **universal fields** plus **category-specific fields** matching the inbound `service_category`. Unknown categories fall through to the default schema.

**Universal fields (always extracted):**

```json
{
  "urgency_signal": "high|med|low",
  "materials_provided_by_customer": false,
  "two_story": false,
  "weekend_or_evening_required": false,
  "accessibility_concerns": false,
  "scope_complexity_1_5": 3
}
```

**Category-specific schemas (top categories — full list in `model_service/pricing/schemas.py`):**

```jsonc
// plumbing
{ "fixture_type": "sink|toilet|water_heater|...|other",
  "problem_type": "install|repair|replace|leak|other",
  "permit_likely": false }

// electrical
{ "work_type": "install|repair|upgrade|inspection",
  "fixture_count": 0,
  "panel_work_required": false }

// hvac
{ "system_type": "central|split|window|other",
  "tonnage_or_btu": null,
  "work_type": "install|repair|maintenance|replace",
  "age_years": null }

// indoor-cleaning / exterior-cleaning
{ "bedroom_count": 0,
  "bathroom_count": 0,
  "sqft_estimate": null,
  "has_pets": false,
  "deep_clean": false,
  "move_in_out": false,
  "frequency": "one_time|recurring",
  "extras": ["window_interior", "window_exterior", "fridge", "cabinets", "laundry"] }

// handyman
{ "task_count": 1,
  "estimated_hours": null,
  "tools_from_pro": false }

// landscaping-lawn / irrigation
{ "lot_sqft": null,
  "work_type": "mow|install|repair|design",
  "frequency": "one_time|recurring" }

// painting
{ "surface_type": "interior|exterior",
  "sqft_or_room_count": null,
  "ceilings_included": false,
  "prep_required": false,
  "paint_provided_by_customer": false }

// pest-control / tick-mosquito-treatment
{ "pest_type": "string",
  "treatment_type": "one_time|recurring",
  "property_sqft": null }

// default (roofing, remodeling, flooring, appliance repair, auto, chimney, exterior, general contractor, moving, pool)
{ "work_type": "string",
  "estimated_hours": null,
  "materials_needed": false }
```

Cached in Postgres by `sha256(description, service_category)`. One-shot Haiku call with structured-output (tool-use) mode. Default values used for any field the LLM cannot determine — never null-block the pipeline.

**Why category-aware:** A single generic schema (e.g., always asking `sqft_estimate` and `fixture_count`) wastes tokens on fields that don't matter for the category and loses signal on fields that do. The category-specific schemas are the same scope dimensions Thumbtack collects through its questionnaire UI; we capture them from free text. Borrowed pattern, validated by their scale.

**Embeddings:**

Local `sentence-transformers/all-MiniLM-L6-v2` (384-dim, free, deterministic). PCA-reduce to 32-dim using a transform fit on the training corpus to keep the GBM feature count reasonable.

**Retrain GBM v2:** All Stage 1 features + universal scope fields (6) + category-specific fields (variable, one-hot/numeric per schema above; ~5-10 per request) + 32 embedding dims. The GBM handles category × feature interactions natively, so no separate model per category is needed.

> **Implementation status (v0.2.0, Plan 2).** The credential-free portion of Stage 2 shipped: TF-IDF over `job_description`, sentence-transformer embeddings (builder built, RAG-reused), Census ACS join (opt-in via free `CENSUS_API_KEY`), and isotonic confidence calibration. Ablation on this dataset: TF-IDF improved blended MAPE (0.1102 → 0.1090), embeddings slightly worsened it, so **only TF-IDF is enabled in the shipped GBM** while the embedding builder is retained for Plan 3's RAG retriever. The **LLM scope extractor** (the per-category schemas above) is deferred to Plan 3 because it needs `ANTHROPIC_API_KEY`. Final v0.2.0: blended MAPE 10.90%, real-only 17.96%.

**Optional layer — deterministic adders for sparse categories:** For any service category with fewer than ~20 priced training rows (auto, chimney, pool, moving in our dataset), the GBM cannot reliably learn coefficients. For those categories we apply hand-tuned multiplicative adders on top of `original_estimate` based on extracted scope (e.g., `+30% if two_story`, `+50% if deep_clean`). This is Handy's "extras as deterministic adders" pattern. Coefficients written to `model_service/pricing/adders.yml`, version-controlled, applied only when category data density falls below threshold. Day 7 polish — not v1.

### Stage 3 — RAG-LLM pricer + stacked blend (days 7–9)

> **Implementation status (v0.3.0, Plan 3).** All Stage 2/3 LLM components shipped as tested,
> reusable code: per-category scope extraction (Haiku, live over all 411 priced rows), kNN
> retriever over MiniLM embeddings, RAG pricer, and stacking meta-learner — 63 unit tests, all
> behind a mockable `LLMClient`. **Ablation verdict: the LLM layer does not improve the metric on
> this dataset, so it is NOT in the shipped predictor.** Scope-as-feature: 0.1090 → 0.1095 blended
> (no gain). RAG-as-pricer: 0.7315 standalone MAPE; the stacking meta-learner zeroed its
> coefficient (`[gbm 0.149, rag 0.000, oe 0.873]`). The shipped model remains the v0.2.0 TF-IDF +
> baseline-blend at blended 10.90% / real-only 17.96%. With a larger labeled set or a pricer that
> also consumes `original_estimate`, RAG could plausibly contribute; left as documented future work.

**Retriever:** Embed the inbound `job_description`, retrieve top-k=8 nearest priced training jobs in the same `service_category` (or across categories if the category is OOD). Return job_description, final_price, ZIP, deadline of each.

**RAG pricer:** Claude prompt with the booking + retrieved comparables; ask for `{midpoint, lo, hi, confidence, one_sentence_reasoning}`. Structured output.

**Stacked meta-learner:** Linear regression fit on out-of-fold predictions. Inputs: GBM midpoint, LLM midpoint, `original_estimate`. Output: final midpoint. Same stacking applied to lo/hi (or take the wider of the two intervals for safety, decide empirically).

**Day 10:** Polish, demo video, AI_USAGE.md, modeling_approach.md, README onboarding test (timer + new engineer), submission.

## 4. Confidence Calibration & OOD Detection

### Why confidence matters as a product signal

A scan of TaskRabbit, Thumbtack, Angi, Handy, and Porch shows none of them expose model confidence to either side of the marketplace. They either hide variance under a single "fixed price" (Angi/Handy) or punt to an auction of provider quotes (Thumbtack/Yelp). HouseAccount's `confidence` field is therefore both a calibration concern **and** a product differentiator — it gives the downstream booking layer a routing signal: high confidence → display as a single fixed price (Angi-style); medium confidence → display as a range; low confidence → drop into "we'll confirm onsite / request quote" mode (Yelp-style). Our job in this spec is to make the number trustworthy enough to act on.

Final `confidence` is `min(calibrated_value, ood_ceiling)`.

### Calibrated value (continuous, [0, 1])

Two inputs combined via a small learned function (logistic regression on CV residuals):

1. **Interval width** from quantile regression, normalized by median observed range.
2. **kNN distance** in the (scope + embedding + Census) feature space from the inbound request to its 5 nearest training neighbors.

Isotonic regression maps the raw score to a value whose empirical hit rate matches the predicted confidence (i.e., when the model says 0.8, the prediction interval should cover the true price ~80% of the time).

### OOD ceiling (hard)

Cap confidence at 0.49 if any of:

- `estimate_midpoint > $5,000`
- `(estimate_hi − estimate_lo) > 3 × median_training_range`
- `service_category ∉ {electrical, exterior-cleaning, handyman, hvac, indoor-cleaning, irrigation, landscaping-lawn, pest-control, plumbing, tick-mosquito-treatment}` (normalized case)

These rules are non-negotiable per the brief.

## 5. API Surface

Implements Appendix A exactly. Rails routes:

```ruby
post "/.netlify/functions/pricing-estimate", to: "pricing#estimate"
```

### Controller responsibilities

- Bearer auth via `ActiveSupport::SecurityUtils.secure_compare` against `ENV["GAUNTLET_PRICING_SECRET"]`. Boot-time raise (initializer) if env var unset.
- Validate required fields. Return `400 { "error": "<field> required" }` matching the convention.
- Malformed JSON → `400 { "error": "Malformed JSON" }`.
- Wrong method → `405 { "error": "Method not allowed" }` (JSON body, not plain text).
- Idempotency: if `job_id` seen within 24h, return cached response with the same shape.
- POST to local Python service; on timeout (>1.8s) or 5xx, return `500 { "error": "Model unavailable" }`.
- Echo `job_id`, wrap success as `{ ok: true, job_id, estimate_lo, estimate_hi, estimate_midpoint, confidence, model_version }`.

### `model_version`

`"rikki-pricing-v<MAJOR>.<MINOR>.<PATCH>"` read from `config/model_version.yml` (committed) or `MODEL_VERSION` env var (overrides).

### Latency budget (per request, p95 target < 2s)

Scope extraction (Haiku) and embedding run in parallel with each other, then the GBM runs synchronously, then the RAG pricer runs (also parallel with anything left). Steps in series:

| Stage | Budget |
|---|---|
| Auth + validation + idempotency check (Rails) | < 50ms |
| HTTP hop to Python | < 10ms |
| max(Haiku scope extract, sentence-transformer embed) | ~200ms |
| GBM + quantile inference | < 10ms |
| RAG pricer (Claude Sonnet or Haiku) | 500–1500ms |
| **Total typical** | **~1.7s** |

Levers if p95 drifts over 2s: (a) skip the RAG pricer when GBM uncertainty is low (narrow interval, small kNN distance); (b) cache scope extractions by `sha256(description)` — same exact description never re-extracted; (c) downgrade RAG pricer to Haiku. Run a latency benchmark on day 6 and decide.

## 6. Data Layer

Postgres (one schema, three tables):

```sql
CREATE TABLE predictions (
  id BIGSERIAL PRIMARY KEY,
  job_id TEXT NOT NULL,
  request JSONB NOT NULL,
  response JSONB NOT NULL,
  latency_ms INT NOT NULL,
  model_version TEXT NOT NULL,
  created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX idx_predictions_job_id ON predictions(job_id);

CREATE TABLE scope_extractions (
  description_hash TEXT PRIMARY KEY,
  extracted JSONB NOT NULL,
  model TEXT NOT NULL,
  created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE idempotency (
  job_id TEXT PRIMARY KEY,
  response JSONB NOT NULL,
  expires_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX idx_idempotency_expires ON idempotency(expires_at);
```

ZIP-to-Census features are baked into the model artifact (Parquet inside the Python image), not the DB.

## 7. Training / Eval Pipeline

`make train` runs the full pipeline:

1. Load CSV. Normalize categories (title-case ↔ kebab-case) on read.
2. Run scope extraction across the training set (Postgres-cached, idempotent).
3. Join Census ACS by ZIP → ZCTA crosswalk.
4. Split: construct our own 27-row "real-only" eval proxy. The brief's grading uses its own held-out real-only subset that we don't see; we build the best proxy we can. Criterion: priced rows where `|final_price − original_estimate| / original_estimate > 0.1` (signal of human pricing rather than AI-echoed). Freeze the chosen 27 rows on day 1 and never train on them.
5. 5-fold CV on the remaining 384 priced rows.
6. Train GBM, quantile regressors, fit isotonic calibration, fit stacking meta-learner.
7. Emit artifacts: `model.pkl`, `quantile_models.pkl`, `meta_learner.pkl`, `calibration.pkl`, `census_features.parquet`, `train_embeddings.parquet`, `train_corpus.parquet`, `model_card.md`.

`make eval` reports:

- **Blended MAPE** on 411 rows via CV predictions (must beat 11.6%).
- **Real-only MAPE** on 27 held-out rows (must beat 40%).
- Per-category breakdown.
- Confidence calibration plot (predicted vs empirical hit rate).

CI runs `make eval` and fails if either MAPE target is missed.

## 8. Repo Layout

```
HouseAccount Pricing/
├── api/                              # Rails 7 app
│   ├── app/controllers/pricing_controller.rb
│   ├── app/services/model_client.rb
│   ├── app/services/bearer_auth.rb
│   ├── config/routes.rb
│   ├── config/initializers/secrets.rb
│   ├── db/migrate/
│   └── spec/
├── model_service/                    # Python
│   ├── pricing/
│   │   ├── api.py                    # FastAPI
│   │   ├── features.py
│   │   ├── train.py
│   │   ├── eval.py
│   │   ├── scope_extractor.py
│   │   ├── retriever.py
│   │   ├── rag_pricer.py
│   │   ├── ensemble.py
│   │   └── calibration.py
│   ├── tests/
│   ├── pyproject.toml
│   └── Makefile
├── data/
│   ├── raw/houseaccount_pricing_sample.csv
│   ├── external/census_acs.parquet
│   └── processed/
├── docker-compose.yml
├── fly.toml
├── .env.example
├── README.md
├── AI_USAGE.md
├── DEPLOYMENT.md
└── docs/
    ├── modeling_approach.md
    └── superpowers/specs/2026-05-28-houseaccount-pricing-design.md
```

## 9. Testing Strategy

### Rails (RSpec)

- Controller specs covering every error case in Appendix A: 401 missing/wrong bearer, 400 malformed JSON, 400 each required field missing, 405 wrong method.
- Idempotency: same `job_id` returns the same response; expiry honored.
- Bearer comparison: constant-time function used (assert via test seam, not timing).
- Payload validation: optional fields accepted as nullable.

### Python (pytest)

- Feature pipeline: deterministic given seeded input.
- Scope extractor: schema validation of returned JSON; mock the LLM client.
- Calibration math: known inputs produce expected isotonic output.
- OOD ceiling logic: each rule fires independently and combines correctly.

### Integration

- docker-compose-based test that boots both services, posts a sample payload, asserts response shape.
- OOD inputs return `confidence < 0.5`.
- p95 latency under 2s on a fixed 50-request smoke set.

### Eval test

- CI runs `make eval` on a fixed seed and asserts MAPE thresholds. Prevents regressions across the 10 days.

## 10. Phased Plan (10 days)

| Day | Milestone |
|---|---|
| 1 | Repo scaffold, Rails app, Python service skeleton, docker-compose, CSV loaded, EDA notebook |
| 2 | GBM v1 trained, eval harness running, baseline-beat status reported |
| 3 | Quantile regressors + calibration; Rails endpoint live with stub model |
| 4 | Scope extractor (Claude) with caching; integrated into feature pipeline |
| 5 | Embeddings + Census ACS join; GBM v2 trained; MAPE comparison |
| 6 | RAG pricer prototype; comparison eval |
| 7 | Stacking meta-learner; final MAPE check |
| 8 | OOD detector, confidence calibration sweep, Rails ↔ Python integration hardening |
| 9 | Deploy to Fly.io; hit staging endpoint; smoke tests |
| 10 | Demo video, README polish, AI_USAGE.md, modeling_approach.md, submission |

## 11. Deployment

- Fly.io app with two processes (`api`, `model`) in one `fly.toml`. Model service binds to a private internal IPv6 address; only Rails reaches it.
- Postgres via Fly's managed offering or Supabase.
- Secrets via `fly secrets set GAUNTLET_PRICING_SECRET=... ANTHROPIC_API_KEY=...`.
- Health checks on both processes; restart-on-failure.

## 12. AI_USAGE.md Plan

Maintained as we go, not post-hoc.

- **Tools used:** Claude Code (architecture, Rails scaffolding, code review), Claude Opus 4.7 (scope extraction, RAG pricer, this design doc), local sentence-transformers (inference only).
- **5–10 significant prompts** captured in `docs/prompts/` as we work; final selection lifted into AI_USAGE.md.
- **Validation:** every model artifact gated by the eval harness; manual review of scope-extraction JSON on a 30-row sample before training on the cache.
- **Reflection:** written day 10.

## 13. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| 411 rows is small; LightGBM may overfit | 5-fold CV from day 1; early stopping; small max_depth; report CV MAPE not train MAPE |
| Blended MAPE baseline (11.6%) is tight because `original_estimate` is already in the data | Always include `original_estimate` as a feature; stacking explicitly blends model vs baseline so we never lose to baseline by much |
| Real-only MAPE eval set definition is fuzzy | Lock the split criterion on day 1; freeze the 27-row holdout and never touch it during training |
| LLM scope extraction hallucinates fields | Strict JSON schema validation; default values for missing fields; spot-check 30 examples |
| RAG pricer too slow for 2s budget | Skip RAG when GBM confidence is high; cache by `(category, zip, description_hash)`; consider Claude Haiku for the pricer if Opus is too slow |
| Census ACS join misses some ZIPs | Fall back to state-level mean; flag as a feature so the GBM can downweight |
| Style guide compliance drift | Run rubocop with the HouseAccount config from day 1 in CI |
| Category-specific schema drift; new categories added | Schemas live in `model_service/pricing/schemas.py`; unknown categories fall through to default schema; OOD ceiling caps confidence so new categories never appear "confident" until added explicitly |
| LLM extracts category-specific fields with wrong type/enum | Pydantic models per schema; coerce on read; drop the field and default-impute if validation fails (don't refuse the request) |

## 14. Open Questions (to resolve during implementation, not blocking)

- Exact normalization rule for `service_category` (title vs kebab) — decide on day 1 EDA.
- Whether the 1,021 unpriced rows can be used as weak labels via the `original_estimate` midpoint. Default: no, to keep eval clean.
- Whether to use Claude Sonnet or Opus for the RAG pricer — empirical, decide day 6.
