---
title: "feat: Pricing demo interface (hosted, accuracy-led CSV demo)"
type: feat
status: completed
date: 2026-05-29
origin: docs/brainstorms/2026-05-29-pricing-demo-interface-requirements.md
---

# feat: Pricing Demo Interface

## Summary

A hosted, accuracy-led demo page served from the existing Rails app on Fly. The hiring
partner uploads a CSV of jobs; every row is scored server-side through the deployed
model in one batch call; results render with a hero **real-outcome MAPE vs the 40%
target** (plus a labeled **blended ~10.9%** that ties to our reported eval), backed by a
per-row **baseline → ours → actual** table. A secondary single-job form prices one
ad-hoc job. The model needs `original_estimate`; when a CSV lacks it, the page warns and
scores in degraded mode rather than showing garbage.

---

## Problem Frame

For a job interview we must demo the model on a CSV the hiring partner brings, without
loading the model into HouseAccount's system, and without raw `curl`. The model
**refines an AI baseline (`original_estimate`)** — without it, output is degenerate
(~$61, confidence 0). The partner's CSV is expected to match the HouseAccount sample
schema (includes `original_estimate` and `final_price` on sold rows), so the realistic
path performs well and lets us compute accuracy on their own numbers.

(see origin: `docs/brainstorms/2026-05-29-pricing-demo-interface-requirements.md`)

---

## Requirements

- **R1** — Hosted at a public URL on the existing Rails app (e.g. `/demo`); no local
  dependency at interview time.
- **R2** — CSV upload accepting the HouseAccount sample schema; map `estimate_lo/hi` to
  the model's baseline range; `original_estimate` passed through; `final_price` optional.
- **R3** — Scoring runs **server-side** (token never reaches the browser).
- **R4** — Accuracy panel: hero **real-outcome MAPE** (our midpoint vs actual
  `final_price`, over rows that have one) vs the 40% target with a beats-target
  indicator; **blended MAPE** shown beside it, labeled as matching the reported eval;
  both state the row counts they cover.
- **R5** — Per-row table: inputs (category, zip, short description), their baseline
  (`original_estimate`), our estimate (lo/mid/hi), confidence, actual (`final_price`
  when present), % error; good vs poor rows visually distinguished.
- **R6** — Secondary single-job form → one prediction.
- **R7** — Degraded-mode warning when uploaded CSV lacks `original_estimate`; still
  scores.
- **R8** — Friendly, specific errors for malformed CSV / missing required columns.
- **R9** — Big CSVs scored quickly (batch), with a clear scoring state and a row cap.

---

## Key Technical Decisions

- **KTD1 — Keep the Rails app `api_only`; serve a self-contained static page from a
  controller.** No ActionView, asset pipeline, or new gems. The page is one HTML file
  with inline CSS + vanilla JS, served by `DemoController#show` via `render body:,
  content_type: "text/html"` so `/demo` works regardless of production static-file
  config. *Rationale:* smallest change to an API-only app; one portable artifact;
  reliable in production where `public/` static serving may be off.
- **KTD2 — A dedicated, unauthenticated demo scoring endpoint** (`POST /demo/score`),
  separate from `PricingController` (which stays bearer-authed). It parses the CSV
  server-side and calls the model internally, so no token is exposed. *Mitigation:* cap
  scored rows (~1000) and reject oversized uploads to limit abuse of the public endpoint.
- **KTD3 — Batch scoring via a new model-service endpoint** (`POST /predict_batch`) that
  scores all rows in a single vectorized call. *Rationale:* per-row HTTP (hundreds of
  rows) is too slow for a live demo; the feature pipeline already transforms a full
  DataFrame at once (eval does this). Alternative considered: per-row loop from Rails —
  rejected for latency.
- **KTD4 — Compute both MAPE numbers in Ruby** from the batch predictions + actuals.
  *Real-outcome MAPE* = mean abs % error of our midpoint vs `final_price` over rows that
  have a `final_price`. *Blended MAPE* = same, but the target for rows without
  `final_price` falls back to `original_estimate`, mirroring `pricing/eval.py` lines
  89–94. Keeps demo math testable and out of the model service.
- **KTD5 — Column mapping isolated in a scoring service.** A plain Ruby service maps the
  HouseAccount schema (`estimate_lo→original_estimate_lo`, `estimate_hi→
  original_estimate_hi`), detects degraded mode (no `original_estimate` column/values),
  partitions rows with/without actuals, and shapes the response. Controller stays thin.

---

## Output Structure

```
api/
  app/controllers/demo_controller.rb        # serves page + scoring endpoint
  app/services/demo_scoring.rb              # CSV parse, map, batch-call, MAPE, shape
  app/views_static/demo.html                # self-contained page (HTML+CSS+JS), read by controller
  config/routes.rb                          # + GET /demo, POST /demo/score
  spec/services/demo_scoring_spec.rb
  spec/requests/demo_spec.rb
  spec/fixtures/files/demo_sample.csv
model_service/
  pricing/api.py                            # + POST /predict_batch
  pricing/inference.py                      # + InferenceEngine.predict_batch
  pricing/schemas.py                        # + batch request/response
  tests/test_batch_predict.py
```

(The static page lives outside `app/views/` to avoid implying an ActionView render
path; `views_static` is just a directory the controller reads from. Implementer may
choose `public/` + a route if preferred, provided `/demo` resolves in production.)

---

## Implementation Units

### U1. Model service: batch prediction endpoint

- **Goal:** Score many rows in one call.
- **Requirements:** R9
- **Dependencies:** none
- **Files:** `model_service/pricing/inference.py`, `model_service/pricing/schemas.py`,
  `model_service/pricing/api.py`, `model_service/tests/test_batch_predict.py`
- **Approach:** Add `InferenceEngine.predict_batch(reqs)` that builds one DataFrame from
  all rows, runs the existing `pipeline.transform` + booster/quantile predict
  vectorized, applies the same per-row blend/clamp/confidence/OOD logic as `predict`,
  and returns a list of `PredictResponse`. Add `PredictBatchRequest { items: [...] }` and
  `PredictBatchResponse { items: [...] }`. Add `POST /predict_batch`. Reuse the singleton
  engine.
- **Patterns to follow:** existing `predict` in `pricing/inference.py`; `/predict` route
  in `pricing/api.py`.
- **Test scenarios:**
  - Happy path: batch of 3 rows returns 3 responses whose values equal calling `predict`
    on each row individually (parity test).
  - Row with `original_estimate` blends; row without falls back to GBM-only — both shapes
    valid in one batch.
  - Empty `items` list → empty `items` response, HTTP 200.
  - Large batch (e.g., 400 rows) returns 400 responses without error.
- **Verification:** `pytest -q` green; per-row parity holds.

### U2. Rails: batch model client

- **Goal:** Call `/predict_batch` from Rails.
- **Requirements:** R3, R9
- **Dependencies:** U1
- **Files:** `api/app/services/model_client.rb`, `api/spec/services/model_client_spec.rb`
- **Approach:** Add `ModelClient#predict_batch(rows)` posting `{ items: rows }` to
  `/predict_batch`, returning the parsed `items`. Reuse the existing Faraday connection,
  error classification (`Timeout`/`ServerError`), but use a longer timeout than the 1.8s
  single-call default for batch sizes (configurable).
- **Patterns to follow:** existing `ModelClient#predict`.
- **Test scenarios:**
  - Posts to `/predict_batch` and returns the parsed items array (WebMock stub).
  - 5xx → `ModelClient::ServerError`; timeout → `ModelClient::Timeout` (mirror existing
    predict specs).
  - Sends the rows under an `items` key.
- **Verification:** `rspec` green.

### U3. Rails: CSV scoring service (parse → map → batch → MAPE → shape)

- **Goal:** Turn an uploaded CSV into per-row results + accuracy summary.
- **Requirements:** R2, R4, R5, R7, R8, R9
- **Dependencies:** U2
- **Files:** `api/app/services/demo_scoring.rb`,
  `api/spec/services/demo_scoring_spec.rb`, `api/spec/fixtures/files/demo_sample.csv`
- **Approach:** Parse CSV with stdlib `CSV` (headers: true). Validate required columns
  (`service_category`, `zip_code`, `job_description`); map `estimate_lo/hi` →
  `original_estimate_lo/hi`, pass `original_estimate`. Detect degraded mode (no
  `original_estimate` column, or all blank). Enforce row cap. Call
  `ModelClient#predict_batch`. Compute **real-outcome MAPE** over rows with a numeric
  `final_price` (midpoint vs actual) and **blended MAPE** over all rows (target =
  `final_price` else `original_estimate`), each with its row count and beats-target
  flags (40% real, 11.6% blended). Build per-row records (inputs, baseline, lo/mid/hi,
  confidence, actual, pct_error) and a summary object including `degraded: bool` and any
  warnings.
- **Patterns to follow:** `pricing/eval.py` lines 89–94 for the blended target; existing
  service object style in `api/app/services/`.
- **Test scenarios:**
  - `Covers AE-real.` Sample-schema CSV with mixed sold/unsold rows → real-outcome MAPE
    computed only over rows with `final_price`; count matches; beats-40% flag true on
    sample.
  - Blended MAPE uses `original_estimate` as target where `final_price` blank; count =
    all scored rows.
  - CSV missing `original_estimate` → `degraded: true` + warning; still returns per-row
    predictions.
  - CSV with no `final_price` anywhere → accuracy summary marks "no actuals"; per-row
    table still populated.
  - Missing required column (`job_description`) → raises a typed error with a specific
    message (no crash).
  - Row count above cap → truncates to cap and records a "showing first N" note.
  - Non-numeric `final_price`/`original_estimate` cell → row skipped from MAPE, not fatal.
- **Verification:** `rspec` green; MAPE on the fixture matches hand-computed values.

### U4. Rails: demo controller + routes

- **Goal:** Serve the page and the scoring endpoint.
- **Requirements:** R1, R3, R6, R8, R9
- **Dependencies:** U3
- **Files:** `api/app/controllers/demo_controller.rb`, `api/config/routes.rb`,
  `api/spec/requests/demo_spec.rb`
- **Approach:** `GET /demo` → `show` renders the static page
  (`render body: File.read(...), content_type: "text/html"`). `POST /demo/score` →
  accepts a multipart CSV upload **or** a single-job JSON payload; delegates to
  `DemoScoring`; returns JSON `{ summary, rows }`. No bearer auth on these routes
  (distinct from `PricingController`). Guard upload size; rescue `DemoScoring` errors into
  4xx JSON with friendly messages.
- **Patterns to follow:** `api/app/controllers/pricing_controller.rb` (param parsing,
  `render_error`); `api/config/routes.rb`.
- **Test scenarios:**
  - `GET /demo` → 200, `text/html`, body contains the upload control.
  - `POST /demo/score` with a fixture CSV → 200 JSON with `summary` (both MAPE blocks) +
    `rows`.
  - `POST /demo/score` single-job JSON (category/zip/description/original_estimate) → 200
    with one row.
  - Malformed CSV → 400 JSON with a specific message, no stack trace.
  - Oversized upload → 413/400 JSON.
  - Demo routes require **no** Authorization header (200 without it), unlike
    `/.netlify/functions/pricing-estimate`.
- **Verification:** `rspec` request specs green.

### U5. Frontend: self-contained demo page

- **Goal:** The interview-grade UI.
- **Requirements:** R1, R4, R5, R6, R7, R8, R9
- **Dependencies:** U4
- **Files:** `api/app/views_static/demo.html`
- **Approach:** One self-contained HTML file (inline CSS + vanilla JS, no framework/CDN
  for reliability). Sections: header; CSV drop/upload + "score" action with a clear
  scoring state; **hero accuracy panel** — large real-outcome MAPE vs 40% with a
  beats-target badge, and a secondary blended MAPE chip labeled "matches our reported
  eval," each annotated with row counts; **per-row table** (their baseline → our lo/mid/hi
  → actual → % error, confidence shown, good/poor rows color-coded); a **degraded
  warning** banner when `summary.degraded`; an **errors** area; a **single-job form** that
  posts JSON and shows one result. Use design quality (clear hierarchy, restrained
  palette, readable type) — this sells the candidate.
- **Patterns to follow:** none in-repo (API-only); follow `ce-frontend-design` principles;
  verify rendered result via screenshot before done.
- **Test scenarios:** `Test expectation: none -- static asset; behavior is covered by the
  U4 request specs and verified manually via the U6 live smoke test.`
- **Verification:** Loads at `/demo`; uploading the sample CSV shows hero MAPE + table;
  a CSV without `original_estimate` shows the degraded banner; single-job form returns a
  sensible estimate; screenshot captured.

### U6. Deploy + live smoke test

- **Goal:** Ship it to Fly and prove `/demo` works end-to-end.
- **Requirements:** R1, R9
- **Dependencies:** U1–U5
- **Files:** none (deploy of existing config)
- **Approach:** Redeploy the model app (picks up `/predict_batch`) with `--ha=false`;
  redeploy the API app (picks up demo page + endpoints) with `--ha=false`. Smoke test:
  open `https://houseaccount-pricing-api.fly.dev/demo`, upload the sample CSV, confirm
  the hero real-outcome MAPE beats 40% and the blended figure shows ~10.9%; confirm
  per-row table and degraded path.
- **Patterns to follow:** existing deploy flow (`fly deploy --ha=false`, single always-on
  machines) per `houseaccount-pricing.md` memory and `DEPLOYMENT.md`.
- **Test scenarios:** `Test expectation: none -- deploy/verification unit; covered by live
  smoke checks above.`
- **Verification:** `/demo` reachable publicly; sample CSV produces the expected hero +
  table; batch scoring of a few-hundred-row CSV returns in ~1–2s.

---

## Scope Boundaries

**In scope:** the demo page, CSV + single-job scoring, both MAPE figures, degraded-mode
handling, batch model endpoint, deploy.

**Out of scope (origin non-goals):** authentication / multi-user, saved history, editing
or overriding predictions, any HouseAccount-website integration, retraining or model
changes.

### Deferred to Follow-Up Work
- Releasing the model app's public IPs (it's currently internet-exposed; flycast uses the
  private IP so this is safe later) — tracked separately from this feature.
- Client-side column remapping UI for non-HouseAccount CSV schemas (best-effort mapping
  only for now).

---

## Risks & Dependencies

- **Public unauthenticated endpoint** (`/demo/score`) calls the model. Mitigated by row
  cap + upload-size guard; acceptable for a demo. Revisit if left up long-term.
- **Batch timeout:** very large CSVs could exceed the model call timeout — cap rows and
  use a generous batch timeout (KTD3/U2).
- **Honesty of metrics:** real-outcome MAPE depends on the partner's CSV actually having
  `final_price` values; if it has none, the hero panel must degrade to "no actuals to
  score" gracefully (U3/U5).
- **Depends on** the live model service (flycast) and the existing `ModelClient`.
- **`final_price` semantics:** demo treats any present numeric `final_price` as a real
  outcome (simpler than the eval's human-priced holdout selection); stated plainly in the
  panel via row counts.

---

## Sources & Research

- Origin requirements: `docs/brainstorms/2026-05-29-pricing-demo-interface-requirements.md`
- Model inference + blend/confidence: `model_service/pricing/inference.py`
- MAPE methodology (blended vs real-only): `model_service/pricing/eval.py` (lines 89–99)
- Existing API patterns: `api/app/controllers/pricing_controller.rb`,
  `api/app/services/model_client.rb`
- Deploy posture: `DEPLOYMENT.md` and project memory `houseaccount-pricing.md`
