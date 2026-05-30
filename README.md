# HouseAccount AI Pricing Model

> ### 🔗 Live demo (for reviewers): **https://houseaccount-pricing-api.fly.dev/demo**
> Open the URL, upload a CSV of jobs (try `demo/houseaccount_demo_jobs.csv`), and watch the
> deployed model price each job and compare it against the real final prices.
> _Hosted on Fly.io for demonstration / review only — not a production endpoint; the model
> service is kept warm for the demo._

## Overview

HouseAccount is a two-sided home-services marketplace: a homeowner posts a job with an
AI-generated cost **estimate**, a service provider is matched, and the job is fulfilled at a
**final price**. Accurate up-front pricing is the hinge of that flow — price too low and
providers decline the job; price too high and homeowners never book.

This service is the **pricing brain** in the middle. Given the homeowner's estimate plus the job
details (category, location, description, timeline), it predicts the **provider's actual final
price** — returning a low/high range, a midpoint, and a calibrated confidence score.

Architecturally it's a Rails 7 API fronting a Python FastAPI + LightGBM model service, with
Postgres for prediction audit logging, deployed on Fly.io with a live browser demo.

## Business impact

- **Tighter pricing → more completed bookings.** The model cuts pricing error from **~10.8%**
  (the homeowner's raw AI estimate) to **~6.5%** against real final prices, and lands closer to
  the truth in **16 of 18** sampled jobs. Better quotes mean fewer homeowners abandoning at
  sticker shock and fewer providers walking away from underpriced work.
- **Beats the accuracy bar with headroom.** Blended MAPE **10.90%** (target < 11.6%) and
  real-outcome MAPE **17.96%** on the hardest held-out jobs (target < 40%) — consistent enough
  to auto-price across every production category.
- **Confidence-gated for trust.** Each prediction carries a calibrated confidence score;
  out-of-distribution jobs (unusual category, extreme price) are flagged low-confidence, so the
  platform knows when to trust the model versus route to a human — guarding against bad
  auto-quotes that erode marketplace trust.
- **Production-ready, not a notebook.** Sub-200 ms single predictions and batch scoring of
  hundreds of jobs in one call; deployed, auditable (every prediction logged), and demoable
  against any CSV today.

## Quick start (< 15 minutes)

Prereqs: Docker Desktop, ~4 GB free disk.

```bash
git clone <this-repo> houseaccount-pricing
cd houseaccount-pricing
cp .env.example .env
# (optional) edit .env to set GAUNTLET_PRICING_SECRET to your own value

bash scripts/download_dataset.sh                          # 1,432-row training CSV → data/raw/
docker-compose build                                      # build api + model images
docker-compose run --rm model make train                  # train model, write artifacts/
docker-compose up -d                                      # start db + model + api
```

Smoke test (note `original_estimate` — the model refines that AI baseline, so include it):

```bash
curl -sS http://localhost:3000/.netlify/functions/pricing-estimate \
  -H "Authorization: Bearer $(grep ^GAUNTLET_PRICING_SECRET .env | cut -d= -f2)" \
  -H "Content-Type: application/json" \
  -d '{
    "job_id":"smoke-1",
    "service_category":"HVAC",
    "zip_code":"78704",
    "job_description":"Install 80k BTU gas furnace",
    "original_estimate":3500,
    "estimate_lo":2800,
    "estimate_hi":4200,
    "deadline":"Within 1-2 weeks"
  }' | jq .
```

Expected response (shape):

```json
{
  "ok": true,
  "job_id": "smoke-1",
  "estimate_lo": 3100.00,
  "estimate_hi": 3900.00,
  "estimate_midpoint": 3550.00,
  "confidence": 0.40,
  "model_version": "rikki-pricing-v0.2.0"
}
```

## Project layout

| Path | Role |
| --- | --- |
| `api/` | Rails 7 API. Owns auth, validation, idempotency, audit log, and the public `/demo` interface. |
| `model_service/` | Python FastAPI + LightGBM. Owns features, training, inference, batch scoring. |
| `demo/` | Sample CSV (`houseaccount_demo_jobs.csv`) for the live demo. |
| `data/raw/` | Source CSV (gitignored). |
| `data/processed/` | Generated artifacts (gitignored). |
| `scripts/` | Dataset download. |
| `docs/` | Design specs, modeling approach, brainstorms, and implementation plans. |

## Live deployment

Deployed on Fly.io (see `DEPLOYMENT.md`): a public Rails API app and an internal Python model
service reached over the Fly proxy. The browser demo is served at `/demo`.

## Development

| Task | Command |
| --- | --- |
| Rails tests | `docker-compose run --rm api bundle exec rspec` |
| Python tests | `docker-compose run --rm model pytest -q` |
| Retrain model | `docker-compose run --rm model make train` |
| Evaluate (CI gate) | `docker-compose run --rm model make eval` |

## Eval guarantees

CI fails if either MAPE target is missed:

- Blended MAPE (all 411 priced rows, CV out-of-fold) < 11.6% — shipped model: **10.90%**
- Real-only MAPE (27-row internal holdout) < 40% — shipped model: **17.96%**

## API contract

`POST /.netlify/functions/pricing-estimate` — see `docs/superpowers/specs/2026-05-28-houseaccount-pricing-design.md` §5.
The accepts/returns shape includes the optional `original_estimate` / `estimate_lo` / `estimate_hi`
baseline inputs and returns `estimate_lo/hi/midpoint`, `confidence`, and `model_version`.

## Modeling

The shipped model (**v0.2.0**) is a LightGBM regressor blended with HouseAccount's
`original_estimate` baseline (CV-learned blend weight), with TF-IDF text features, target-encoded
subtypes, deadline ordinal, cyclical booking month, and Census ACS features. It beats both eval
gates (blended MAPE 10.90% < 11.6%, real-only 17.96% < 40%).

An LLM scope-extraction + RAG layer was built, tested, and live-validated, but it did **not** beat
the baseline blend on this 411-row dataset, so it is intentionally **not shipped** — a rigorous
negative result. See `docs/modeling_approach.md` and `AI_USAGE.md` for the full story, and
`docs/superpowers/specs/2026-05-28-houseaccount-pricing-design.md` §3 for the staged architecture.

## AI usage

See `AI_USAGE.md`.
