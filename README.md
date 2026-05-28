# HouseAccount AI Pricing Model

AI pricing service for HouseAccount's marketplace booking flow. Two-process system: a Rails 7 API
fronts a Python FastAPI + LightGBM model sidecar. Postgres for prediction audit logging.

## Quick start (< 15 minutes)

Prereqs: Docker Desktop, ~4 GB free disk.

```bash
git clone <this-repo> houseaccount-pricing
cd houseaccount-pricing
cp .env.example .env
# (optional) edit .env to set GAUNTLET_PRICING_SECRET to your own value

bash scripts/download_dataset.sh                          # 1,432-row training CSV → data/raw/
docker-compose build                                      # build api + model images
docker-compose run --rm model make train                  # train v1 model, write artifacts/
docker-compose up -d                                      # start db + model + api
```

Smoke test:

```bash
curl -sS http://localhost:3000/.netlify/functions/pricing-estimate \
  -H "Authorization: Bearer $(grep ^GAUNTLET_PRICING_SECRET .env | cut -d= -f2)" \
  -H "Content-Type: application/json" \
  -d '{
    "job_id":"smoke-1",
    "service_category":"Plumbing",
    "zip_code":"78704",
    "job_description":"Replace kitchen sink shutoff valve",
    "deadline":"As soon as possible"
  }' | jq .
```

Expected response:

```json
{
  "ok": true,
  "job_id": "smoke-1",
  "estimate_lo": 130.50,
  "estimate_hi": 195.00,
  "estimate_midpoint": 162.75,
  "confidence": 0.71,
  "model_version": "rikki-pricing-v0.1.0"
}
```

## Project layout

| Path | Role |
| --- | --- |
| `api/` | Rails 7 API. Owns auth, validation, idempotency, audit log. |
| `model_service/` | Python FastAPI + LightGBM. Owns features, training, inference. |
| `data/raw/` | Source CSV (gitignored). |
| `data/processed/` | Generated artifacts (gitignored). |
| `scripts/` | Dataset download. |
| `docs/superpowers/specs/` | Design specs. |
| `docs/superpowers/plans/` | Implementation plans. |

## Development

| Task | Command |
| --- | --- |
| Rails tests | `docker-compose run --rm api bundle exec rspec` |
| Python tests | `docker-compose run --rm model pytest -q` |
| Retrain model | `docker-compose run --rm model make train` |
| Evaluate (CI gate) | `docker-compose run --rm model make eval` |

## Eval guarantees

CI fails if either MAPE target is missed:

- Blended MAPE (all 411 priced rows, CV out-of-fold) < 11.6%
- Real-only MAPE (27-row internal holdout) < 40%

## API contract

`POST /.netlify/functions/pricing-estimate` — see `docs/superpowers/specs/2026-05-28-houseaccount-pricing-design.md` §5.

## Modeling

See `docs/superpowers/specs/2026-05-28-houseaccount-pricing-design.md` §3 for the staged model
architecture. **Plan 1 (this codebase)** implements Stage 1 only: LightGBM with category one-hot,
target-encoded subtypes, deadline ordinal, cyclical booking month, and original_estimate features.
Stage 2 (LLM scope features, embeddings, Census ACS join) lands in Plan 2.

## AI usage

See `AI_USAGE.md`.
