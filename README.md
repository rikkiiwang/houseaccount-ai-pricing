# HouseAccount AI Pricing Model

AI pricing service for HouseAccount's marketplace booking flow. Two-process system:
Rails API ↔ Python FastAPI model sidecar.

## Quick start (< 15 minutes)

Prereqs: Docker Desktop, ~4GB free.

```bash
cp .env.example .env
# (optionally edit secrets in .env)
bash scripts/download_dataset.sh
docker-compose up --build
```

Wait ~60s for both services to come up. Then:

```bash
curl -sS http://localhost:3000/.netlify/functions/pricing-estimate \
  -H "Authorization: Bearer $(grep ^GAUNTLET_PRICING_SECRET .env | cut -d= -f2)" \
  -H "Content-Type: application/json" \
  -d '{
    "job_id": "smoke-1",
    "service_category": "Plumbing",
    "zip_code": "78704",
    "job_description": "Replace kitchen sink shutoff valve"
  }' | jq .
```

## Project layout

- `api/` — Rails 7 API. Owns auth, validation, idempotency, audit log.
- `model_service/` — Python FastAPI + LightGBM. Owns features, training, inference.
- `data/` — local CSV + processed artifacts (gitignored).
- `docs/` — design specs, modeling notes.

## Development

- Rails tests: `docker-compose run --rm api bundle exec rspec`
- Python tests: `docker-compose run --rm model pytest`
- Retrain model: `docker-compose run --rm model make train`
- Evaluate model: `docker-compose run --rm model make eval`

## Eval guarantees

CI fails if either MAPE target is missed:
- Blended MAPE (411 priced rows) < 11.6%
- Real-only MAPE (27 held-out rows) < 40%
