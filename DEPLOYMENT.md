# Deployment Guide

Two ways to run the HouseAccount AI Pricing Model: locally with docker-compose, or
on Fly.io. Both reproduce the same eval result.

## Prerequisites

- Docker Desktop
- The training CSV at `data/raw/houseaccount_pricing_sample.csv` (see README)
- A `.env` file (copy `.env.example`, fill in the HouseAccount signing secret)

## Local (docker-compose)

```bash
cp .env.example .env            # then edit: set GAUNTLET_PRICING_SECRET + HOUSEACCOUNT_SIGNING_SECRET
bash scripts/download_dataset.sh
docker-compose build
docker-compose run --rm model make train        # writes model_service/artifacts/
docker-compose up -d                              # db + model + api
```

Smoke test the pricing endpoint:

```bash
curl -sS http://localhost:3000/.netlify/functions/pricing-estimate \
  -H "Authorization: Bearer $(grep ^GAUNTLET_PRICING_SECRET .env | cut -d= -f2)" \
  -H "Content-Type: application/json" \
  -d '{"job_id":"smoke-1","service_category":"Plumbing","zip_code":"78704","job_description":"Replace kitchen sink shutoff valve"}' | jq .
```

## Post an estimate to the HouseAccount staging endpoint

Create a booking payload (e.g. `booking.json`):

```json
{"job_id":"demo-1","service_category":"Plumbing","zip_code":"78704","job_description":"50-gallon gas water heater stopped working"}
```

Run the orchestration (prices it, then posts the estimate to staging via HMAC):

```bash
docker-compose run --rm \
  -e HOUSEACCOUNT_STAGING_URL -e HOUSEACCOUNT_APP_NAME -e HOUSEACCOUNT_SIGNING_SECRET \
  api bundle exec rake 'staging:submit[booking.json]'
```

Expected output: the estimate, the booking body sent, and the staging `Booking` response.
The posted booking carries the price in the native `estimate` object —
`estimate.minimum` = `estimate_lo`, `estimate.maximum` = `estimate_hi` — with the
midpoint, confidence, and `model_version` noted in `summary`. For example:

```json
{
  "name": "Pricing Demo demo-1",
  "zip": "78704",
  "phone": "5125550100",
  "summary": "Plumbing: 50-gallon gas water heater stopped working | AI midpoint $1825, confidence 0.78 | model_version: rikki-pricing-v0.2.0",
  "estimate": { "minimum": 1450.0, "maximum": 2200.0 }
}
```

> The staging reference (`https://pro.houseparty.dev/api/reference`) documents how an
> external app (us, app `gauntlet`) calls the HouseAccount server: we are the client.
> Auth is HMAC-SHA256 — `App-Signature` = hexdigest of `"<App-Timestamp>.<raw_json_body>"`
> keyed by the signing secret. The secret never leaves our process; only the derived
> signature crosses the wire, and the server recomputes it to verify origin + integrity.

> **Note on `rake` vs `rails`:** this API has no `bin/` stubs, so the `rails` CLI cannot
> locate the app. Use `bundle exec rake 'staging:submit[...]'` and `bundle exec rake db:migrate`.

## Fly.io

Two apps: a public Ruby API (`houseaccount-pricing-api`) and an internal-only Python
model service (`houseaccount-pricing-model`) reachable over Fly private networking.

Install + log in first:

```bash
brew install flyctl        # or: curl -L https://fly.io/install.sh | sh
fly auth login
```

### 1. Train and bake the model

```bash
docker-compose run --rm model make train   # ensures model_service/artifacts/ exists
```

`artifacts/` is gitignored, so it must exist in the build context before `fly deploy`
(the model `Dockerfile` does `COPY artifacts ./artifacts`).

### 2. Deploy the model app (internal)

```bash
cd model_service
fly launch --no-deploy --copy-config --name houseaccount-pricing-model
fly deploy
```

### 3. Provision Postgres + deploy the API app

```bash
cd ../api
fly launch --no-deploy --copy-config --name houseaccount-pricing-api
fly postgres create --name houseaccount-pricing-db --region iad
fly postgres attach houseaccount-pricing-db --app houseaccount-pricing-api   # sets DATABASE_URL

# SECRET_KEY_BASE is REQUIRED — Rails refuses to boot in production without it
# (this app has no credentials.yml.enc / master.key, so it must come from ENV).
fly secrets set --app houseaccount-pricing-api \
  GAUNTLET_PRICING_SECRET="<signing-secret>" \
  HOUSEACCOUNT_SIGNING_SECRET="<signing-secret>" \
  SECRET_KEY_BASE="$(ruby -rsecurerandom -e 'puts SecureRandom.hex(64)')"

fly deploy
fly ssh console --app houseaccount-pricing-api -C "bundle exec rake db:migrate"
```

### 4. Smoke test production

```bash
curl -sS https://houseaccount-pricing-api.fly.dev/.netlify/functions/pricing-estimate \
  -H "Authorization: Bearer <signing-secret>" \
  -H "Content-Type: application/json" \
  -d '{"job_id":"prod-1","service_category":"Plumbing","zip_code":"78704","job_description":"leaky faucet"}' | jq .
```

## Secrets

Never commit secrets. `.env` is gitignored. In production, secrets live in
`fly secrets` (encrypted at rest), never in `fly.toml`. Required secrets:

| Secret | Used by | Source |
| --- | --- | --- |
| `GAUNTLET_PRICING_SECRET` | API bearer auth on our endpoint | HouseAccount signing secret |
| `HOUSEACCOUNT_SIGNING_SECRET` | HMAC signing of staging calls | HouseAccount signing secret |
| `SECRET_KEY_BASE` | Rails production boot (required) | `ruby -rsecurerandom -e 'puts SecureRandom.hex(64)'` |
| `DATABASE_URL` | predictions audit log | Fly Postgres attach |
| `CENSUS_API_KEY` (optional) | Census features | api.census.gov/data/key_signup.html |
| `ANTHROPIC_API_KEY` (optional, Plan 3) | LLM scope + RAG | Anthropic console |
