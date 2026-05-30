# Demo Video Script (~3–4 minutes)

> **Fastest demo: the hosted interface** → https://houseaccount-pricing-api.fly.dev/demo
> Upload `demo/houseaccount_demo_jobs.csv` and the deployed model prices every job live.
> The docker-compose storyboard below is the local-only fallback.

A storyboard for the walkthrough video. Record screen + voiceover.

## 1. Intro (20s)
- "HouseAccount AI Pricing Model: a Rails API fronting a Python LightGBM service that
  prices home-service jobs and posts estimates to the HouseAccount staging endpoint."
- Show the repo tree: `api/`, `model_service/`, `docs/`.

## 2. The model beats baseline (45s)
- Terminal: `docker-compose run --rm model make eval`
- Point at the JSON: blended MAPE 10.90% < 11.6%, real-only 17.96% < 40%, both `*_beat: true`.
- One line on the approach: GBM blended with the original_estimate baseline, CV-learned weight.

## 3. Live pricing call (45s)
- `docker-compose up -d`
- Run the smoke `curl` from the README. Show the `{ok, estimate_lo, estimate_hi,
  estimate_midpoint, confidence, model_version}` response.
- Show an OOD example (e.g. service_category "Roofing" or midpoint > $5k) returning
  confidence < 0.5 — explain the routing signal.

## 4. Staging integration (45s)
- Show `booking.json`.
- `docker-compose run --rm api bundle exec rake 'staging:submit[booking.json]'`
- Point at the output: estimate computed → booking body (price in the native
  `estimate` object, `min`/`max` (integer USD) = lo/hi; midpoint+confidence noted in `summary`)
  → HMAC-signed POST to pro.houseparty.dev/api/bookings → staging Booking response.

## 5. Confidence + OOD + tests (30s)
- Show `pytest -q` (model, 63 passed) and `rspec` (api, 34 examples) both green.
- Mention isotonic calibration and the Appendix A error matrix (401/400/405/500).

## 6. Close (15s)
- "Clean separation: data / model / API layers. Secrets via env. README clone-to-run
  under 15 minutes. The LLM layer (scope extraction + RAG pricer) is built and ablated —
  honestly didn't beat the baseline blend on 411 rows, so we shipped the simpler model."
