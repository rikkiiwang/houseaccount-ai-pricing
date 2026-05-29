# Pricing Demo Interface — Requirements

**Date:** 2026-05-29
**Status:** Ready for planning
**Type:** New feature (demo UI on the existing Rails app)

## Problem & Context

For a job interview, the hiring partner will bring a CSV of home-service jobs to test
the HouseAccount pricing model. We cannot load the model into HouseAccount's own
system, and raw `curl` calls are a poor way to demo. We need a hosted web interface
where the partner's CSV can be dropped in and the model's pricing — and its accuracy on
their own numbers — is shown compellingly.

A critical model property shapes everything: the model **refines an existing AI baseline
(`original_estimate`)**. Without that field in the input it produces degenerate output
(~$61, confidence 0). The partner's CSV is expected to match the HouseAccount sample
schema, which includes `original_estimate` (and `final_price` on sold jobs), so the
realistic demo path performs well.

## Goal

A single hosted page where uploading a CSV scores every row through the deployed model
and presents results **accuracy-led**: a headline error rate measured on the partner's
own data, backed by a per-row baseline → ours → actual comparison.

## Primary User & Flow

- **Driver:** the candidate, presenting live. **Audience:** the hiring partner, who
  recognizes these jobs and prices because they produced the data.
- **Flow:** open the public URL → upload the partner's CSV → see a hero accuracy panel +
  a per-row results table → optionally type one ad-hoc job into a single-job form.

## Requirements

### Hosting & access
- Served from the existing Rails API app on Fly, at a public path (e.g. `/demo`). One
  deploy, one URL, no local dependency at interview time.
- Pricing calls run **server-side** (reusing the existing model client), so the API
  bearer token is never exposed in the browser. The demo page itself is unauthenticated.

### Input
- **CSV upload** (primary): accepts the HouseAccount sample schema
  (`job_id, service_category, service_subtype, zip_code, booking_month, job_description,
  estimate_lo, estimate_hi, original_estimate, final_price, deadline`).
  - Map `estimate_lo`/`estimate_hi` → the model's baseline range inputs; pass
    `original_estimate` through.
  - `final_price` is optional per row; used only for the accuracy panel.
- **Single-job form** (secondary): fields for one job (category, zip, description,
  baseline estimate) → one prediction, on the same page.

### Output — accuracy-led
- **Hero accuracy panel:** overall MAPE computed across rows that have a `final_price`,
  shown against the targets (blended < 11.6%, real-only < 40%) with a clear
  beats-target indicator. States how many rows were scored and how many had an actual,
  so the number is honest.
- **Per-row results table:** each row shows inputs (category, zip, short description),
  **their baseline** (`original_estimate`), **our estimate** (lo / midpoint / hi),
  **confidence**, **actual** (`final_price` when present), and **% error** vs actual.
  Visually distinguish good vs poor rows.

### Robustness (interview-grade)
- If an uploaded CSV **lacks `original_estimate`**, show a prominent warning that the
  model is running degraded, rather than silently presenting bad numbers.
- Malformed CSV / missing required columns → friendly, specific error (no stack traces).
- Server-rendered, lightweight UI (no heavy SPA) to minimize moving parts.
- Reasonable batch sizes scored quickly; show progress or a clear "scoring…" state.

## Success Criteria

- From a cold open of the URL, uploading a sample-schema CSV produces the hero MAPE
  panel and per-row table with no manual steps.
- On the sample data, the displayed MAPE matches the model's known result
  (~10.9% blended) and shows as beating the target.
- A CSV without `original_estimate` triggers the degraded-mode warning instead of
  silent garbage.
- The single-job form returns a sensible priced estimate for a realistic job+baseline.

## Non-Goals / Out of Scope

- Authentication, multi-user, or saved history.
- Editing or overriding predictions in the UI.
- Any integration with the HouseAccount website or its booking endpoint.
- Retraining or model changes — this is a presentation layer over the shipped model.

## Dependencies / Assumptions

- **Assumption:** the partner's CSV matches the HouseAccount sample schema (includes
  `original_estimate`; `final_price` on sold rows). Confirmed as the expected case; the
  degraded-mode warning is the fallback if it does not hold.
- Depends on the deployed model service (already live via the Fly proxy) and the
  existing server-side model client in the Rails app.
- Accuracy is reported only over rows with a known `final_price` (mirrors how
  real-only MAPE is measured today).
