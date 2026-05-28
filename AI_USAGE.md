# AI Usage Log

This document is maintained as we build, per the project brief's AI Usage Documentation requirement.

## Tools used

- **Claude Code** — coding agent. Used for repo scaffolding, Rails configuration, RSpec test design, the file-by-file implementation of the Rails API and Python model service, and code review on diffs.
- **Claude Opus 4.7** — model selection for design + architecture work (the design spec, the per-category extraction schema design, the comparative research across TaskRabbit / Thumbtack / Angi / Handy / Porch that informed the model architecture).
- **Claude Haiku 4.5** (`claude-haiku-4-5-20251001`) — runtime model for (a) per-category structured scope extraction from `job_description` via forced tool-use, and (b) the RAG pricer over retrieved comparable jobs. Both sit behind an injectable `LLMClient` wrapper so all unit tests run against a `FakeLLMClient` with no key.

## Significant prompts

To be selected from `docs/prompts/` as we work. Captured prompts so far:

- (Plan 1) Repo scaffolding pattern: "Generate a Rails 7 API-only scaffold with bearer auth, idempotency, and Faraday model client; constant-time secret compare; Appendix A error matrix."
- (Spec) Comparative platform research: "How do TaskRabbit / Thumbtack / Angi / Handy / Porch handle pricing estimates, scope collection, provider acceptance? Identify patterns worth borrowing for HouseAccount."
- (Plan 3) Scope extractor system prompt: "You extract structured scope signals from a home-service job description. Fill only fields you can infer; leave others at sensible defaults. Be terse and literal."
- (Plan 3) RAG pricer system prompt: "You are a home-services pricing expert. Given a job and comparable past jobs with their final prices, estimate a fair price range... Anchor on the comparables; do not invent prices far outside them."

## Validation steps

- **Tests on every commit.** Every feature ships with RSpec or pytest coverage. No code merges without green tests.
- **Eval harness on every model change.** `make eval` enforces blended MAPE < 11.6% and real-only MAPE < 40%.
- **Manual review of AI-generated code.** Diff inspection before each commit. Bearer auth constant-time check verified with an explicit test seam.
- **Hallucinations caught (running log).**
  - Plan 1 eval initially had a subtle issue where the holdout subset was concatenated with CV predictions — the 27 hardest rows were trained on a smaller pool. Caught by manually re-deriving the baseline and noticing the GBM-only MAPE was *worse* than the baseline. Fix: redesigned eval to use 5-fold CV across all 411 rows uniformly, and added a learned `blend_alpha` between GBM and `original_estimate` (lands at ~0.45 on this dataset). After fix: blended MAPE 11.02% (vs 11.6% baseline), real-only MAPE 17.95% (vs 40% baseline).
  - Plan 2 (feature enrichment): added Census ACS demographics, TF-IDF, and MiniLM embeddings as ablatable feature builders, plus isotonic confidence calibration.
    - **Census API surprise:** the Census Bureau deprecated key-free ZCTA wildcard queries — the planned no-credential download returned an HTML "Missing Key" page (caught when `resp.json()` raised). Made Census opt-in via a free `CENSUS_API_KEY`; the rest of Plan 2 runs without it.
    - **Ablation (blended MAPE, 5-fold CV over all 411 rows):** base 0.1102 → **TF-IDF only 0.1090** → TF-IDF+embeddings 0.1096. TF-IDF helped; embeddings slightly *hurt* the GBM on this small dataset (added variance on top of the already-strong `original_estimate` baseline). Decision: ship **TF-IDF only**; keep the embedding builder code (Plan 3's RAG retriever reuses it) but leave its flag off. This is the documented "don't ship features that worsen MAPE" outcome.
    - **Final v0.2.0:** blended MAPE 10.90% (vs 11.6% baseline), real-only 17.96% (vs 40%). Confidence is now isotonic-calibrated against CV interval-hit rate.
  - Plan 3 (LLM layer): built per-category scope extraction (Haiku, live over all 411 priced rows), a kNN retriever over MiniLM embeddings, a RAG pricer, and a stacking meta-learner. All behind a mockable `LLMClient` (63 unit tests pass with no key).
    - **Scope-as-GBM-feature ablation:** TF-IDF 0.1090 → TF-IDF+scope 0.1095 blended. No improvement to the binding metric (helped real-only marginally, 0.1796 → 0.1774). Not shipped as a GBM feature.
    - **RAG-as-pricer ablation (the real test, 411 leave-self-out Haiku calls):** gbm-only 0.1184, **rag-only 0.7315**, baseline 0.1156, stacked 0.1157. The stacking meta-learner learned coefficients `[gbm 0.149, rag 0.000, oe 0.873]` — it **zeroed out the RAG signal**. The LLM pricer is far worse than classical ML here; likely because description-similar comparables span very different prices and the pricer never sees `original_estimate`.
    - **Decision:** the LLM layer is fully built, tested, and live-validated, but does NOT improve the metric, so it does **not** enter the shipped predictor. v0.2.0's TF-IDF + baseline-blend (10.90%) remains best. The rigorous negative result — and shipping the simpler model — is the intended outcome on a 411-row dataset with a dominant `original_estimate` baseline.
  - Plan 4 (deployment + staging): added an HMAC-SHA256 `StagingClient`, a `StagingSubmission` mapper (price into the native `estimate` object), a `staging:submit` rake task, a lean prod image (sentence-transformers → optional `[embeddings]` extra), and two Fly.io apps. The first *actual* execution of the Rails suite (it needs Ruby 3.3; the dev box has 2.6, so it had never run before) surfaced three latent bugs the AI-written scaffold carried — all caught by running the tests, none by re-reading:
    - An initializer referenced the autoloaded `IdempotencyStore` constant at top level — raises "uninitialized constant" under Rails 7 Zeitwerk. Fixed by deferring into `after_initialize`.
    - `ModelClient` only mapped `Faraday::TimeoutError`; newer `faraday-net_http` (resolved fresh — no Gemfile.lock) wraps a WebMock open-timeout as `Faraday::ConnectionFailed`, so timeouts were misclassified as server errors. Fixed by inspecting the wrapped cause. (Subtle Ruby gotcha: bare `Timeout::Error` inside `ModelClient` resolved to the class's own nested `ModelClient::Timeout` exception — had to fully-qualify `::Timeout::Error`.)
    - The `Dockerfile` floated `ruby:3.3-slim`, which now ships 3.3.11 and fails the Gemfile's exact `3.3.0` pin. Pinned the base image to `ruby:3.3.0-slim`.
    - Lesson reinforced: a written-but-never-run test suite is not a green test suite. Tests only count once executed against the real toolchain.

## Reflection

**Where AI helped most.** Scaffolding the two-service architecture, the Rails Appendix-A error
matrix, and the feature/eval pipeline went fast with a coding agent. The comparative marketplace
research reshaped the design (category-aware scope schemas, confidence as a routing signal). Live
Haiku scope extraction produced clean structured output on the first prompt iteration.

**Where AI / my assumptions produced bad output (and how it was caught).**
- First eval protocol masked that the GBM was worse than the trivial baseline — caught by hand-
  computing the baseline MAPE. Fixed with uniform CV + a learned blend.
- Assumed credential-free Census API access; the Bureau now requires a key (caught at runtime).
- Assumed embeddings, scope features, and the RAG pricer would each help. **All three were
  disproved by ablation** — embeddings and scope added variance, and the RAG pricer scored 0.73
  MAPE (stacking discarded it). The dataset is small and `original_estimate` is a very strong
  baseline, so simpler wins.

**What I'd do differently.** Run the baseline-vs-signal ablation *before* building each feature's
full infrastructure. I built scope extraction, embeddings, and a RAG pricer that the final model
doesn't use. The infrastructure is clean and reusable, but a cheap upfront probe (does signal X
correlate with residuals the baseline misses?) would have set expectations earlier. Lead with the
eval harness; treat every fancy component as guilty until the metric proves it innocent.
