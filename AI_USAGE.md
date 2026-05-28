# AI Usage Log

This document is maintained as we build, per the project brief's AI Usage Documentation requirement.

## Tools used

- **Claude Code** — coding agent. Used for repo scaffolding, Rails configuration, RSpec test design, the file-by-file implementation of the Rails API and Python model service, and code review on diffs.
- **Claude Opus 4.7** — model selection for design + architecture work (the design spec, the per-category extraction schema design, the comparative research across TaskRabbit / Thumbtack / Angi / Handy / Porch that informed the model architecture).
- *(Reserved — will populate in plan 2)* Claude Haiku as the per-category scope extractor over `job_description`.

## Significant prompts

To be selected from `docs/prompts/` as we work. Captured prompts so far:

- (Plan 1) Repo scaffolding pattern: "Generate a Rails 7 API-only scaffold with bearer auth, idempotency, and Faraday model client; constant-time secret compare; Appendix A error matrix."
- (Spec) Comparative platform research: "How do TaskRabbit / Thumbtack / Angi / Handy / Porch handle pricing estimates, scope collection, provider acceptance? Identify patterns worth borrowing for HouseAccount."

## Validation steps

- **Tests on every commit.** Every feature ships with RSpec or pytest coverage. No code merges without green tests.
- **Eval harness on every model change.** `make eval` enforces blended MAPE < 11.6% and real-only MAPE < 40%.
- **Manual review of AI-generated code.** Diff inspection before each commit. Bearer auth constant-time check verified with an explicit test seam.
- **Hallucinations caught (running log).**
  - Plan 1 eval initially had a subtle issue where the holdout subset was concatenated with CV predictions — the 27 hardest rows were trained on a smaller pool. Caught by manually re-deriving the baseline and noticing the GBM-only MAPE was *worse* than the baseline. Fix: redesigned eval to use 5-fold CV across all 411 rows uniformly, and added a learned `blend_alpha` between GBM and `original_estimate` (lands at ~0.45 on this dataset). After fix: blended MAPE 11.02% (vs 11.6% baseline), real-only MAPE 17.95% (vs 40% baseline).

## Reflection

*To be written at project completion.*
