# HouseAccount Pricing v4 — Deployment & Staging Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the brief's end-to-end requirement — "booking input in, price estimate out, posted to the staging endpoint" — by adding an HMAC-authenticated HouseAccount staging client, a submission orchestration that posts our estimate to `POST /api/bookings`, a lean production image, Fly.io deploy config, and the remaining submission deliverables (DEPLOYMENT.md, modeling_approach.md, demo script, AI_USAGE reflection).

**Architecture:** A new Rails service `StagingClient` signs requests with HMAC-SHA256 (`App-Name`/`App-Timestamp`/`App-Signature`) and POSTs to the HouseAccount staging API. A `StagingSubmission` service maps a pricing request + our model's estimate into the staging booking shape `{name, zip, phone, summary, estimate: {minimum, maximum}}` — the booking endpoint has a **native optional `estimate` object**, so our `estimate_lo`/`estimate_hi` map directly to `estimate.minimum`/`estimate.maximum` (no need to cram numbers into `summary`). A rake task wires booking-in → model → staging together for the live demo. Deployment uses two Fly apps (public Ruby API + internal Python model) reachable over Fly private networking. The production model image drops torch by moving `sentence-transformers` to an optional extra (the shipped model is TF-IDF only).

**Tech Stack:** Adds no new runtime libraries — HMAC uses Ruby stdlib `OpenSSL`/`Time`. Fly.io for hosting. Existing Faraday, RSpec, WebMock, pytest.

**Credentials (already provisioned by HouseAccount, stored in gitignored `.env`):**
- `HOUSEACCOUNT_STAGING_URL=https://pro.houseparty.dev`
- `HOUSEACCOUNT_APP_NAME=gauntlet`
- `HOUSEACCOUNT_SIGNING_SECRET=<provided>` (also reused as `GAUNTLET_PRICING_SECRET`)

**Staging API contract (from `https://pro.houseparty.dev/api/reference`):**
- This reference documents how an **external app (us, app `gauntlet`) calls the HouseAccount server**. We are the client; they are the server.
- `POST /api/bookings`, `Content-Type: application/json`, HTTPS only.
- Headers: `App-Name`, `App-Timestamp` (UNIX seconds), `App-Signature` = HMAC-SHA256 hexdigest of `"{App-Timestamp}.{raw_json_body}"` keyed by the signing secret. The secret never leaves our process — only the derived signature is sent; the server recomputes it to verify origin + integrity + (via timestamp) anti-replay.
- Required body: `{ "name": str, "zip": str(5-digit), "phone": str(10-digit), "summary": str }`.
- **Optional `estimate` object**: `{ "minimum": number(USD), "maximum": number(USD), "quote_count": int }` — this is where our price estimate goes.
- Returns a `Booking` object on success; `400/401/404/5xx` on error.
- Other endpoints exist (`PUT /api/bookings/{id}`, `/api/bookings/{id}/messages`, `/api/nominations/{id}/{messages,match,fulfillment}`) for the downstream match/fulfillment flow; out of scope for the pricing capstone (we only create a booking carrying our estimate). Exact `estimate` field names to be confirmed against the live reference / Claudio.

**Scope boundary:** This plan delivers the staging integration (unit + mocked-integration tested), the deploy config + docs, and the submission paperwork. It does NOT include the LLM layer (Plan 3, needs `ANTHROPIC_API_KEY`). The live Fly deploy and the live staging POST are documented manual steps (require a Fly login and a real network call); everything else is automated and tested with mocks.

---

## File Structure

```
model_service/pyproject.toml             # MODIFY: move sentence-transformers to [embeddings] extra
model_service/tests/test_embeddings.py   # MODIFY: importorskip sentence_transformers
model_service/tests/test_features_v2.py  # MODIFY: importorskip in the embeddings-enabled test
api/app/services/staging_client.rb       # CREATE: HMAC-signed POST to /api/bookings
api/app/services/staging_submission.rb   # CREATE: map pricing request + estimate → booking body
api/lib/tasks/staging.rake               # CREATE: booking-in → model → staging demo task
api/spec/services/staging_client_spec.rb # CREATE
api/spec/services/staging_submission_spec.rb # CREATE
api/spec/requests/staging_integration_spec.rb # CREATE: end-to-end mocked
api/.dockerignore                        # CREATE: keep artifacts out of API image, allow model artifacts
model_service/.dockerignore              # CREATE: allow artifacts/ into the image
model_service/fly.toml                   # CREATE: internal model app
api/fly.toml                             # CREATE: public API app
DEPLOYMENT.md                            # CREATE: local + Fly + live staging
docs/modeling_approach.md                # CREATE: required modeling doc
DEMO.md                                  # CREATE: demo video storyboard/script
AI_USAGE.md                              # MODIFY: reflection section
```

---

## Task 1: Lean production image — move sentence-transformers to an optional extra

**Files:**
- Modify: `model_service/pyproject.toml`
- Modify: `model_service/tests/test_embeddings.py`
- Modify: `model_service/tests/test_features_v2.py`

- [ ] **Step 1: Move `sentence-transformers` out of core deps**

In `model_service/pyproject.toml`, remove the `"sentence-transformers==3.0.1",` line from `dependencies`, and add an `embeddings` optional-dependency group. The `[project.optional-dependencies]` block becomes:

```toml
[project.optional-dependencies]
dev = [
  "pytest==8.2.1",
  "pytest-asyncio==0.23.7",
  "ruff==0.4.4",
]
embeddings = [
  "sentence-transformers==3.0.1",
]
```

The shipped model (v0.2.0) is TF-IDF only and never imports `sentence_transformers` at inference, so the production image (`pip install -e ".[dev]"`) no longer pulls torch. Embeddings remain installable via `pip install -e ".[dev,embeddings]"` for Plan 3's RAG work.

- [ ] **Step 2: Make the embedding tests skip when the extra isn't installed**

At the top of `model_service/tests/test_embeddings.py`, immediately after the existing imports, add a module-level skip guard:

```python
import pytest

pytest.importorskip("sentence_transformers")
```

(The existing `import pytest` line may already be present — if so, just add the `importorskip` call below the imports, before the `@pytest.fixture` definitions.)

- [ ] **Step 3: Guard the embeddings-enabled composition test**

In `model_service/tests/test_features_v2.py`, inside `test_all_enabled_columns_align_fit_and_transform`, add as the first line of the function body:

```python
    pytest.importorskip("sentence_transformers")
```

`pytest` is already imported at the top of that file. The other three tests in the file don't use embeddings and must keep running.

- [ ] **Step 4: Verify the suite still passes with embeddings installed**

Run: `cd model_service && pytest -q`
Expected: same as v0.2.0 — 40 passed, 5 skipped (census). With `sentence_transformers` present, the embedding tests run; the importorskip is a no-op.

- [ ] **Step 5: Verify the suite still passes WITHOUT embeddings (simulating prod image)**

Run:
```bash
cd model_service && python -c "import sentence_transformers" 2>/dev/null && echo "installed (skip this check)" || pytest -q
```
If `sentence_transformers` is installed locally, this check is skipped (you can't easily uninstall it just to test). The importorskip guards guarantee the suite is green in an environment without it — that is the production image. Document that the CI/prod path runs `pip install -e ".[dev]"` (no embeddings extra).

- [ ] **Step 6: Commit**

```bash
git add model_service/pyproject.toml model_service/tests/test_embeddings.py model_service/tests/test_features_v2.py
git -c user.name=Rikki -c user.email=wrjgouwu@gmail.com commit -m "chore(model): move sentence-transformers to optional [embeddings] extra (lean prod image)"
```

---

## Task 2: StagingClient — HMAC-signed POST to the staging API

**Files:**
- Create: `api/app/services/staging_client.rb`
- Create: `api/spec/services/staging_client_spec.rb`

- [ ] **Step 1: Write failing test `api/spec/services/staging_client_spec.rb`**

```ruby
require "rails_helper"
require "openssl"

RSpec.describe StagingClient do
  let(:base_url) { "https://pro.houseparty.dev" }
  let(:app_name) { "gauntlet" }
  let(:secret) { "test-signing-secret" }
  let(:client) { StagingClient.new(base_url: base_url, app_name: app_name, signing_secret: secret) }
  let(:body) { { "name" => "Demo", "zip" => "78704", "phone" => "5125550123", "summary" => "leak" } }

  it "POSTs to /api/bookings with the documented HMAC headers" do
    stub = stub_request(:post, "#{base_url}/api/bookings")
      .to_return(status: 200, body: { "id" => "bk_1" }.to_json, headers: { "Content-Type" => "application/json" })

    result = client.create_booking(body)

    expect(result).to eq({ "id" => "bk_1" })
    expect(stub).to have_been_requested
  end

  it "computes App-Signature as HMAC-SHA256 of '<timestamp>.<payload>'" do
    captured = {}
    stub_request(:post, "#{base_url}/api/bookings").to_return do |req|
      captured[:headers] = req.headers
      captured[:raw_body] = req.body
      { status: 200, body: "{}", headers: { "Content-Type" => "application/json" } }
    end

    client.create_booking(body)

    ts = captured[:headers]["App-Timestamp"]
    expect(captured[:headers]["App-Name"]).to eq(app_name)
    expect(ts).to match(/\A\d+\z/)
    expected_sig = OpenSSL::HMAC.hexdigest("SHA256", secret, "#{ts}.#{captured[:raw_body]}")
    expect(captured[:headers]["App-Signature"]).to eq(expected_sig)
  end

  it "raises StagingClient::Error on a 4xx/5xx response" do
    stub_request(:post, "#{base_url}/api/bookings").to_return(status: 401, body: '{"error":"Unauthorized"}')
    expect { client.create_booking(body) }.to raise_error(StagingClient::Error, /401/)
  end
end
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd api && bundle exec rspec spec/services/staging_client_spec.rb`
Expected: `NameError: uninitialized constant StagingClient`.

- [ ] **Step 3: Implement `api/app/services/staging_client.rb`**

```ruby
require "faraday"
require "openssl"
require "json"

# Posts bookings to the HouseAccount staging API using HMAC-SHA256 auth.
#
# Signature scheme (per pro.houseparty.dev/api/reference):
#   message   = "<App-Timestamp>.<raw_json_body>"
#   signature = HMAC-SHA256 hexdigest(message, key: signing_secret)
# Headers: App-Name, App-Timestamp (UNIX seconds), App-Signature.
class StagingClient
  class Error < StandardError; end

  def initialize(
    base_url: ENV.fetch("HOUSEACCOUNT_STAGING_URL"),
    app_name: ENV.fetch("HOUSEACCOUNT_APP_NAME"),
    signing_secret: ENV.fetch("HOUSEACCOUNT_SIGNING_SECRET"),
    timeout: 5.0
  )
    @app_name = app_name
    @signing_secret = signing_secret
    @conn = Faraday.new(url: base_url) do |f|
      f.options.timeout = timeout
      f.options.open_timeout = 2.0
      f.adapter Faraday.default_adapter
    end
  end

  # body: Hash with string keys name/zip/phone/summary. Returns parsed JSON Hash.
  def create_booking(body)
    payload = JSON.generate(body)
    timestamp = Time.now.to_i.to_s
    signature = OpenSSL::HMAC.hexdigest("SHA256", @signing_secret, "#{timestamp}.#{payload}")

    response = @conn.post("/api/bookings") do |req|
      req.headers["Content-Type"] = "application/json"
      req.headers["App-Name"] = @app_name
      req.headers["App-Timestamp"] = timestamp
      req.headers["App-Signature"] = signature
      req.body = payload
    end

    unless response.status.between?(200, 299)
      raise Error, "staging returned #{response.status}: #{response.body}"
    end

    response.body.to_s.empty? ? {} : JSON.parse(response.body)
  end
end
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cd api && bundle exec rspec spec/services/staging_client_spec.rb`
Expected: 3 examples, 0 failures.

- [ ] **Step 5: Commit**

```bash
git add api/app/services/staging_client.rb api/spec/services/staging_client_spec.rb
git -c user.name=Rikki -c user.email=wrjgouwu@gmail.com commit -m "feat(api): HMAC-signed StagingClient for HouseAccount bookings endpoint"
```

---

## Task 3: StagingSubmission — map pricing request + estimate → booking body

**Files:**
- Create: `api/app/services/staging_submission.rb`
- Create: `api/spec/services/staging_submission_spec.rb`

- [ ] **Step 1: Write failing test `api/spec/services/staging_submission_spec.rb`**

```ruby
require "rails_helper"

RSpec.describe StagingSubmission do
  let(:request_payload) do
    {
      "job_id" => "abc",
      "service_category" => "Plumbing",
      "service_subtype" => "Water Heater Replacement",
      "zip_code" => "78704",
      "job_description" => "50-gallon gas water heater stopped working"
    }
  end
  let(:estimate) do
    {
      "estimate_lo" => 1450.0, "estimate_hi" => 2200.0, "estimate_midpoint" => 1825.0,
      "confidence" => 0.78, "model_version" => "rikki-pricing-v0.2.0"
    }
  end

  describe ".to_booking" do
    subject(:booking) { StagingSubmission.to_booking(request_payload, estimate) }

    it "uses the request zip" do
      expect(booking["zip"]).to eq("78704")
    end

    it "emits a 10-digit placeholder phone (PII is stripped from our data)" do
      expect(booking["phone"]).to match(/\A\d{10}\z/)
    end

    it "uses a stable placeholder name derived from job_id" do
      expect(booking["name"]).to include("abc")
    end

    it "maps estimate_lo/hi to the native estimate object" do
      expect(booking["estimate"]).to eq({ "minimum" => 1450.0, "maximum" => 2200.0 })
    end

    it "puts the job description (and confidence note) in summary" do
      expect(booking["summary"]).to include("Plumbing")
      expect(booking["summary"]).to include("50-gallon gas water heater")
      expect(booking["summary"]).to include("0.78")  # confidence carried as a note
    end

    it "produces the four required fields plus the estimate object" do
      expect(booking.keys).to match_array(%w[name zip phone summary estimate])
    end
  end
end
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd api && bundle exec rspec spec/services/staging_submission_spec.rb`
Expected: `NameError: uninitialized constant StagingSubmission`.

- [ ] **Step 3: Implement `api/app/services/staging_submission.rb`**

```ruby
# Maps an internal pricing request + our model's estimate into the HouseAccount
# staging booking shape { name, zip, phone, summary, estimate: {minimum, maximum} }.
#
# The booking endpoint has a native optional `estimate` object, so estimate_lo/hi map
# directly to estimate.minimum/maximum. The midpoint, confidence, and model_version
# (which the estimate object doesn't carry) ride along in `summary` for traceability.
# Name/phone are placeholders: the training data is PII-stripped, and the staging
# endpoint only requires those fields be present and well-formed.
class StagingSubmission
  PLACEHOLDER_PHONE = "5125550100".freeze

  def self.to_booking(request_payload, estimate)
    category = request_payload["service_category"]
    subtype = request_payload["service_subtype"]
    description = request_payload["job_description"]

    summary = [
      "#{category}#{subtype ? " / #{subtype}" : ""}: #{description}",
      "AI midpoint $#{fmt(estimate["estimate_midpoint"])}, confidence #{estimate["confidence"]}",
      "model_version: #{estimate["model_version"]}"
    ].join(" | ")

    {
      "name" => "Pricing Demo #{request_payload["job_id"]}",
      "zip" => request_payload["zip_code"].to_s,
      "phone" => PLACEHOLDER_PHONE,
      "summary" => summary,
      "estimate" => {
        "minimum" => estimate["estimate_lo"].to_f,
        "maximum" => estimate["estimate_hi"].to_f
      }
    }
  end

  def self.fmt(value)
    format("%.0f", value.to_f)
  end
end
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cd api && bundle exec rspec spec/services/staging_submission_spec.rb`
Expected: 5 examples, 0 failures.

- [ ] **Step 5: Commit**

```bash
git add api/app/services/staging_submission.rb api/spec/services/staging_submission_spec.rb
git -c user.name=Rikki -c user.email=wrjgouwu@gmail.com commit -m "feat(api): StagingSubmission maps pricing request + estimate to booking body"
```

---

## Task 4: End-to-end staging orchestration (rake task) + mocked integration test

**Files:**
- Create: `api/lib/tasks/staging.rake`
- Create: `api/spec/requests/staging_integration_spec.rb`
- Modify: `api/config/application.rb` (ensure `lib/tasks` is loaded — Rails loads `lib/tasks/*.rake` by default via Rake, no change usually needed; verify)

- [ ] **Step 1: Write failing integration test `api/spec/requests/staging_integration_spec.rb`**

This test exercises the orchestration directly through the service objects (not the rake task, which is just a thin CLI wrapper). It mocks both the model service and the staging endpoint.

```ruby
require "rails_helper"

RSpec.describe "Staging integration (booking in → model → staging out)" do
  let(:request_payload) do
    {
      "job_id" => "e2e-1",
      "service_category" => "Plumbing",
      "zip_code" => "78704",
      "job_description" => "replace kitchen sink shutoff valve"
    }
  end
  let(:model_response) do
    {
      "job_id" => "e2e-1",
      "estimate_lo" => 120.0, "estimate_hi" => 180.0, "estimate_midpoint" => 150.0,
      "confidence" => 0.72, "model_version" => "rikki-pricing-v0.2.0"
    }
  end

  it "calls the model, builds a booking, and posts it to staging with HMAC headers" do
    model_stub = stub_request(:post, "http://model.test:8001/predict")
      .to_return(status: 200, body: model_response.to_json, headers: { "Content-Type" => "application/json" })

    staging_stub = stub_request(:post, "https://pro.houseparty.dev/api/bookings")
      .with(headers: { "App-Name" => "gauntlet" })
      .to_return(status: 200, body: { "id" => "bk_e2e" }.to_json, headers: { "Content-Type" => "application/json" })

    estimate = ModelClient.new.predict(request_payload)
    booking = StagingSubmission.to_booking(request_payload, estimate)
    result = StagingClient.new(
      base_url: "https://pro.houseparty.dev", app_name: "gauntlet", signing_secret: "s"
    ).create_booking(booking)

    expect(result).to eq({ "id" => "bk_e2e" })
    expect(model_stub).to have_been_requested
    expect(staging_stub).to have_been_requested
  end
end
```

This relies on `ENV["MODEL_SERVICE_URL"]` being `http://model.test:8001`, which `rails_helper.rb` already sets.

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd api && bundle exec rspec spec/requests/staging_integration_spec.rb`
Expected: fails only if the services aren't wired — since Tasks 2 & 3 created `StagingClient`/`StagingSubmission` and `ModelClient` exists, this should pass once those are present. If it fails, it indicates a wiring bug to fix. (TDD note: this test is written to lock the contract between the three services.)

- [ ] **Step 3: Implement the rake task `api/lib/tasks/staging.rake`**

```ruby
require "json"

namespace :staging do
  desc "Price a booking and post the estimate to the HouseAccount staging endpoint. " \
       "Usage: rails 'staging:submit[path/to/booking.json]'"
  task :submit, [:payload_path] => :environment do |_t, args|
    raise "Provide a JSON payload path: rails 'staging:submit[booking.json]'" unless args[:payload_path]

    request_payload = JSON.parse(File.read(args[:payload_path]))
    estimate = ModelClient.new.predict(request_payload)
    booking = StagingSubmission.to_booking(request_payload, estimate)
    result = StagingClient.new.create_booking(booking)

    puts JSON.pretty_generate({ "estimate" => estimate, "booking_sent" => booking, "staging_response" => result })
  end
end
```

- [ ] **Step 4: Verify the test passes**

Run: `cd api && bundle exec rspec spec/requests/staging_integration_spec.rb`
Expected: 1 example, 0 failures.

- [ ] **Step 5: Run the full Rails suite (no regression)**

Run: `cd api && bundle exec rspec`
Expected: all prior specs plus the three new staging specs pass.

- [ ] **Step 6: Commit**

```bash
git add api/lib/tasks/staging.rake api/spec/requests/staging_integration_spec.rb
git -c user.name=Rikki -c user.email=wrjgouwu@gmail.com commit -m "feat(api): staging submission rake task + end-to-end mocked integration test"
```

---

## Task 5: Fly.io deploy config (two apps) + dockerignore

**Files:**
- Create: `model_service/.dockerignore`
- Create: `api/.dockerignore`
- Create: `model_service/fly.toml`
- Create: `api/fly.toml`
- Modify: `model_service/Dockerfile` (COPY baked artifacts)

- [ ] **Step 1: Write `model_service/.dockerignore`**

Keep the build context small but DO include `artifacts/` (baked model) and exclude caches:

```
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
tests/
artifacts_base/
```

(Note: `artifacts/` is intentionally NOT listed — it must be copied into the image.)

- [ ] **Step 2: Write `api/.dockerignore`**

```
log/
tmp/
.bundle/
vendor/bundle/
coverage/
spec/
.rspec_status
```

- [ ] **Step 3: Bake artifacts into the model image**

In `model_service/Dockerfile`, after the `COPY pricing ./pricing` line and before/around the `RUN pip install`, add a line to copy the trained artifacts:

```dockerfile
COPY artifacts ./artifacts
```

Place it after `RUN pip install -e ".[dev]"`. The full relevant section becomes:

```dockerfile
COPY pyproject.toml ./
COPY pricing ./pricing
RUN pip install -e ".[dev]"
COPY artifacts ./artifacts
```

**Precondition documented in DEPLOYMENT.md:** run `make train` (writing `artifacts/`) before `docker build`/`fly deploy`, since `artifacts/` is gitignored and must exist in the build context.

- [ ] **Step 4: Write `model_service/fly.toml`** (internal-only model app)

```toml
app = "houseaccount-pricing-model"
primary_region = "iad"

[build]
  dockerfile = "Dockerfile"

[env]
  PRICING_ARTIFACT_DIR = "/app/artifacts"
  MODEL_VERSION = "rikki-pricing-v0.2.0"

# Internal-only: the API reaches this over Fly private networking
# (houseaccount-pricing-model.internal:8001). No public [http_service].
[[services]]
  internal_port = 8001
  protocol = "tcp"
  auto_stop_machines = false
  min_machines_running = 1

  [[services.tcp_checks]]
    interval = "15s"
    timeout = "2s"
    grace_period = "30s"

[[vm]]
  cpu_kind = "shared"
  cpus = 1
  memory = "1gb"
```

- [ ] **Step 5: Write `api/fly.toml`** (public API app)

```toml
app = "houseaccount-pricing-api"
primary_region = "iad"

[build]
  dockerfile = "Dockerfile"

[env]
  RAILS_ENV = "production"
  MODEL_SERVICE_URL = "http://houseaccount-pricing-model.internal:8001"
  MODEL_VERSION = "rikki-pricing-v0.2.0"
  HOUSEACCOUNT_STAGING_URL = "https://pro.houseparty.dev"
  HOUSEACCOUNT_APP_NAME = "gauntlet"

[http_service]
  internal_port = 3000
  force_https = true
  auto_stop_machines = true
  min_machines_running = 1

  [[http_service.checks]]
    method = "GET"
    path = "/health"
    interval = "15s"
    timeout = "2s"
    grace_period = "20s"

[[vm]]
  cpu_kind = "shared"
  cpus = 1
  memory = "512mb"
```

Secrets (`GAUNTLET_PRICING_SECRET`, `HOUSEACCOUNT_SIGNING_SECRET`, `DATABASE_URL`) are NOT in `fly.toml` — they're set via `fly secrets set` (documented in DEPLOYMENT.md).

- [ ] **Step 6: Verify both fly.toml files parse as valid TOML**

Run:
```bash
cd "/Users/rikki/Desktop/HouseAccount Pricing/.claude/worktrees/houseaccount-pricing-spec" && python3 -c "
import tomllib
for p in ['model_service/fly.toml', 'api/fly.toml']:
    with open(p, 'rb') as f:
        tomllib.load(f)
    print('valid:', p)
"
```
Expected: both print `valid:`.

- [ ] **Step 7: Commit**

```bash
git add model_service/.dockerignore api/.dockerignore model_service/fly.toml api/fly.toml model_service/Dockerfile
git -c user.name=Rikki -c user.email=wrjgouwu@gmail.com commit -m "feat(deploy): fly.toml for api + model apps, dockerignore, bake artifacts into model image"
```

---

## Task 6: DEPLOYMENT.md

**Files:**
- Create: `DEPLOYMENT.md`

- [ ] **Step 1: Write `DEPLOYMENT.md`**

```markdown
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
  api bundle exec rails 'staging:submit[booking.json]'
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

## Fly.io

Two apps: a public Ruby API (`houseaccount-pricing-api`) and an internal-only Python
model service (`houseaccount-pricing-model`) reachable over Fly private networking.

### 1. Train and bake the model

```bash
docker-compose run --rm model make train   # ensures model_service/artifacts/ exists
```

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

fly secrets set --app houseaccount-pricing-api \
  GAUNTLET_PRICING_SECRET="<signing-secret>" \
  HOUSEACCOUNT_SIGNING_SECRET="<signing-secret>"

fly deploy
fly run --app houseaccount-pricing-api bundle exec rails db:migrate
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
| `DATABASE_URL` | predictions audit log | Fly Postgres attach |
| `CENSUS_API_KEY` (optional) | Census features | api.census.gov/data/key_signup.html |
| `ANTHROPIC_API_KEY` (optional, Plan 3) | LLM scope + RAG | Anthropic console |
```

- [ ] **Step 2: Commit**

```bash
git add DEPLOYMENT.md
git -c user.name=Rikki -c user.email=wrjgouwu@gmail.com commit -m "docs: deployment guide (local docker-compose + fly.io + staging submission)"
```

---

## Task 7: modeling_approach.md (required submission doc)

**Files:**
- Create: `docs/modeling_approach.md`

- [ ] **Step 1: Write `docs/modeling_approach.md`**

```markdown
# Modeling Approach

## Problem

Predict the final price of a home-service job from a booking payload, returning a
price range, a point estimate, and a calibrated confidence. Two MAPE targets must
be beaten: blended MAPE on the 411 priced rows (baseline 11.6%) and real-only MAPE
on a held-out real-priced subset (baseline ~40%).

## Data

- 1,432 rows, 18 service categories; 411 have a `final_price` (the supervised signal).
- No structured scope fields — scope lives in `job_description` free text.
- Every row carries the previous model's `original_estimate` (lo/mid/hi), which is a
  strong baseline: echoing `original_estimate` alone scores ~11.6% MAPE.

## Features (v0.2.0)

- **Category** one-hot (18), normalized title-case ↔ kebab-case.
- **Subtype** target-encoded against `final_price` with Bayesian smoothing.
- **ZIP** → (optional) Census ACS demographics: median income, housing units,
  owner-occupied %, median home value, population. National-median fallback.
  Opt-in via a free Census API key.
- **Deadline** ordinal; **booking month** cyclical (sin/cos).
- **original_estimate** lo/mid/hi (imputed + missingness flag).
- **TF-IDF** over `job_description` (top-200 terms, 1–2 grams). Shipped.
- **Embeddings** (MiniLM + PCA): built and tested, but disabled in the shipped GBM
  after ablation showed it slightly worsened MAPE on this small dataset. Retained for
  the Plan 3 RAG retriever.

## Model

- **LightGBM** regressor; linear vs `log(final_price)` target chosen by 5-fold CV MAPE.
- **Quantile regressors** at P10/P90 for the lo/hi bounds.
- **Blend with baseline:** the GBM alone (~12% MAPE) does not beat the strong
  `original_estimate` baseline, so a single CV-learned weight `α` blends
  `α·gbm + (1−α)·original_estimate` (lands at α ≈ 0.45–0.5). This guarantees we never
  lose much to baseline while capturing signal where the GBM has it.

## Confidence & out-of-distribution handling

- Raw confidence = interval width relative to midpoint, then **isotonic-calibrated**
  against the empirical CV interval-hit rate (when we say 0.8, the interval covers the
  true price ~80% of the time).
- **OOD ceiling (hard, per brief):** confidence is capped below 0.5 when midpoint
  > $5,000, interval > 3× median training range, or the category is outside the 10
  production verticals. OOD inputs are passed through (never rejected) with low
  confidence so the marketplace can route them.

## Results

| Metric | Baseline | v0.1.0 | v0.2.0 |
| --- | --- | --- | --- |
| Blended MAPE (411, 5-fold CV) | 11.6% | 11.02% | **10.90%** |
| Real-only MAPE (27-row holdout) | ~40% | 17.95% | **17.96%** |

## What we'd do next

- Plan 3: per-category LLM scope extraction (Haiku) + RAG-LLM pricer over retrieved
  comparables + a stacking meta-learner — the embedding builder is already in place.
- Larger labeled set would likely let the embeddings and Census features contribute
  rather than add variance.
```

- [ ] **Step 2: Commit**

```bash
git add docs/modeling_approach.md
git -c user.name=Rikki -c user.email=wrjgouwu@gmail.com commit -m "docs: modeling approach document (required submission deliverable)"
```

---

## Task 8: Demo script + AI_USAGE reflection

**Files:**
- Create: `DEMO.md`
- Modify: `AI_USAGE.md`

- [ ] **Step 1: Write `DEMO.md` (video storyboard)**

```markdown
# Demo Video Script (~3–4 minutes)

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
- `rails 'staging:submit[booking.json]'`
- Point at the output: estimate computed → booking body (price in the native
  `estimate` object, `minimum`/`maximum` = lo/hi; midpoint+confidence noted in `summary`)
  → HMAC-signed POST to pro.houseparty.dev/api/bookings → staging Booking response.

## 5. Confidence + OOD + tests (30s)
- Show `pytest -q` (model) and `rspec` (api) both green.
- Mention isotonic calibration and the Appendix A error matrix (401/400/405/500).

## 6. Close (15s)
- "Clean separation: data / model / API layers. Secrets via env. README clone-to-run
  under 15 minutes. Next: LLM scope extraction + RAG pricer."
```

- [ ] **Step 2: Write the reflection in `AI_USAGE.md`**

Replace the `## Reflection` section's placeholder (`*To be written at project completion.*`) with:

```markdown
## Reflection

**Where AI helped most.** Scaffolding the two-service architecture, the Rails Appendix-A
error matrix, and the feature/eval pipeline went fast with a coding agent — mechanical,
well-specified work. The comparative research across TaskRabbit/Thumbtack/Angi/Handy/Porch
reshaped the design (category-aware scope schemas, confidence as a routing signal).

**Where AI produced bad output (and how it was caught).**
- The first eval protocol concatenated holdout predictions with CV predictions, masking
  that the GBM was *worse* than the trivial `original_estimate` baseline. Caught by hand-
  computing the baseline MAPE. Fix: uniform 5-fold CV + a learned blend weight.
- The plan assumed credential-free Census API access; the Bureau now requires a key. Caught
  at runtime (HTML "Missing Key" page broke `resp.json()`). Made Census opt-in.
- Embeddings were assumed to help; ablation showed they slightly hurt MAPE on 411 rows.
  Disabled them rather than ship features that worsen the metric.

**What I'd do differently.** Validate external-data access (Census key) and run the
baseline-vs-model ablation *before* building feature infrastructure — two of the three
issues above were assumptions that a 10-minute check would have surfaced. Lead with the
eval harness as the first artifact, not the feature pipeline.
```

- [ ] **Step 3: Commit and tag**

```bash
git add DEMO.md AI_USAGE.md
git -c user.name=Rikki -c user.email=wrjgouwu@gmail.com commit -m "docs: demo video script + AI_USAGE reflection"
git tag -a v0.4.0 -m "Plan 4: staging integration (HMAC) + Fly deploy config + submission docs"
```

---

## Plan exit criteria checklist

- [x] `StagingClient` signs requests with HMAC-SHA256 and the documented headers; unit-tested.
- [x] `StagingSubmission` maps a pricing request + estimate into `{name, zip, phone, summary, estimate: {minimum, maximum}}`.
- [x] Rake task wires booking-in → model → staging; end-to-end mocked integration test green.
- [x] Production model image is lean (torch/sentence-transformers moved to an optional extra).
- [x] Fly.io config for two apps (public API + internal model) with health checks; valid TOML.
- [x] DEPLOYMENT.md covers local, Fly, staging submission, and secret handling.
- [x] modeling_approach.md and DEMO.md written; AI_USAGE reflection completed.
- [x] Full Rails + Python suites green.

## Manual steps (require human action — not automatable/testable here)

| Step | Why manual |
| --- | --- |
| `fly deploy` of both apps | Requires a Fly.io login + account |
| Live POST to `pro.houseparty.dev/api/bookings` | Real network call to HouseAccount staging; run once for the demo |
| Recording the demo video | Per DEMO.md storyboard |
| Confirm with Claudio: exact field names of the `estimate` object (`minimum`/`maximum`/`quote_count`) | Names taken from the reference's parsed summary, not a verbatim quote — confirm against the live doc before the demo |

## What remains (Plan 3, deferred — needs `ANTHROPIC_API_KEY`)

Per-category LLM scope extraction (Haiku), RAG-LLM pricer over retrieved comparables, and
the stacking meta-learner. The embedding builder (Plan 2) is the retriever's foundation.
