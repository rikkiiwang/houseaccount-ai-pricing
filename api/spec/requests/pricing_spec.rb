require "rails_helper"

RSpec.describe "POST /.netlify/functions/pricing-estimate" do
  let(:secret) { ENV.fetch("GAUNTLET_PRICING_SECRET") }
  let(:valid_headers) do
    { "Authorization" => "Bearer #{secret}", "Content-Type" => "application/json" }
  end
  let(:valid_payload) do
    {
      job_id: "abc",
      service_category: "Plumbing",
      service_subtype: "Water Heater Replacement",
      zip_code: "78704",
      job_description: "50-gallon gas water heater stopped working",
      deadline: "Within 1-2 weeks",
      booking_month: "2026-05",
      original_estimate: 1850
    }
  end
  let(:upstream_body) do
    {
      "job_id" => "abc",
      "estimate_lo" => 1450, "estimate_hi" => 2200, "estimate_midpoint" => 1825,
      "confidence" => 0.78, "model_version" => "rikki-pricing-test-v1"
    }
  end

  before { Rails.application.config.idempotency_store = IdempotencyStore.new(ttl_seconds: 60) }

  describe "happy path" do
    it "returns 200, wraps the success body, and logs a prediction row" do
      stub_request(:post, "http://model.test:8001/predict").to_return(
        status: 200, body: upstream_body.to_json, headers: { "Content-Type" => "application/json" }
      )
      expect {
        post "/.netlify/functions/pricing-estimate", params: valid_payload.to_json, headers: valid_headers
      }.to change(Prediction, :count).by(1)
      expect(response.status).to eq 200
      body = JSON.parse(response.body)
      expect(body).to eq({
        "ok" => true,
        "job_id" => "abc",
        "estimate_lo" => 1450, "estimate_hi" => 2200, "estimate_midpoint" => 1825,
        "confidence" => 0.78, "model_version" => "rikki-pricing-test-v1"
      })
      pred = Prediction.last
      expect(pred.job_id).to eq("abc")
      expect(pred.model_version).to eq("rikki-pricing-test-v1")
      expect(pred.response["confidence"]).to eq(0.78)
    end
  end

  describe "auth" do
    it "returns 401 when Authorization header is missing" do
      post "/.netlify/functions/pricing-estimate",
           params: valid_payload.to_json,
           headers: { "Content-Type" => "application/json" }
      expect(response.status).to eq 401
      expect(JSON.parse(response.body)).to eq({ "error" => "Unauthorized" })
    end

    it "returns 401 when bearer token is wrong" do
      post "/.netlify/functions/pricing-estimate",
           params: valid_payload.to_json,
           headers: { "Authorization" => "Bearer nope", "Content-Type" => "application/json" }
      expect(response.status).to eq 401
    end
  end

  describe "validation" do
    %i[job_id service_category zip_code job_description].each do |field|
      it "returns 400 when #{field} is missing" do
        payload = valid_payload.dup
        payload.delete(field)
        post "/.netlify/functions/pricing-estimate", params: payload.to_json, headers: valid_headers
        expect(response.status).to eq 400
        expect(JSON.parse(response.body)).to eq({ "error" => "#{field} required" })
      end
    end

    it "returns 400 for malformed JSON" do
      post "/.netlify/functions/pricing-estimate", params: "{not json", headers: valid_headers
      expect(response.status).to eq 400
      expect(JSON.parse(response.body)).to eq({ "error" => "Malformed JSON" })
    end
  end

  describe "method handling" do
    it "returns 405 with JSON body for GET" do
      get "/.netlify/functions/pricing-estimate", headers: valid_headers
      expect(response.status).to eq 405
      expect(JSON.parse(response.body)).to eq({ "error" => "Method not allowed" })
    end
  end

  describe "idempotency" do
    it "returns the same response for a repeated job_id without calling the model again" do
      stub = stub_request(:post, "http://model.test:8001/predict").to_return(
        status: 200, body: upstream_body.to_json, headers: { "Content-Type" => "application/json" }
      )
      post "/.netlify/functions/pricing-estimate", params: valid_payload.to_json, headers: valid_headers
      post "/.netlify/functions/pricing-estimate", params: valid_payload.to_json, headers: valid_headers
      expect(stub).to have_been_requested.times(1)
    end
  end

  describe "upstream failure" do
    it "returns 500 with the documented body when the model service errors" do
      stub_request(:post, "http://model.test:8001/predict").to_return(status: 500, body: "boom")
      post "/.netlify/functions/pricing-estimate", params: valid_payload.to_json, headers: valid_headers
      expect(response.status).to eq 500
      expect(JSON.parse(response.body)).to eq({ "error" => "Model unavailable" })
    end

    it "returns 500 when the model service times out" do
      stub_request(:post, "http://model.test:8001/predict").to_timeout
      post "/.netlify/functions/pricing-estimate", params: valid_payload.to_json, headers: valid_headers
      expect(response.status).to eq 500
    end
  end
end
