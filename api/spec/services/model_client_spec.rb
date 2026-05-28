require "rails_helper"

RSpec.describe ModelClient do
  let(:payload) do
    {
      "job_id" => "x1", "service_category" => "Plumbing",
      "zip_code" => "78704", "job_description" => "leak"
    }
  end
  let(:upstream_body) do
    {
      "job_id" => "x1",
      "estimate_lo" => 120.5, "estimate_hi" => 200.0, "estimate_midpoint" => 160.25,
      "confidence" => 0.7, "model_version" => "test"
    }
  end

  it "POSTs to the configured model service and returns a parsed hash" do
    stub_request(:post, "http://model.test:8001/predict")
      .with(body: payload.to_json)
      .to_return(status: 200, body: upstream_body.to_json, headers: { "Content-Type" => "application/json" })
    result = ModelClient.new.predict(payload)
    expect(result).to eq(upstream_body)
  end

  it "raises ModelClient::Timeout when upstream times out" do
    stub_request(:post, "http://model.test:8001/predict").to_timeout
    expect { ModelClient.new.predict(payload) }.to raise_error(ModelClient::Timeout)
  end

  it "raises ModelClient::ServerError on 5xx" do
    stub_request(:post, "http://model.test:8001/predict").to_return(status: 500, body: "boom")
    expect { ModelClient.new.predict(payload) }.to raise_error(ModelClient::ServerError)
  end
end
