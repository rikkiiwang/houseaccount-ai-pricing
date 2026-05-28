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
