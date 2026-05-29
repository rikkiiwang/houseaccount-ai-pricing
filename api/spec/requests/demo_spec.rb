require "rails_helper"

RSpec.describe "Demo interface", type: :request do
  # Echo each input back as a prediction so any row count works end-to-end.
  def stub_model
    stub_request(:post, "http://model.test:8001/predict_batch").to_return do |request|
      items = JSON.parse(request.body)["items"]
      body = {
        items: items.map do |it|
          mid = (it["original_estimate"] || 100).to_f
          {
            "job_id" => it["job_id"], "estimate_lo" => mid * 0.8, "estimate_hi" => mid * 1.2,
            "estimate_midpoint" => mid, "confidence" => 0.5, "model_version" => "test-v"
          }
        end
      }
      { status: 200, body: body.to_json, headers: { "Content-Type" => "application/json" } }
    end
  end

  def csv_upload(content, name = "demo.csv")
    Rack::Test::UploadedFile.new(StringIO.new(content), "text/csv", original_filename: name)
  end

  describe "GET /demo" do
    it "serves the HTML page with the upload control, no auth required" do
      get "/demo"
      expect(response).to have_http_status(:ok)
      expect(response.media_type).to eq("text/html")
      expect(response.body).to include("Score CSV")
    end
  end

  describe "POST /demo/score (CSV upload)" do
    before { stub_model }

    it "scores an uploaded sample CSV and returns summary + rows, no auth required" do
      post "/demo/score", params: { file: fixture_file_upload("demo_sample.csv", "text/csv") }
      expect(response).to have_http_status(:ok)
      json = response.parsed_body
      expect(json["rows"].length).to eq(4)
      expect(json["summary"]["real_mape"]["n"]).to eq(2)
      expect(json["summary"]["blended_mape"]["n"]).to eq(4)
      expect(json["summary"]["degraded"]).to be(false)
    end

    it "returns 422 with a friendly message when a required column is missing" do
      post "/demo/score", params: { file: csv_upload("service_category,zip_code\nPlumbing,78704\n") }
      expect(response).to have_http_status(:unprocessable_entity)
      expect(response.parsed_body["error"]).to match(/job_description/)
    end
  end

  describe "POST /demo/score (single job JSON)" do
    before { stub_model }

    it "scores one job and returns a single row" do
      post "/demo/score",
           params: { service_category: "Plumbing", zip_code: "78704",
                     job_description: "leak", original_estimate: "1000" },
           as: :json
      expect(response).to have_http_status(:ok)
      expect(response.parsed_body["rows"].length).to eq(1)
      expect(response.parsed_body["rows"][0]["estimate_midpoint"]).to eq(1000.0)
    end

    it "returns 422 when no file and no job fields are provided" do
      post "/demo/score", params: {}, as: :json
      expect(response).to have_http_status(:unprocessable_entity)
    end
  end

  describe "when the model service is down" do
    it "returns 502 with a friendly message" do
      stub_request(:post, "http://model.test:8001/predict_batch").to_return(status: 500, body: "boom")
      post "/demo/score", params: { file: fixture_file_upload("demo_sample.csv", "text/csv") }
      expect(response).to have_http_status(:bad_gateway)
      expect(response.parsed_body["error"]).to match(/unavailable/i)
    end
  end
end
