require "rails_helper"

RSpec.describe DemoScoring do
  # Echoes a prediction per input so result size always matches the row count.
  def echo_client(midpoints: {})
    client = instance_double(ModelClient)
    allow(client).to receive(:predict_batch) do |inputs|
      inputs.map do |inp|
        mid = midpoints.fetch(inp[:job_id], (inp[:original_estimate] || 100).to_f)
        {
          "job_id" => inp[:job_id],
          "estimate_lo" => mid * 0.8, "estimate_hi" => mid * 1.2,
          "estimate_midpoint" => mid, "confidence" => 0.5, "model_version" => "test-v"
        }
      end
    end
    client
  end

  let(:sample_csv) { file_fixture("demo_sample.csv").read }

  describe "#score_csv with the sample schema" do
    subject(:result) do
      described_class.new(
        model_client: echo_client(midpoints: { "j1" => 2100.0, "j2" => 3400.0, "j3" => 150.0, "j4" => 110.0 })
      ).score_csv(sample_csv)
    end

    it "computes real-outcome MAPE only over rows with an actual final_price" do
      mape = result[:summary][:real_mape]
      # j1: |2100-2000|/2000=.05 ; j3: |150-160|/160=.0625 ; mean=.05625 over n=2
      expect(mape[:n]).to eq(2)
      expect(mape[:value]).to be_within(1e-6).of(0.05625)
      expect(mape[:target]).to eq(0.40)
      expect(mape[:beats]).to be(true)
    end

    it "computes blended MAPE over all rows, using original_estimate where final_price is blank" do
      mape = result[:summary][:blended_mape]
      # j2 target=3500 -> .0285714 ; j4 target=120 -> .0833333 ; plus j1/.05, j3/.0625
      expect(mape[:n]).to eq(4)
      expect(mape[:value]).to be_within(1e-6).of((0.05 + 0.0285714286 + 0.0625 + 0.0833333333) / 4)
      expect(mape[:target]).to eq(0.116)
      expect(mape[:beats]).to be(true)
    end

    it "maps estimate_lo/hi to the baseline and surfaces per-row comparison fields" do
      row = result[:rows].find { |r| r[:job_id] == "j1" }
      expect(row[:baseline]).to eq(1800.0)
      expect(row[:actual]).to eq(2000.0)
      expect(row[:estimate_midpoint]).to eq(2100.0)
      expect(row[:pct_error]).to be_within(1e-6).of(0.05)
    end

    it "is not degraded when original_estimate is present" do
      expect(result[:summary][:degraded]).to be(false)
      expect(result[:summary][:scored_rows]).to eq(4)
    end
  end

  describe "degraded mode (no original_estimate)" do
    let(:csv) do
      "service_category,zip_code,job_description\nPlumbing,78704,leaky faucet\nHVAC,78704,ac repair\n"
    end

    it "flags degraded, warns, but still scores every row" do
      result = described_class.new(model_client: echo_client).score_csv(csv)
      expect(result[:summary][:degraded]).to be(true)
      expect(result[:summary][:warnings].join).to match(/original_estimate/)
      expect(result[:rows].length).to eq(2)
    end
  end

  describe "no actuals anywhere" do
    let(:csv) do
      "service_category,zip_code,job_description,original_estimate\nPlumbing,78704,leak,1000\n"
    end

    it "reports no real-outcome MAPE but still computes blended against the baseline" do
      result = described_class.new(model_client: echo_client(midpoints: { "row-1" => 900.0 })).score_csv(csv)
      expect(result[:summary][:real_mape]).to be_nil
      expect(result[:summary][:blended_mape][:n]).to eq(1)
      expect(result[:summary][:blended_mape][:value]).to be_within(1e-6).of(0.1) # |900-1000|/1000
    end
  end

  describe "validation and robustness" do
    it "raises a friendly error when a required column is missing" do
      csv = "service_category,zip_code\nPlumbing,78704\n"
      expect { described_class.new(model_client: echo_client).score_csv(csv) }
        .to raise_error(DemoScoring::Error, /job_description/)
    end

    it "raises a friendly error on an empty CSV" do
      expect { described_class.new(model_client: echo_client).score_csv("") }
        .to raise_error(DemoScoring::Error, /no data rows/)
    end

    it "truncates to the row cap and records a warning" do
      header = "service_category,zip_code,job_description,original_estimate\n"
      body = (1..5).map { |i| "Plumbing,78704,job #{i},100" }.join("\n")
      result = described_class.new(model_client: echo_client).score_csv(header + body, row_cap: 3)
      expect(result[:summary][:truncated]).to be(true)
      expect(result[:summary][:scored_rows]).to eq(3)
      expect(result[:summary][:warnings].join).to match(/first 3 of 5/)
    end

    it "ignores a non-numeric final_price cell instead of crashing" do
      csv = "service_category,zip_code,job_description,original_estimate,final_price\n" \
            "Plumbing,78704,leak,1000,N/A\n"
      result = described_class.new(model_client: echo_client(midpoints: { "row-1" => 900.0 })).score_csv(csv)
      expect(result[:summary][:real_mape]).to be_nil
      expect(result[:rows].first[:actual]).to be_nil
    end
  end

  describe "#score_job" do
    it "scores a single job hash and returns one row" do
      job = { "service_category" => "Plumbing", "zip_code" => "78704",
              "job_description" => "leak", "original_estimate" => "1000" }
      result = described_class.new(model_client: echo_client(midpoints: { "row-1" => 980.0 })).score_job(job)
      expect(result[:rows].length).to eq(1)
      expect(result[:rows].first[:estimate_midpoint]).to eq(980.0)
    end
  end
end
