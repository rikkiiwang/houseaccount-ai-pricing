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

    it "maps estimate_lo/hi to the native estimate object as integer min/max" do
      expect(booking["estimate"]).to eq({ "min" => 1450, "max" => 2200 })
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
