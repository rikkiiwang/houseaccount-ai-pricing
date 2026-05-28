require "rails_helper"

RSpec.describe BearerAuth do
  let(:secret) { "expected-secret-value" }

  before { allow(ENV).to receive(:fetch).with("GAUNTLET_PRICING_SECRET").and_return(secret) }

  describe ".validate" do
    it "returns true for the correct bearer token" do
      header = "Bearer #{secret}"
      expect(BearerAuth.validate(header)).to be true
    end

    it "returns false for missing header" do
      expect(BearerAuth.validate(nil)).to be false
      expect(BearerAuth.validate("")).to be false
    end

    it "returns false for header without Bearer prefix" do
      expect(BearerAuth.validate(secret)).to be false
    end

    it "returns false for the wrong bearer token" do
      expect(BearerAuth.validate("Bearer wrong-secret")).to be false
    end

    it "uses constant-time comparison" do
      expect(ActiveSupport::SecurityUtils).to receive(:secure_compare).and_call_original
      BearerAuth.validate("Bearer #{secret}")
    end
  end
end
