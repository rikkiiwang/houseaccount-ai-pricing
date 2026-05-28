require "rails_helper"

RSpec.describe IdempotencyStore do
  let(:store) { IdempotencyStore.new(ttl_seconds: 60) }

  it "stores and retrieves a response by job_id" do
    store.put("job-1", { "ok" => true, "job_id" => "job-1" })
    expect(store.get("job-1")).to eq({ "ok" => true, "job_id" => "job-1" })
  end

  it "returns nil for unknown job_id" do
    expect(store.get("missing")).to be_nil
  end

  it "expires entries after ttl" do
    store = IdempotencyStore.new(ttl_seconds: 0.01)
    store.put("job-2", { "ok" => true })
    sleep 0.05
    expect(store.get("job-2")).to be_nil
  end

  it "is safe for concurrent access" do
    store = IdempotencyStore.new(ttl_seconds: 60)
    threads = 10.times.map do |i|
      Thread.new { store.put("k-#{i}", { "i" => i }) }
    end
    threads.each(&:join)
    10.times { |i| expect(store.get("k-#{i}")).to eq({ "i" => i }) }
  end
end
