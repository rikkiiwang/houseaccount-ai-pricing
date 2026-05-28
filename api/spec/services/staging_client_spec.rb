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
