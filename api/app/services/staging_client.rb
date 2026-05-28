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
