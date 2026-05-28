require "faraday"

class ModelClient
  class Error < StandardError; end
  class Timeout < Error; end
  class ServerError < Error; end

  DEFAULT_TIMEOUT_SECONDS = 1.8

  def initialize(base_url: ENV.fetch("MODEL_SERVICE_URL"), timeout: DEFAULT_TIMEOUT_SECONDS)
    @conn = Faraday.new(url: base_url) do |f|
      f.request :json
      f.response :json, content_type: /\bjson$/
      f.options.timeout = timeout
      f.options.open_timeout = 0.5
      f.adapter Faraday.default_adapter
    end
  end

  def predict(payload)
    response = @conn.post("/predict", payload)
    raise ServerError, "model returned #{response.status}" if response.status >= 500
    response.body
  rescue Faraday::TimeoutError => e
    raise Timeout, e.message
  rescue Faraday::ConnectionFailed => e
    raise ServerError, e.message
  end
end
