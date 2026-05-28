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
    # Some adapters surface an open/read timeout as ConnectionFailed wrapping a
    # Net/Timeout error; classify those as Timeout, real connection drops as ServerError.
    raise Timeout, e.message if timeout_cause?(e)
    raise ServerError, e.message
  end

  private

  def timeout_cause?(error)
    # NB: bare `Timeout` here would resolve to ModelClient::Timeout, so fully-qualify.
    cause = error.respond_to?(:wrapped_exception) ? error.wrapped_exception : nil
    cause ||= error.cause
    cause.is_a?(::Timeout::Error) ||
      (defined?(Net::OpenTimeout) && cause.is_a?(Net::OpenTimeout)) ||
      (defined?(Net::ReadTimeout) && cause.is_a?(Net::ReadTimeout))
  end
end
