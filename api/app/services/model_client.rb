require "faraday"

class ModelClient
  class Error < StandardError; end
  class Timeout < Error; end
  class ServerError < Error; end

  DEFAULT_TIMEOUT_SECONDS = 1.8
  # Batch scoring is one vectorized model call, but covers many rows + a larger
  # JSON payload, so it gets a more generous read timeout than a single predict.
  BATCH_TIMEOUT_SECONDS = 15.0

  def initialize(base_url: ENV.fetch("MODEL_SERVICE_URL"), timeout: DEFAULT_TIMEOUT_SECONDS,
                 batch_timeout: BATCH_TIMEOUT_SECONDS)
    @base_url = base_url
    @conn = build_conn(timeout)
    @batch_conn = build_conn(batch_timeout)
  end

  def predict(payload)
    post(@conn, "/predict", payload)
  end

  # rows: an array of normalized request hashes. Returns the array of per-row
  # prediction hashes from the model's /predict_batch (the "items" payload).
  def predict_batch(rows)
    body = post(@batch_conn, "/predict_batch", { items: rows })
    body.is_a?(Hash) ? body["items"] : body
  end

  private

  def build_conn(timeout)
    Faraday.new(url: @base_url) do |f|
      f.request :json
      f.response :json, content_type: /\bjson$/
      f.options.timeout = timeout
      f.options.open_timeout = 0.5
      f.adapter Faraday.default_adapter
    end
  end

  def post(conn, path, payload)
    response = conn.post(path, payload)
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

  def timeout_cause?(error)
    # NB: bare `Timeout` here would resolve to ModelClient::Timeout, so fully-qualify.
    cause = error.respond_to?(:wrapped_exception) ? error.wrapped_exception : nil
    cause ||= error.cause
    cause.is_a?(::Timeout::Error) ||
      (defined?(Net::OpenTimeout) && cause.is_a?(Net::OpenTimeout)) ||
      (defined?(Net::ReadTimeout) && cause.is_a?(Net::ReadTimeout))
  end
end
