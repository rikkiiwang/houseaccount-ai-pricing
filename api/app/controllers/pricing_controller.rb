class PricingController < ApplicationController
  REQUIRED_FIELDS = %w[job_id service_category zip_code job_description].freeze

  def estimate
    return render_error(401, "Unauthorized") unless BearerAuth.validate(request.headers["Authorization"])

    payload = parse_body
    return render_error(400, "Malformed JSON") if payload.equal?(:malformed)

    missing = REQUIRED_FIELDS.find { |f| payload[f].to_s.strip.empty? }
    return render_error(400, "#{missing} required") if missing

    if (cached = idempotency_store.get(payload["job_id"]))
      return render json: cached
    end

    started_at = Process.clock_gettime(Process::CLOCK_MONOTONIC)

    begin
      upstream = model_client.predict(payload)
    rescue ModelClient::Timeout, ModelClient::ServerError
      return render_error(500, "Model unavailable")
    end

    body = upstream.merge("ok" => true).slice(
      "ok", "job_id", "estimate_lo", "estimate_hi", "estimate_midpoint", "confidence", "model_version"
    )

    latency_ms = ((Process.clock_gettime(Process::CLOCK_MONOTONIC) - started_at) * 1000).to_i

    Prediction.create!(
      job_id: payload["job_id"],
      request: payload,
      response: body,
      latency_ms: latency_ms,
      model_version: body["model_version"]
    )

    idempotency_store.put(payload["job_id"], body)
    render json: body
  end

  def method_not_allowed
    render_error(405, "Method not allowed")
  end

  private

  def parse_body
    JSON.parse(request.raw_post)
  rescue JSON::ParserError
    :malformed
  end

  def render_error(status, message)
    render status: status, json: { "error" => message }
  end

  def model_client
    @model_client ||= ModelClient.new
  end

  def idempotency_store
    Rails.application.config.idempotency_store
  end
end
