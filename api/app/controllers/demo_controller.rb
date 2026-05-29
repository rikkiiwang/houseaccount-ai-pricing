# Public demo interface. No bearer auth (unlike PricingController) — it calls the
# model server-side, so the API token is never exposed to the browser.
class DemoController < ApplicationController
  PAGE_PATH = Rails.root.join("app/views_static/demo.html").freeze
  MAX_UPLOAD_BYTES = 5.megabytes
  JOB_FIELDS = %w[
    service_category service_subtype zip_code booking_month job_description
    deadline original_estimate estimate_lo estimate_hi
  ].freeze

  def show
    render body: File.read(PAGE_PATH), content_type: "text/html"
  end

  def score
    result =
      if (upload = params[:file]).respond_to?(:read)
        raise DemoScoring::Error, "That file is too large (max 5 MB)." if upload.size > MAX_UPLOAD_BYTES
        DemoScoring.new.score_csv(upload.read)
      else
        job = job_params
        raise DemoScoring::Error, "Upload a CSV file or fill in the job fields." if job.values.all?(&:blank?)
        DemoScoring.new.score_job(job)
      end

    render json: result
  rescue DemoScoring::Error => e
    render status: :unprocessable_entity, json: { error: e.message }
  rescue ModelClient::Timeout, ModelClient::ServerError
    render status: :bad_gateway, json: { error: "The model service is unavailable right now. Please try again." }
  end

  private

  def job_params
    params.permit(*JOB_FIELDS).to_h.stringify_keys
  end
end
