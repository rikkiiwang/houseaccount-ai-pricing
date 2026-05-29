# Maps an internal pricing request + our model's estimate into the HouseAccount
# staging booking shape { name, zip, phone, summary, estimate: {minimum, maximum} }.
#
# The booking endpoint has a native optional `estimate` object, so estimate_lo/hi map
# directly to estimate.minimum/maximum. The midpoint, confidence, and model_version
# (which the estimate object doesn't carry) ride along in `summary` for traceability.
# Name/phone are placeholders: the training data is PII-stripped, and the staging
# endpoint only requires those fields be present and well-formed.
class StagingSubmission
  PLACEHOLDER_PHONE = "5125550100".freeze

  def self.to_booking(request_payload, estimate)
    category = request_payload["service_category"]
    subtype = request_payload["service_subtype"]
    description = request_payload["job_description"]

    summary = [
      "#{category}#{subtype ? " / #{subtype}" : ""}: #{description}",
      "AI midpoint $#{fmt(estimate["estimate_midpoint"])}, confidence #{estimate["confidence"]}",
      "model_version: #{estimate["model_version"]}"
    ].join(" | ")

    {
      "name" => "Pricing Demo #{request_payload["job_id"]}",
      "zip" => request_payload["zip_code"].to_s,
      "phone" => PLACEHOLDER_PHONE,
      "summary" => summary,
      # Per pro.houseparty.dev/api/reference: estimate is { min, max } as integer USD.
      # (Earlier {minimum, maximum} floats were silently dropped → booking.estimate was null.)
      "estimate" => {
        "min" => estimate["estimate_lo"].to_f.round,
        "max" => estimate["estimate_hi"].to_f.round
      }
    }
  end

  def self.fmt(value)
    format("%.0f", value.to_f)
  end
end
