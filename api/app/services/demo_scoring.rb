require "csv"

# Turns an uploaded CSV (HouseAccount sample schema) — or a single job — into
# per-row predictions plus an accuracy summary, by batch-scoring through the model.
#
# Accuracy is reported two ways (mirroring model_service/pricing/eval.py):
#   * real-outcome MAPE: our midpoint vs the actual final_price, over rows that have
#     a real final_price. Compared to the 40% real-outcomes target.
#   * blended MAPE: same, but rows without a final_price fall back to original_estimate
#     as the target. Compared to the 11.6% blended target. Labeled in the UI as
#     matching our reported eval.
class DemoScoring
  class Error < StandardError; end

  REQUIRED_COLUMNS = %w[service_category zip_code job_description].freeze
  REAL_TARGET = 0.40
  BLENDED_TARGET = 0.116
  DEFAULT_ROW_CAP = 1000

  def initialize(model_client: ModelClient.new)
    @model_client = model_client
  end

  # csv_text: the raw CSV string. Returns a result Hash { summary:, rows: }.
  def score_csv(csv_text, row_cap: DEFAULT_ROW_CAP)
    table = parse(csv_text)
    raise Error, "The CSV has no data rows." if table.empty?
    validate_columns!(table.first)

    total = table.length
    truncated = total > row_cap
    raw_rows = table.first(row_cap)
    score(raw_rows, total: total, truncated: truncated)
  end

  # job: a single job Hash (string keys) from the single-job form.
  def score_job(job)
    score([job.stringify_keys], total: 1, truncated: false)
  end

  private

  def parse(csv_text)
    CSV.parse(csv_text, headers: true, skip_blanks: true).map(&:to_h)
  rescue CSV::MalformedCSVError => e
    raise Error, "That file could not be read as CSV (#{e.message})."
  end

  def validate_columns!(first_row)
    missing = REQUIRED_COLUMNS.reject { |c| first_row.key?(c) }
    return if missing.empty?
    raise Error, "Missing required column(s): #{missing.join(', ')}. " \
                 "Expected the HouseAccount schema (service_category, zip_code, job_description, ...)."
  end

  def score(raw_rows, total:, truncated:)
    inputs = raw_rows.each_with_index.map { |row, i| to_input(row, i) }
    degraded = inputs.none? { |inp| inp[:original_estimate].to_f.positive? }

    predictions = @model_client.predict_batch(inputs)
    rows = raw_rows.each_with_index.map do |raw, i|
      build_row(raw, inputs[i], predictions[i])
    end

    {
      summary: {
        degraded: degraded,
        truncated: truncated,
        total_rows: total,
        scored_rows: rows.length,
        model_version: predictions.first && predictions.first["model_version"],
        real_mape: real_outcome_mape(rows),
        blended_mape: blended_mape(rows),
        warnings: warnings(degraded, truncated, total, rows.length)
      },
      rows: rows
    }
  end

  # Map a HouseAccount-schema CSV row to the model's normalized request shape.
  # estimate_lo/estimate_hi are the baseline's range -> original_estimate_lo/hi.
  def to_input(row, index)
    {
      job_id: presence(row["job_id"]) || "row-#{index + 1}",
      service_category: row["service_category"],
      service_subtype: presence(row["service_subtype"]),
      zip_code: row["zip_code"].to_s,
      booking_month: presence(row["booking_month"]),
      job_description: row["job_description"],
      deadline: presence(row["deadline"]),
      original_estimate: num(row["original_estimate"]),
      original_estimate_lo: num(row["estimate_lo"]),
      original_estimate_hi: num(row["estimate_hi"])
    }
  end

  def build_row(raw, input, prediction)
    actual = num(raw["final_price"])
    midpoint = prediction && prediction["estimate_midpoint"]
    {
      job_id: input[:job_id],
      service_category: input[:service_category],
      zip_code: input[:zip_code],
      job_description: input[:job_description],
      baseline: input[:original_estimate],
      estimate_lo: prediction && prediction["estimate_lo"],
      estimate_midpoint: midpoint,
      estimate_hi: prediction && prediction["estimate_hi"],
      confidence: prediction && prediction["confidence"],
      actual: actual,
      pct_error: (actual && actual.positive? && midpoint ? (midpoint - actual).abs / actual : nil)
    }
  end

  # Real outcomes only: rows that carry an actual final_price.
  def real_outcome_mape(rows)
    pairs = rows.filter_map do |r|
      [r[:estimate_midpoint], r[:actual]] if r[:actual]&.positive? && r[:estimate_midpoint]
    end
    mape_block(pairs, REAL_TARGET)
  end

  # Blended: target is final_price when present, else the AI baseline (original_estimate).
  def blended_mape(rows)
    pairs = rows.filter_map do |r|
      target = r[:actual]&.positive? ? r[:actual] : r[:baseline]
      [r[:estimate_midpoint], target] if target&.positive? && r[:estimate_midpoint]
    end
    mape_block(pairs, BLENDED_TARGET)
  end

  def mape_block(pairs, target)
    return nil if pairs.empty?
    value = pairs.sum { |pred, actual| (pred - actual).abs / actual } / pairs.length
    { value: value, target: target, beats: value < target, n: pairs.length }
  end

  def warnings(degraded, truncated, total, scored)
    w = []
    w << "No original_estimate found — the model refines an AI baseline, so results are degraded without it." if degraded
    w << "Showing the first #{scored} of #{total} rows (row cap)." if truncated
    w
  end

  def num(value)
    s = value.to_s.strip
    return nil if s.empty?
    Float(s)
  rescue ArgumentError
    nil
  end

  def presence(value)
    s = value.to_s.strip
    s.empty? ? nil : s
  end
end
