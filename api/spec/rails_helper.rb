require "spec_helper"
ENV["GAUNTLET_PRICING_SECRET"] ||= "test-secret-please-replace"
ENV["MODEL_VERSION"] ||= "rikki-pricing-test-v1"
ENV["MODEL_SERVICE_URL"] ||= "http://model.test:8001"

require File.expand_path("../config/environment", __dir__)

require "rspec/rails"
require "webmock/rspec"

WebMock.disable_net_connect!(allow_localhost: false)

RSpec.configure do |config|
  config.fixture_paths = [Rails.root.join("spec/fixtures").to_s]
  config.infer_spec_type_from_file_location!
  config.filter_rails_from_backtrace!
end
