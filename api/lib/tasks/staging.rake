require "json"

namespace :staging do
  desc "Price a booking and post the estimate to the HouseAccount staging endpoint. " \
       "Usage: rails 'staging:submit[path/to/booking.json]'"
  task :submit, [:payload_path] => :environment do |_t, args|
    raise "Provide a JSON payload path: rails 'staging:submit[booking.json]'" unless args[:payload_path]

    request_payload = JSON.parse(File.read(args[:payload_path]))
    estimate = ModelClient.new.predict(request_payload)
    booking = StagingSubmission.to_booking(request_payload, estimate)
    result = StagingClient.new.create_booking(booking)

    puts JSON.pretty_generate({ "estimate" => estimate, "booking_sent" => booking, "staging_response" => result })
  end
end
