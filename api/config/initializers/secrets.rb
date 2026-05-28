# Boot-time enforcement: refuse to start without the shared secret.
if ENV["GAUNTLET_PRICING_SECRET"].to_s.empty?
  raise "GAUNTLET_PRICING_SECRET is required but not set."
end
