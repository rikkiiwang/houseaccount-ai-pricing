class BearerAuth
  BEARER_PREFIX = "Bearer "

  def self.validate(header)
    return false unless header.is_a?(String) && header.start_with?(BEARER_PREFIX)

    presented = header.sub(BEARER_PREFIX, "")
    expected = ENV.fetch("GAUNTLET_PRICING_SECRET")
    return false if presented.bytesize != expected.bytesize

    ActiveSupport::SecurityUtils.secure_compare(presented, expected)
  end
end
