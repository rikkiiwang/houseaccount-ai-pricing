class IdempotencyStore
  DEFAULT_TTL = 24 * 60 * 60  # 24 hours

  def initialize(ttl_seconds: DEFAULT_TTL)
    @ttl = ttl_seconds
    @store = {}
    @mutex = Mutex.new
  end

  def put(job_id, value)
    @mutex.synchronize do
      @store[job_id] = [value, monotonic_now + @ttl]
    end
  end

  def get(job_id)
    @mutex.synchronize do
      entry = @store[job_id]
      return nil unless entry

      value, expires_at = entry
      if expires_at <= monotonic_now
        @store.delete(job_id)
        nil
      else
        value
      end
    end
  end

  private

  def monotonic_now
    Process.clock_gettime(Process::CLOCK_MONOTONIC)
  end
end
