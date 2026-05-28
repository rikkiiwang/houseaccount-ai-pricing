# Set in after_initialize so the autoloaded IdempotencyStore constant resolves
# after Zeitwerk is fully set up (referencing it directly at initialization time
# raises "uninitialized constant" under Rails 7 autoloading).
Rails.application.config.after_initialize do
  Rails.application.config.idempotency_store = IdempotencyStore.new
end
