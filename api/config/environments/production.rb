Rails.application.configure do
  config.cache_classes = true
  config.eager_load = true
  config.consider_all_requests_local = false
  config.log_level = :info
  config.action_dispatch.show_exceptions = :rescuable
  config.active_support.deprecation = :notify
end
