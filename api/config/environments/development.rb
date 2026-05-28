Rails.application.configure do
  config.cache_classes = false
  config.eager_load = false
  config.consider_all_requests_local = true
  config.active_record.migration_error = :page_load
  config.active_support.deprecation = :log
  config.action_dispatch.show_exceptions = :rescuable
  config.hosts.clear
end
