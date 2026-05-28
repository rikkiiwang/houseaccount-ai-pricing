threads_count = ENV.fetch("RAILS_MAX_THREADS", 5)
threads threads_count, threads_count
preload_app!
workers ENV.fetch("WEB_CONCURRENCY", 2)
plugin :tmp_restart
