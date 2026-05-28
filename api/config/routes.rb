Rails.application.routes.draw do
  post "/.netlify/functions/pricing-estimate",
       to: "pricing#estimate",
       as: :pricing_estimate

  match "/.netlify/functions/pricing-estimate",
        to: "pricing#method_not_allowed",
        via: %i[get put patch delete head options]

  get "/health", to: ->(_env) { [200, { "Content-Type" => "application/json" }, ['{"status":"ok"}']] }
end
