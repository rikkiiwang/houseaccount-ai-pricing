FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps for lightgbm
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 build-essential \
 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml Makefile ./
COPY pricing ./pricing
RUN pip install -e ".[dev]"

# Bake the trained artifacts into the image for Fly (no volume there).
# Precondition (see DEPLOYMENT.md): run `make train` before `docker build`/`fly deploy`,
# since artifacts/ is gitignored and must exist in the build context. Locally,
# docker-compose still mounts ./model_service/artifacts over this for live iteration.
COPY artifacts ./artifacts
ENV PRICING_ARTIFACT_DIR=/app/artifacts \
    MODEL_VERSION=rikki-pricing-v0.1.0

EXPOSE 8001

# Bind 0.0.0.0 (IPv4): the Fly proxy reaches this app over IPv4 localhost for its
# tcp health check, and consumers reach it through the proxy via .flycast (see
# api/fly.toml MODEL_SERVICE_URL). Note: .internal would NOT work here — Fly private
# DNS is IPv6-only and uvicorn binds :: as v6-only, which breaks the IPv4 health check;
# .flycast routes through the proxy and sidesteps the whole IPv4/IPv6 mismatch.
CMD ["uvicorn", "pricing.api:app", "--host", "0.0.0.0", "--port", "8001"]
