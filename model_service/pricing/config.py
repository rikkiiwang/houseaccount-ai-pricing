"""Environment-driven config."""

from __future__ import annotations

import os
from pathlib import Path


def artifact_dir() -> Path:
    return Path(os.environ.get("PRICING_ARTIFACT_DIR", "/app/artifacts"))


def model_version() -> str:
    return os.environ.get("MODEL_VERSION", "rikki-pricing-v0.1.0")


def anthropic_api_key() -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    return key or None


def scope_model() -> str:
    return os.environ.get("SCOPE_MODEL", "claude-haiku-4-5-20251001")


def rag_model() -> str:
    return os.environ.get("RAG_MODEL", "claude-haiku-4-5-20251001")


def scope_cache_path() -> Path:
    return Path(os.environ.get("SCOPE_CACHE_PATH", "../data/external/scope_extractions.json"))
