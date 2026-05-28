"""Environment-driven config."""

from __future__ import annotations

import os
from pathlib import Path


def artifact_dir() -> Path:
    return Path(os.environ.get("PRICING_ARTIFACT_DIR", "/app/artifacts"))


def model_version() -> str:
    return os.environ.get("MODEL_VERSION", "rikki-pricing-v0.1.0")
