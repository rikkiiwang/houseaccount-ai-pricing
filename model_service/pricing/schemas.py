"""Pydantic models for the Python service's request/response.

Mirrors a subset of Appendix A; Rails is the canonical contract surface,
this layer accepts a normalized payload from Rails.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    job_id: str
    service_category: str
    service_subtype: str | None = None
    zip_code: str
    job_description: str
    deadline: str | None = None
    booking_month: str | None = None
    original_estimate: float | None = None
    original_estimate_lo: float | None = None
    original_estimate_hi: float | None = None


class PredictResponse(BaseModel):
    job_id: str
    estimate_lo: float
    estimate_hi: float
    estimate_midpoint: float
    confidence: float = Field(ge=0.0, le=1.0)
    model_version: str


class PredictBatchRequest(BaseModel):
    items: list[PredictRequest]


class PredictBatchResponse(BaseModel):
    items: list[PredictResponse]
