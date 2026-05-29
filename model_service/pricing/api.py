"""FastAPI app exposing /health and /predict to the Rails service."""

from __future__ import annotations

from fastapi import FastAPI

from pricing.config import artifact_dir, model_version
from pricing.inference import InferenceEngine
from pricing.schemas import (
    PredictBatchRequest,
    PredictBatchResponse,
    PredictRequest,
    PredictResponse,
)

app = FastAPI(title="HouseAccount Pricing Model Service", version="0.1.0")

_engine: InferenceEngine | None = None


def _get_engine() -> InferenceEngine:
    global _engine
    if _engine is None:
        _engine = InferenceEngine.load(artifact_dir(), model_version=model_version())
    return _engine


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    return _get_engine().predict(req)


@app.post("/predict_batch", response_model=PredictBatchResponse)
def predict_batch(req: PredictBatchRequest) -> PredictBatchResponse:
    return PredictBatchResponse(items=_get_engine().predict_batch(req.items))
