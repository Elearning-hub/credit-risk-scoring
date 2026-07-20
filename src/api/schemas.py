"""
API request and response schemas.
Separate from the internal data schemas in src/data/schemas.py —
these define what the API accepts and returns, not the internal
pipeline data structures.
"""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field
from src.data.schemas import (
    CreditDecisionType,
    LoanProduct,
    CustomerFeatures,
    LoanApplication,
    CreditDecision,
)


class ScoreRequest(BaseModel):
    """Single customer scoring request."""
    application: LoanApplication
    customer: CustomerFeatures


class ScoreResponse(BaseModel):
    """Single customer scoring response."""
    decision: CreditDecision
    scoring_latency_ms: float


class BatchScoreRequest(BaseModel):
    """Batch scoring request — up to 1,000 customers."""
    applications: list[ScoreRequest] = Field(..., max_length=1000)


class BatchScoreResponse(BaseModel):
    """Batch scoring response."""
    results: list[ScoreResponse]
    total: int
    approved: int
    referred: int
    declined: int
    total_latency_ms: float


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    status: str
    models_loaded: bool
    products: list[str]

