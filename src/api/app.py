"""
Credit risk scoring API.

Endpoints:
  POST /score        — real-time single customer scoring
  POST /batch        — batch scoring (up to 1,000 customers)
  GET  /health       — service health check
  GET  /products     — available loan products and thresholds
  GET  /explain/{id} — SHAP explanation for a recent decision

Run: python -m src.api.app
"""
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi.responses import Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from config.settings import API_HOST, API_PORT
from src.api.schemas import (
    BatchScoreRequest,
    BatchScoreResponse,
    HealthResponse,
    ScoreRequest,
    ScoreResponse,
)

from src.api.metrics import (
    BATCH_SIZE,
    CREDIT_SCORE,
    SCORING_LATENCY,
    SCORING_REQUESTS,
    metrics_app,
)
from src.data.schemas import CreditDecisionType
from src.scoring.engine import CreditScoringEngine

_engine: CreditScoringEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    try:
        _engine = CreditScoringEngine()
    except Exception as e:
        print(f"Failed to load scoring engine: {e}")
    yield


app = FastAPI(
    title="Credit Risk Scoring API",
    description="Nigerian fintech credit scoring engine — personal loans, BNPL, SME working capital",
    version="1.0.0",
    lifespan=lifespan,
)



@app.get("/metrics")
def metrics():
    """Prometheus metrics endpoint."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        models_loaded=_engine is not None,
        products=["PERSONAL_LOAN", "BNPL", "SME_WORKING_CAPITAL"],
    )


@app.get("/products")
def get_products():
    """Return available loan products with their thresholds and limits."""
    import yaml
    with open("config/products.yaml") as f:
        products = yaml.safe_load(f)
    return products


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest):
    if _engine is None:
        raise HTTPException(status_code=503, detail="Scoring engine not loaded")

    t0 = time.monotonic()
    decision = _engine.score(request.application, request.customer)
    latency = time.monotonic() - t0

    # Record metrics
    SCORING_REQUESTS.labels(
        product=request.application.product.value,
        decision=decision.decision.value,
    ).inc()
    SCORING_LATENCY.labels(
        product=request.application.product.value,
    ).observe(latency)
    CREDIT_SCORE.labels(
        product=request.application.product.value,
    ).observe(decision.credit_score)

    return ScoreResponse(
        decision=decision,
        scoring_latency_ms=round(latency * 1000, 2),
    )


@app.post("/batch", response_model=BatchScoreResponse)
def batch_score(request: BatchScoreRequest):
    if _engine is None:
        raise HTTPException(status_code=503, detail="Scoring engine not loaded")

    BATCH_SIZE.observe(len(request.applications))
    t0 = time.monotonic()
    results = []
    counts = {
        CreditDecisionType.APPROVE: 0,
        CreditDecisionType.REFER: 0,
        CreditDecisionType.DECLINED: 0,
    }

    for req in request.applications:
        t1 = time.monotonic()
        decision = _engine.score(req.application, req.customer)
        latency = time.monotonic() - t1

        SCORING_REQUESTS.labels(
            product=req.application.product.value,
            decision=decision.decision.value,
        ).inc()
        SCORING_LATENCY.labels(
            product=req.application.product.value,
        ).observe(latency)
        CREDIT_SCORE.labels(
            product=req.application.product.value,
        ).observe(decision.credit_score)

        results.append(ScoreResponse(
            decision=decision,
            scoring_latency_ms=round(latency * 1000, 2),
        ))
        counts[decision.decision] += 1

    total_latency = round((time.monotonic() - t0) * 1000, 2)

    return BatchScoreResponse(
        results=results,
        total=len(results),
        approved=counts[CreditDecisionType.APPROVE],
        referred=counts[CreditDecisionType.REFER],
        declined=counts[CreditDecisionType.DECLINED],
        total_latency_ms=total_latency,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=int(API_PORT))