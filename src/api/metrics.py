"""
Prometheus metrics for the credit risk scoring API.

Exposes metrics at /metrics endpoint for Prometheus to scrape.
Grafana connects to Prometheus and visualises these as dashboards.

Metrics tracked:
  - scoring_requests_total: counter by product and decision
  - scoring_latency_seconds: histogram of per-request latency
  - batch_size: histogram of batch request sizes
  - model_credit_score: histogram of credit scores issued
"""
from prometheus_client import Counter, Histogram, make_asgi_app

# --- Counters ---
SCORING_REQUESTS = Counter(
    "credit_scoring_requests_total",
    "Total scoring requests",
    ["product", "decision"],  # labels
)

# --- Histograms ---
SCORING_LATENCY = Histogram(
    "credit_scoring_latency_seconds",
    "Time to score one application",
    ["product"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)

BATCH_SIZE = Histogram(
    "credit_scoring_batch_size",
    "Number of applications per batch request",
    buckets=[1, 5, 10, 25, 50, 100, 250, 500, 1000],
)

CREDIT_SCORE = Histogram(
    "credit_scoring_score_distribution",
    "Distribution of credit scores issued",
    ["product"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

# ASGI app that serves /metrics endpoint
metrics_app = make_asgi_app()