# Credit Risk Scoring Engine

A production-grade credit risk scoring system for Nigerian fintech lending.
Scores customers across three loan products using alternative data,
LightGBM models, and SHAP explainability — with a FastAPI serving layer,
Prometheus metrics, and Grafana dashboards.

> **Context:** Project 4 of a Nigerian fintech engineering curriculum.
> Builds on Project 3 (fraud detection) — reuses the same feature
> engineering and MLflow patterns, adds batch ETL and explainability.

---

## What this does

Every loan application is:

1. **ETL processed** — raw customer data (transaction history, airtime
   patterns, mobile money behaviour) is transformed into 17 engineered
   credit features
2. **Scored** by a product-specific LightGBM model (one per loan product)
3. **Routed** to APPROVE, REFER for manual underwriting, or DECLINE
4. **Explained** via SHAP — which features drove the decision and why
5. **Monitored** via Prometheus + Grafana dashboards

**Performance:** 18ms median scoring latency, 0% error rate under load.

---

## Nigerian fintech context

- **Three loan products:** Personal loans (Carbon/FairMoney style),
  BNPL (CredPal style), SME working capital (Moniepoint style)
- **Alternative data:** airtime consistency, mobile money patterns,
  platform tenure — primary signals for unbanked/underbanked customers
- **CBN compliance:** maximum loan limits enforced (₦5M personal,
  ₦50M SME), interest rate caps (30% p.a.)
- **NDPA 2023:** all customer identifiers are hashed before processing
- **SHAP explainability:** every decline includes human-readable reasons
  (CBN consumer protection requirement)

---

## Architecture

Raw customer data (SQLite)
│
▼ ETL pipeline (pandas feature engineering)
Processed features (SQLite)
│
    ▼ LightGBM models (one per product)
Credit score (0.0 – 1.0)
│
   ├──► APPROVE → credit limit calculation → SHAP explanation
├──► REFER   → manual underwriting queue → SHAP explanation
└──► DECLINE → decline reasons → SHAP explanation
│
      ▼
FastAPI serving layer
      ├── POST /score  (real-time, single customer)
├── POST /batch  (up to 1,000 customers)
├── GET  /health
├── GET  /products
└── GET  /metrics (Prometheus scrape endpoint)
     │
▼
Prometheus → Grafana dashboards


---

## Project structure

credit-risk-scoring/
├── config/
│   ├── settings.py          # CBN limits, thresholds, API config
│   ├── products.yaml        # Loan product definitions
│   └── prometheus.yml       # Prometheus scrape config
├── src/
│   ├── data/
│   │   ├── schemas.py       # Pydantic models (RawCustomer, CustomerFeatures etc.)
│   │   └── generator.py     # Synthetic customer data generator
│   ├── etl/
│   │   └── pipeline.py      # Raw → engineered features ETL
│   ├── models/
│   │   ├── trainer.py       # LightGBM training + MLflow tracking
│   │   └── explainer.py     # SHAP explainability
│   ├── scoring/
│   │   └── engine.py        # Credit scoring + decision routing
│   └── api/
│       ├── app.py           # FastAPI application
│       ├── schemas.py       # API request/response schemas
│       └── metrics.py       # Prometheus metrics definitions
├── models/                  # Trained model artifacts
│   ├── features_names.json
│   ├── *_threshold.json     # Optimal decision thresholds per product
├── tests/
│   ├── test_schemas.py
│   ├── test_etl.py
│   ├── test_scoring.py
│   └── locustfile.py
├── docker-compose.yml       # Prometheus + Grafana
└── docs/
├── README.md
├── PRD.md
├── PID.md
└── architecture.md


---

## Setup

```bash
git clone git@github.com:Evans-colon/credit-risk-scoring.git
cd credit-risk-scoring
python -m venv venv
source venv/bin/activate
pip install lightgbm scikit-learn pandas mlflow shap \
    fastapi "uvicorn[standard]" pydantic prometheus-client \
    pyyaml python-dotenv joblib locust
```

---

## Running the pipeline

**1. Generate data and train models (once):**
```bash
python -m src.data.generator        # generates 10,000 customers
python -m src.etl.pipeline          # engineers features
python -m src.models.trainer        # trains 3 LightGBM models
python -m src.models.explainer      # computes SHAP explainers
```

**2. Start the API:**
```bash
python -m src.api.app
```

**3. Start monitoring infrastructure:**
```bash
docker compose up -d prometheus grafana
```

**4. Open dashboards:**
- API docs: http://localhost:8081/docs
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (admin/admin)

---

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Service health check |
| GET | /products | Available loan products + thresholds |
| POST | /score | Score single loan application |
| POST | /batch | Score up to 1,000 applications |
| GET | /metrics | Prometheus metrics |

---

## Model performance

| Metric | Value |
|---|---|
| ROC-AUC | 0.826 |
| F1 Score | 0.631 |
| Precision | 0.548 |
| Recall | 0.745 |
| Decision threshold | 0.51 |
| Median scoring latency | 18ms |

---

## Running tests

```bash
python -m pytest tests/ -v
```

18 tests covering schemas, ETL pipeline, and scoring engine.

---

## Load testing

```bash
locust -f tests/locustfile.py --host=http://localhost:8081 \
  --users 20 --spawn-rate 5 --run-time 60s --headless
```