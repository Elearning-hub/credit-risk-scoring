# Architecture Document
# Credit Risk Scoring Engine

**Version:** 1.0
**Date:** July 2026

---

## 1. System overview

The credit risk scoring engine follows a **Lambda-lite architecture**:

- **Batch path:** ETL pipeline runs daily, transforms raw customer data
  into engineered features, stores in SQLite
- **Serving path:** FastAPI loads pre-trained models at startup, scores
  applications in real time using pre-computed features

Both paths share the same feature definitions via `src/etl/pipeline.py`
— the same `engineer_features()` function used in batch ETL is used
to generate training data, eliminating training-serving skew.

---

## 2. Component descriptions

### 2.1 Data generator (`src/data/generator.py`)
Generates synthetic Nigerian customer profiles for three segments:
- **Banked (50%):** salaried employees, verified income, strong transaction history
- **Underbanked (35%):** self-employed/traders, airtime + mobile money signals
- **SME (15%):** business owners, revenue-based scoring

### 2.2 ETL pipeline (`src/etl/pipeline.py`)
Batch transformation from raw SQLite → processed SQLite.

**Key engineered features:**

| Feature | Formula | Why |
|---|---|---|
| debt_to_income_ratio | current_debt / monthly_income | Universal credit signal |
| income_to_outflow_ratio | inflow / outflow | Cash flow health |
| repayment_score | 1 - default_rate×0.6 - dpd_factor×0.4 | Repayment track record |
| income_stability_score | airtime_consistency×0.6 + income_verified×0.4 | Unique to African alt-credit |
| platform_tenure_score | months_on_platform / 48 | Trust proxy |

### 2.3 Model training (`src/models/trainer.py`)
One LightGBM model per loan product. Same features, different:
- `scale_pos_weight` (SME defaults are rarer but larger)
- Decision threshold (optimised per product on validation F1)

### 2.4 SHAP explainer (`src/models/explainer.py`)
Uses `shap.TreeExplainer` (fast exact method for tree models).
Saves explainer objects alongside models for reuse at inference time.

### 2.5 Scoring engine (`src/scoring/engine.py`)
Loads all three models + explainers at startup (singleton pattern).
Per request:
1. Extract feature vector in correct order
2. Model inference → P(default)
3. Credit score = 1 - P(default)
4. Route to APPROVE/REFER/DECLINE
5. Calculate credit limit (approvals only)
6. Generate SHAP explanation
7. Generate decline reasons (declines only)

### 2.6 FastAPI (`src/api/app.py`)
Lifespan context manager loads scoring engine once at startup.
All endpoints are synchronous (no async needed — model inference
is CPU-bound, not I/O-bound).

### 2.7 Prometheus + Grafana (`docker-compose.yml`)
Prometheus scrapes `/metrics` every 15 seconds.
Grafana visualises 5 panels:
- Scoring requests/second by product and decision
- p95 scoring latency
- Overall approval rate
- Credit score distribution
- Decisions by product

---

## 3. Key architectural decisions

### Why separate models per product (not one model with a product feature)
Different loan products attract different customer segments with different
risk profiles. A personal loan customer and an SME customer have
fundamentally different feature distributions. A single model would learn
an average that fits neither well.

### Why SQLite (not PostgreSQL)
Single-writer batch ETL + single API server. SQLite is zero-infrastructure
and handles this workload comfortably. Upgrade path: one connection string
change to PostgreSQL when multi-node deployment is needed.

### Why LightGBM (not neural networks)
- Sub-20ms inference without GPU
- Native SHAP support (TreeExplainer — fast and exact)
- Proven on tabular credit data in production
- Regulatory explainability requirement makes neural nets harder to defend

### Why SHAP (not LIME or simple feature importance)
- SHAP values are consistent and locally accurate (LIME is approximate)
- TreeExplainer gives exact SHAP values for tree models in milliseconds
- Additive feature attribution maps directly to "this feature increased
  your default probability by X" — interpretable to non-technical staff

---

## 4. Data flow

src/data/generator.py
→ data/raw/customers.db (10,000 customers, 27 columns)
│
▼ src/etl/pipeline.py
data/processed/features.db (10,000 rows, 19 columns)
│
├──► src/models/trainer.py → models/.pkl + mlflow tracking
│         │
│         ▼ src/models/explainer.py
│    models/_explainer.pkl + shap_plots/*.png
│
└──► src/scoring/engine.py (loads models at API startup)
│
▼ src/api/app.py
POST /score → CreditDecision (JSON)
POST /batch → BatchScoreResponse (JSON)


---

## 5. Deployment

### Local development
```bash
python -m src.api.app          # API on port 8081
docker compose up -d           # Prometheus + Grafana
```

### Production path
1. Add API service to docker-compose.yml
2. Replace SQLite with PostgreSQL
3. Add scheduled ETL via cron or Airflow
4. Add model drift monitoring (PSI on feature distributions)
5. Add automated retraining trigger on drift detection
