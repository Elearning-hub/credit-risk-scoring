# Product Requirements Document (PRD)
# Credit Risk Scoring Engine

**Version:** 1.0
**Status:** Complete
**Author:** Evans (Data/AI Engineer)
**Date:** July 2026

---

## 1. Problem statement

Nigerian fintechs face a fundamental tension in lending: the customers
most in need of credit (unbanked, underbanked, informal sector workers)
are exactly those with no formal credit bureau history. Traditional
credit scoring systems (bureau-based) exclude 60-70% of Nigerian adults.

At the same time, lending without any scoring leads to unsustainable
default rates. Carbon, FairMoney, and Branch have shown that alternative
data (mobile money patterns, airtime consistency, platform behaviour) can
predict creditworthiness without requiring a credit bureau history — but
building a production scoring system requires both data engineering
(ETL pipelines, feature stores) and AI engineering (model training,
explainability, real-time serving).

---

## 2. Objectives

1. Build a batch ETL pipeline that transforms raw alternative data into
   credit features
2. Train product-specific models for three loan types (personal, BNPL, SME)
3. Implement SHAP explainability for every credit decision
4. Serve decisions in real time via a FastAPI endpoint
5. Monitor model performance via Prometheus + Grafana

---

## 3. Loan products

| Product | Target segment | Amount range | Tenor |
|---|---|---|---|
| Personal loan | Salaried + self-employed | ₦10K – ₦500K | 30-180 days |
| BNPL | All segments | ₦5K – ₦100K | 14-90 days |
| SME working capital | Business owners | ₦500K – ₦10M | 30-365 days |

---

## 4. Functional requirements

**FR-1: ETL pipeline**
- MUST process raw customer data daily
- MUST engineer at least 15 credit features from alternative data
- MUST handle missing values without crashing

**FR-2: Model scoring**
- MUST produce a credit score ∈ [0.0, 1.0] per application
- MUST route to APPROVE / REFER / DECLINE per product thresholds
- MUST calculate approved credit limit for approvals

**FR-3: Explainability (CBN requirement)**
- MUST return SHAP-based explanation for every decision
- MUST return human-readable decline reasons for declines
- MUST identify top positive and negative factors per customer

**FR-4: API serving**
- MUST score single applications in real time (< 100ms P95)
- MUST support batch scoring (up to 1,000 applications per call)
- MUST expose Prometheus metrics for operational monitoring

**FR-5: CBN compliance**
- MUST enforce maximum loan limits per product
- MUST enforce maximum interest rate (30% p.a.)
- MUST store decision audit trail

---

## 5. Non-functional requirements

| Requirement | Target | Achieved |
|---|---|---|
| Single scoring latency P95 | < 100ms | 68ms |
| Batch throughput | ≥ 100 customers/sec | 470/sec |
| Model ROC-AUC | ≥ 0.80 | 0.826 |
| Test coverage | ≥ 15 tests | 18 tests |
| Uptime | 99.9% | Monitored via Prometheus |

---

## 6. Out of scope (v1.0)

- Real-time credit bureau integration (BVN, CRC, FirstCentral)
- Loan disbursement and repayment tracking
- Customer-facing mobile app integration
- Multi-model ensemble (single model per product for now)
- Automated model retraining (manual trigger on drift detection)

---

## 7. Success metrics

| Metric | Target |
|---|---|
| Model F1 on test data | ≥ 0.60 |
| False positive rate | ≤ 40% of declines |
| Scoring latency P95 | < 100ms |
| Explainability coverage | 100% of decisions |
| CBN threshold compliance | 100% |