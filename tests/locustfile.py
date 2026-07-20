"""
Load test for the credit risk scoring API.

Tests three scenarios:
  1. Single scoring requests (most common)
  2. Batch scoring requests (10 customers per batch)
  3. Health checks

Run: locust -f tests/locustfile.py --host=http://localhost:8081
"""
import random
from locust import HttpUser, between, task


def _customer(score_type: str = "good") -> dict:
    """Generate a test customer profile."""
    if score_type == "good":
        return {
            "customer_id": f"CUST-{random.randint(1, 9999):04d}",
            "debt_to_income_ratio": round(random.uniform(0.1, 0.5), 2),
            "income_to_outflow_ratio": round(random.uniform(1.2, 2.0), 2),
            "avg_balance_proxy_ngn": round(random.uniform(50000, 200000), 2),
            "platform_tenure_score": round(random.uniform(0.5, 1.0), 2),
            "transaction_frequency_score": round(random.uniform(0.4, 0.9), 2),
            "default_rate": 0.0,
            "repayment_score": round(random.uniform(0.8, 1.0), 2),
            "income_stability_score": round(random.uniform(0.7, 1.0), 2),
            "age": random.randint(28, 50),
            "years_employed": round(random.uniform(3, 15), 1),
            "monthly_income_ngn": round(random.uniform(150000, 500000), 2),
            "airtime_consistency_score": round(random.uniform(0.7, 1.0), 2),
            "app_sessions_per_week": round(random.uniform(5, 15), 1),
            "income_verified": 1,
            "device_consistency": 1,
            "employment_type_encoded": 0,
            "months_on_platform": random.randint(12, 48),
        }
    else:
        return {
            "customer_id": f"CUST-{random.randint(1, 9999):04d}",
            "debt_to_income_ratio": round(random.uniform(1.5, 3.0), 2),
            "income_to_outflow_ratio": round(random.uniform(0.6, 0.9), 2),
            "avg_balance_proxy_ngn": round(random.uniform(-20000, 20000), 2),
            "platform_tenure_score": round(random.uniform(0.0, 0.3), 2),
            "transaction_frequency_score": round(random.uniform(0.1, 0.3), 2),
            "default_rate": round(random.uniform(0.3, 1.0), 2),
            "repayment_score": round(random.uniform(0.0, 0.4), 2),
            "income_stability_score": round(random.uniform(0.0, 0.3), 2),
            "age": random.randint(20, 30),
            "years_employed": round(random.uniform(0.0, 2.0), 1),
            "monthly_income_ngn": round(random.uniform(30000, 80000), 2),
            "airtime_consistency_score": round(random.uniform(0.0, 0.3), 2),
            "app_sessions_per_week": round(random.uniform(0.5, 2.0), 1),
            "income_verified": 0,
            "device_consistency": 0,
            "employment_type_encoded": random.randint(1, 4),
            "months_on_platform": random.randint(1, 6),
        }


def _application(customer_id: str, product: str, amount: float) -> dict:
    """Generate a test loan application."""
    import uuid
    return {
        "application_id": str(uuid.uuid4()),
        "customer_id": customer_id,
        "product": product,
        "requested_amount_ngn": amount,
        "requested_tenor_days": random.choice([30, 60, 90]),
        "applied_at": "2026-07-20T10:00:00Z",
    }


PRODUCTS = ["personal_loan", "bnpl", "sme_working_capital"]
AMOUNTS = {
    "personal_loan": (10000, 500000),
    "bnpl": (5000, 100000),
    "sme_working_capital": (500000, 5000000),
}


class CreditScoringUser(HttpUser):
    wait_time = between(0.1, 1.0)

    @task(6)
    def score_good_customer(self):
        """Score a low-risk customer — most common case."""
        product = random.choice(PRODUCTS)
        amount_range = AMOUNTS[product]
        amount = round(random.uniform(*amount_range), 2)
        customer = _customer("good")

        self.client.post("/score", json={
            "application": _application(customer["customer_id"], product, amount),
            "customer": customer,
        })

    @task(3)
    def score_risky_customer(self):
        """Score a high-risk customer."""
        product = random.choice(PRODUCTS)
        amount_range = AMOUNTS[product]
        amount = round(random.uniform(*amount_range), 2)
        customer = _customer("bad")

        self.client.post("/score", json={
            "application": _application(customer["customer_id"], product, amount),
            "customer": customer,
        })

    @task(2)
    def batch_score(self):
        """Batch score 10 customers."""
        applications = []
        for _ in range(10):
            score_type = random.choice(["good", "bad"])
            product = random.choice(PRODUCTS)
            amount_range = AMOUNTS[product]
            amount = round(random.uniform(*amount_range), 2)
            customer = _customer(score_type)
            app = _application(customer["customer_id"], product, amount)
            applications.append({
                "application": app,
                "customer": customer,
            })

            # Catch response errors explicitly
            with self.client.post(
                    "/batch",
                    json={"applications": applications},
                    catch_response=True
            ) as response:
                if response.status_code == 500:
                    response.failure(f"Batch failed: {response.text[:200]}")
                else:
                    response.success()

    @task(1)
    def health_check(self):
        self.client.get("/health")