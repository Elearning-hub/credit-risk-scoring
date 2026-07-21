"""
Tests for the credit scoring engine.
"""
import pytest
import uuid
from datetime import datetime, timezone
from src.data.schemas import (
    CustomerFeatures,
    LoanApplication,
    LoanProduct,
    CreditDecisionType,
)
from src.scoring.engine import CreditScoringEngine


@pytest.fixture(scope="module")
def engine():
    """Load scoring engine once for all tests in this module."""
    return CreditScoringEngine()


def _good_customer(customer_id: str = "CUST-GOOD") -> CustomerFeatures:
    return CustomerFeatures(
        customer_id=customer_id,
        debt_to_income_ratio=0.3,
        income_to_outflow_ratio=1.4,
        avg_balance_proxy_ngn=80000,
        platform_tenure_score=0.8,
        transaction_frequency_score=0.6,
        default_rate=0.0,
        repayment_score=1.0,
        income_stability_score=0.9,
        age=35,
        years_employed=8.0,
        monthly_income_ngn=250000,
        airtime_consistency_score=0.9,
        app_sessions_per_week=8.0,
        income_verified=1,
        device_consistency=1,
        employment_type_encoded=0,
        months_on_platform=24,
    )


def _bad_customer(customer_id: str = "CUST-BAD") -> CustomerFeatures:
    return CustomerFeatures(
        customer_id=customer_id,
        debt_to_income_ratio=2.5,
        income_to_outflow_ratio=0.8,
        avg_balance_proxy_ngn=-10000,
        platform_tenure_score=0.1,
        transaction_frequency_score=0.2,
        default_rate=0.5,
        repayment_score=0.2,
        income_stability_score=0.2,
        age=24,
        years_employed=0.5,
        monthly_income_ngn=60000,
        airtime_consistency_score=0.2,
        app_sessions_per_week=1.0,
        income_verified=0,
        device_consistency=0,
        employment_type_encoded=3,
        months_on_platform=1,
    )


def _application(
    customer_id: str,
    product: LoanProduct = LoanProduct.PERSONAL_LOAN,
    amount: float = 200000,
) -> LoanApplication:
    return LoanApplication(
        application_id=str(uuid.uuid4()),
        customer_id=customer_id,
        product=product,
        requested_amount_ngn=amount,
        requested_tenor_days=90,
        applied_at=datetime.now(timezone.utc),
    )


def test_engine_loads_three_models(engine):
    assert len(engine.models) == 3


def test_good_customer_approved(engine):
    customer = _good_customer()
    app = _application(customer.customer_id)
    decision = engine.score(app, customer)
    assert decision.decision == CreditDecisionType.APPROVE
    assert decision.credit_score > 0.65
    assert decision.approved_amount_ngn is not None
    assert decision.approved_amount_ngn > 0


def test_bad_customer_declined(engine):
    customer = _bad_customer()
    app = _application(customer.customer_id)
    decision = engine.score(app, customer)
    assert decision.decision == CreditDecisionType.DECLINED
    assert decision.credit_score < 0.45
    assert decision.approved_amount_ngn is None
    assert len(decision.decline_reasons) > 0


def test_approved_amount_never_exceeds_requested(engine):
    customer = _good_customer()
    requested = 100000.0
    app = _application(customer.customer_id, amount=requested)
    decision = engine.score(app, customer)
    if decision.approved_amount_ngn is not None:
        assert decision.approved_amount_ngn <= requested


def test_shap_explanation_returned(engine):
    customer = _good_customer()
    app = _application(customer.customer_id)
    decision = engine.score(app, customer)
    assert len(decision.shap_explanation) > 0
    assert len(decision.top_positive_factors) > 0
    assert len(decision.top_negative_factors) > 0


def test_all_three_products_score(engine):
    customer = _good_customer()
    for product in LoanProduct:
        amounts = {
            LoanProduct.PERSONAL_LOAN: 200000,
            LoanProduct.BNPL: 50000,
            LoanProduct.SME_WORKING_CAPITAL: 1000000,
        }
        app = _application(
            customer.customer_id,
            product=product,
            amount=amounts[product],
        )
        decision = engine.score(app, customer)
        assert decision.decision in list(CreditDecisionType)
        assert 0.0 <= decision.credit_score <= 1.0


def test_credit_score_between_zero_and_one(engine):
    for customer in [_good_customer(), _bad_customer()]:
        app = _application(customer.customer_id)
        decision = engine.score(app, customer)
        assert 0.0 <= decision.credit_score <= 1.0