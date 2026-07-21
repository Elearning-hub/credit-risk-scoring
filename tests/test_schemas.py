"""
Tests for data schemas.
"""
import pytest
from datetime import datetime, timezone
from pydantic import ValidationError
from src.data.schemas import (
    RawCustomer,
    CustomerFeatures,
    LoanApplication,
    LoanProduct,
    EmploymentType,
    CreditDecisionType,
)


def test_raw_customer_valid():
    customer = RawCustomer(
        customer_id="TEST-001",
        created_at=datetime.now(timezone.utc),
        age=30,
        state="Lagos",
        employment_type=EmploymentType.SALARIED,
        monthly_income_ngn=250000.0,
    )
    assert customer.customer_id == "TEST-001"
    assert customer.age == 30
    # assert customer.is_international is False


def test_raw_customer_invalid_age_too_young():
    with pytest.raises(ValidationError):
        RawCustomer(
            customer_id="TEST-002",
            created_at=datetime.now(timezone.utc),
            age=15,  # must be >= 18
            state="Lagos",
            employment_type=EmploymentType.SALARIED,
            monthly_income_ngn=250000.0,
        )


def test_raw_customer_invalid_income():
    with pytest.raises(ValidationError):
        RawCustomer(
            customer_id="TEST-003",
            created_at=datetime.now(timezone.utc),
            age=30,
            state="Lagos",
            employment_type=EmploymentType.SALARIED,
            monthly_income_ngn=-1000.0,  # must be > 0
        )


def test_loan_product_enum_values():
    assert LoanProduct.PERSONAL_LOAN == "personal_loan"
    assert LoanProduct.BNPL == "bnpl"
    assert LoanProduct.SME_WORKING_CAPITAL == "sme_working_capital"


def test_credit_decision_enum_values():
    assert CreditDecisionType.APPROVE == "approve"
    assert CreditDecisionType.REFER == "refer"
    assert CreditDecisionType.DECLINED == "declined"


def test_customer_features_defaults():
    features = CustomerFeatures(customer_id="TEST-004")
    assert features.debt_to_income_ratio == 0.0
    assert features.repayment_score == 0.0
    assert features.defaulted is None


def test_loan_application_valid():
    app = LoanApplication(
        application_id="APP-001",
        customer_id="CUST-001",
        product=LoanProduct.PERSONAL_LOAN,
        requested_amount_ngn=200000.0,
        requested_tenor_days=90,
        applied_at=datetime.now(timezone.utc),
    )
    assert app.product == LoanProduct.PERSONAL_LOAN
    assert app.requested_amount_ngn == 200000.0