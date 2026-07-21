"""
Tests for the ETL pipeline.
"""
import pandas as pd
import pytest
from src.etl.pipeline import engineer_features, select_features


def _sample_df(n: int = 5) -> pd.DataFrame:
    """Create a minimal raw customer DataFrame for testing."""
    return pd.DataFrame({
        "customer_id": [f"CUST-{i:03d}" for i in range(n)],
        "monthly_income_ngn": [200000.0] * n,
        "avg_monthly_inflow_ngn": [220000.0] * n,
        "avg_monthly_outflow_ngn": [150000.0] * n,
        "current_debt_ngn": [100000.0] * n,
        "airtime_consistency_score": [0.8] * n,
        "app_sessions_per_week": [5.0] * n,
        "months_on_platform": [12] * n,
        "previous_loans": [2] * n,
        "previous_defaults": [0] * n,
        "days_past_due_max": [0] * n,
        "age": [30] * n,
        "years_employed": [5.0] * n,
        "total_transaction_count": [100] * n,
        "avg_monthly_mm_send_ngn": [50000.0] * n,
        "avg_monthly_mm_receive_ngn": [60000.0] * n,
        "avg_monthly_airtime_ngn": [2000.0] * n,
        "income_verified": ["True"] * n,
        "device_consistency": ["True"] * n,
        "employment_type": ["SALARIED"] * n,
        "defaulted": [0] * n,
        "segment": ["banked"] * n,
    })


def test_engineer_features_creates_derived_columns():
    df = _sample_df()
    result = engineer_features(df)
    assert "debt_to_income_ratio" in result.columns
    assert "income_to_outflow_ratio" in result.columns
    assert "repayment_score" in result.columns
    assert "income_stability_score" in result.columns


def test_debt_to_income_ratio_correct():
    df = _sample_df()
    result = engineer_features(df)
    assert abs(result["debt_to_income_ratio"].iloc[0] - 0.5) < 0.01


def test_income_to_outflow_ratio_correct():
    df = _sample_df()
    result = engineer_features(df)
    assert result["income_to_outflow_ratio"].iloc[0] > 1.0


def test_repayment_score_perfect_for_no_defaults():
    df = _sample_df()
    result = engineer_features(df)
    assert result["repayment_score"].iloc[0] > 0.8


def test_select_features_returns_correct_columns():
    df = _sample_df()
    engineered = engineer_features(df)
    features = select_features(engineered)
    assert "customer_id" in features.columns
    assert "debt_to_income_ratio" in features.columns
    assert "defaulted" in features.columns

    assert "state" not in features.columns
    assert "employment_sector" not in features.columns


def test_no_nan_in_features():
    df = _sample_df()
    engineered = engineer_features(df)
    features = select_features(engineered)
    numeric_cols = features.select_dtypes(include="number").columns
    assert not features[numeric_cols].isna().any().any()