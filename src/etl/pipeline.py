import sqlite3
from pathlib import Path

import pandas as pd

from config.settings import RAW_DB_PATH, PROCESSED_DB_PATH

EMPLOYMENT_TYPE_MAP = {
    "EmploymentType.SALARIED": 0,
    "SALARIED": 0,
    "EmploymentType.SELF_EMPLOYED": 1,
    "SELF_EMPLOYED": 1,
    "EmploymentType.BUSINESS_OWNER": 2,
    "BUSINESS_OWNER": 2,
    "EmploymentType.STUDENT": 3,
    "STUDENT": 3,
    "EmploymentType.UNEMPLOYED": 4,
    "UNEMPLOYED": 4,
}


def load_raw(db_path: str = RAW_DB_PATH) -> pd.DataFrame:
    """"
    Load raw data from SQLite into the DataFrame
    """

    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql("SELECT * FROM customers", conn)
        print(f"loaded {len(df):,} customers from {db_path}")
        return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw customer field into model ready features
    """
    numeric_cols = [
        "monthly_income_ngn", "avg_monthly_inflow_ngn", "avg_monthly_outflow_ngn",
        "current_debt_ngn", "airtime_consistency_score", "app_sessions_per_week",
        "months_on_platform", "previous_loans", "previous_defaults", "days_past_due_max",
        "age", "years_employed",  "total_transaction_count", "avg_monthly_mm_send_ngn", "avg_monthly_mm_receive_ngn",
         "avg_monthly_airtime_ngn",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    #how much of monthly income is committed to existing debt
    df["debt_to_income_ratio"] = (
        df["current_debt_ngn"] / df["monthly_income_ngn"].clip(lower=1)
    ).clip(upper=5.0)

    #estimated monthly surplus
    df["avg_balance_proxy_ngn"] = (
        df["avg_monthly_inflow_ngn"] - df["avg_monthly_outflow_ngn"]
    ).clip(lower=0)

    # Cash flow health: inflow vs outflow ratio
    # > 1.0 means more coming in than going out (positive signal)
    df["income_to_outflow_ratio"] = (
            df["avg_monthly_inflow_ngn"] / df["avg_monthly_outflow_ngn"].clip(lower=1)
    ).clip(upper=5.0)

    # Platform tenure score: normalised 0-1 (48 months = max score)
    df["platform_tenure_score"] = (
            df["months_on_platform"] / 48.0
    ).clip(upper=1.0)

    # Transaction frequency score: normalised transactions per month
    df["transaction_frequency_score"] = (
            df["total_transaction_count"] / df["months_on_platform"].clip(lower=1) / 30.0
    ).clip(upper=1.0)

    # Default rate: how often has this customer defaulted on prior loans
    df["default_rate"] = (
            df["previous_defaults"] / df["previous_loans"].clip(lower=1)
    ).fillna(0)

    # Repayment score: inverse of default rate, adjusted for severity
    # days_past_due penalises chronic delinquency more than occasional lateness
    df["repayment_score"] = (
            1.0
            - df["default_rate"] * 0.6
            - (df["days_past_due_max"] / 180.0).clip(upper=1.0) * 0.4
    ).clip(lower=0.0, upper=1.0)

    # Income stability: combines airtime consistency + verified income
    df["income_stability_score"] = (
            df["airtime_consistency_score"] * 0.6
            + df["income_verified"].map({"True": 1, "False": 0, True: 1, False: 0}).fillna(0) * 0.4
    )

    # Encode categorical: employment type → integer
    df["employment_type_encoded"] = (
        df["employment_type"].map(EMPLOYMENT_TYPE_MAP).fillna(0).astype(int)
    )

    # Encode boolean fields → integer for model
    df["income_verified"] = (
        df["income_verified"].map({"True": 1, "False": 0, True: 1, False: 0}).fillna(0).astype(int)
    )
    df["device_consistency"] = (
        df["device_consistency"].map({"True": 1, "False": 0, True: 1, False: 0}).fillna(0).astype(int)
    )

    # Encode defaulted label
    df["defaulted"] = pd.to_numeric(df["defaulted"], errors="coerce").fillna(0).astype(int)

    return df


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select only the columns needed for model training and serving.
    """
    feature_cols = [
        "customer_id",

        # Derived features
        "debt_to_income_ratio",
        "income_to_outflow_ratio",
        "avg_balance_proxy_ngn",
        "platform_tenure_score",
        "transaction_frequency_score",
        "default_rate",
        "repayment_score",
        "income_stability_score",

        # Raw features passed through
        "age",
        "years_employed",
        "monthly_income_ngn",
        "airtime_consistency_score",
        "app_sessions_per_week",
        "income_verified",
        "device_consistency",
        "employment_type_encoded",
        "months_on_platform",

        # Label (for training)
        "defaulted",
    ]
    return df[feature_cols].copy()


def save_features(df: pd.DataFrame, db_path: str = PROCESSED_DB_PATH) -> None:
    """Save engineered features to SQLite."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        df.to_sql("features", conn, if_exists="replace", index=False)
    print(f"Saved {len(df):,} feature rows to {db_path}")


def run(raw_db: str=RAW_DB_PATH, processed_db: str=PROCESSED_DB_PATH) -> pd.DataFrame:
    """Main ETL pipeline - load, engineer, select, save"""
    print("Starting ETL pipeline....")

    df_raw = load_raw(raw_db)
    print(f"Raw columns: {len(df_raw.columns)}")

    df_engineered = engineer_features(df_raw)
    df_features = select_features(df_engineered)
    print(f"Selected features: {len(df_features.columns)}")


    print("\nFeature summary:")
    print(f"  debt_to_income_ratio  mean: {df_features['debt_to_income_ratio'].mean():.3f}")
    print(f"  repayment_score       mean: {df_features['repayment_score'].mean():.3f}")
    print(f"  income_stability_score mean: {df_features['income_stability_score'].mean():.3f}")
    print(f"  defaulted rate:        {df_features['defaulted'].mean() * 100:.1f}%")

    save_features(df_features, processed_db)
    print("\nETL pipeline complete.")
    return df_features


if __name__ == "__main__":
    run()