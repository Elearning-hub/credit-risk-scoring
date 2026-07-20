import json
import os
import sqlite3

import joblib
import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from config.settings import (
    BNPL_APPROVE_THRESHOLD,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    PERSONAL_LOAN_APPROVE_THRESHOLD,
    PROCESSED_DB_PATH,
    SME_APPROVE_THRESHOLD,
)

MODELS_DIR = "models"
FEATURE_NAMES_PATH = "models/features_names.json"

FEATURE_COLS = [
"debt_to_income_ratio",
    "income_to_outflow_ratio",
    "avg_balance_proxy_ngn",
    "platform_tenure_score",
    "transaction_frequency_score",
    "default_rate",
    "repayment_score",
    "income_stability_score",
    "age",
    "years_employed",
    "monthly_income_ngn",
    "airtime_consistency_score",
    "app_sessions_per_week",
    "income_verified",
    "device_consistency",
    "employment_type_encoded",
    "months_on_platform",
]


PRODUCT_CONFIGS = {
"personal_loan": {
        "approve_threshold": PERSONAL_LOAN_APPROVE_THRESHOLD,
        "scale_pos_weight": 3,
        "description": "Personal loan (Carbon/FairMoney style)",
    },
    "bnpl": {
        "approve_threshold": BNPL_APPROVE_THRESHOLD,
        "scale_pos_weight": 3,
        "description": "Buy Now Pay Later (CredPal style)",
    },
    "sme_working_capital": {
        "approve_threshold": SME_APPROVE_THRESHOLD,
        "scale_pos_weight": 4,  # SME defaults are rarer but larger — weight more
        "description": "SME working capital (Moniepoint style)",
    },

}

def load_features(db_path: str = PROCESSED_DB_PATH) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql("SELECT * FROM features", conn)
    print(f"Loaded {len(df):,} feature rows")
    return df


def evaluate(
        model: LGBMClassifier,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        threshold: float = 0.5,
) -> dict:
    y_prob = model.predict_proba(X_test.values.astype(np.float32))[:, 1]

    #find optimal threshold by maximising F1
    thresholds = np.arange(0.3, 0.8, 0.01)
    f1_scores = [
        f1_score(y_test, (y_prob >= t).astype(int), zero_division=0)
        for t in thresholds
    ]
    best_threshold = float(thresholds[np.argmax(f1_scores)])
    y_pred = (y_prob >= best_threshold).astype(int)

    return {
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "avg_precision": round(float(average_precision_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "best_threshold": round(best_threshold, 3),
    }


def train_product_model(
        product_name : str,
        config: dict,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
) -> tuple[LGBMClassifier, dict]:
    """Train and evaluate one model for one loan product"""
    print(f"\nTraining model: {product_name}")
    print(f"  {config['description']}")

    params = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "scale_pos_weight": config["scale_pos_weight"],
        "random_state": 42,
        "verbose": -1,
    }

    with mlflow.start_run(run_name=f"{product_name}-v1"):
        mlflow.log_params({**params, "product": product_name})
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("features", FEATURE_COLS)

        model = LGBMClassifier(**params)
        model.fit(
            X_train.values.astype(np.float32),
            y_train.values.astype(np.int32),
        )

        metrics = evaluate(model, X_test, y_test)
        mlflow.log_metrics(metrics)

        print(f"  Results:")
        for k, v in metrics.items():
            print(f"    {k:<20} {v}")

        # Save model
        model_path = os.path.join(MODELS_DIR, f"{product_name}.pkl")
        joblib.dump(model, model_path)

        # Save threshold
        threshold_path = os.path.join(MODELS_DIR, f"{product_name}_threshold.json")
        with open(threshold_path, "w") as f:
            json.dump({"threshold": metrics["best_threshold"]}, f)

        mlflow.sklearn.log_model(
            model, f"model_{product_name}",
            serialization_format="pickle",
        )

        print(f"  Saved to {model_path}")

    return model, metrics


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    df = load_features()
    X = df[FEATURE_COLS]
    y = df["defaulted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"Default rate — train: {y_train.mean() * 100:.1f}% | test: {y_test.mean() * 100:.1f}%")

    # Save feature names once — all three models use the same features
    with open(FEATURE_NAMES_PATH, "w") as f:
        json.dump(FEATURE_COLS, f)
    print(f"\nFeature names saved to {FEATURE_NAMES_PATH}")

    # Train one model per product
    all_metrics = {}
    for product_name, config in PRODUCT_CONFIGS.items():
        model, metrics = train_product_model(
            product_name, config,
            X_train, X_test, y_train, y_test,
        )
        all_metrics[product_name] = metrics

    # Summary
    print("\n" + "=" * 50)
    print("TRAINING SUMMARY")
    print("=" * 50)
    for product, metrics in all_metrics.items():
        print(f"\n{product}:")
        print(f"  ROC-AUC:   {metrics['roc_auc']}")
        print(f"  F1:        {metrics['f1']}")
        print(f"  Threshold: {metrics['best_threshold']}")

    print("\nNext: python -m src.models.explainer")


if __name__ == "__main__":
    main()

