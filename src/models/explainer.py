"""
SHAP explainability for credit decisions.

SHAP (SHapley Additive exPlanations) answers the question:
"Which features contributed most to this customer's credit score,
and in which direction?"

This is a regulatory requirement in Nigerian lending — the CBN and
consumer protection frameworks require lenders to explain why a loan
was declined. "The model said no" is not a legally acceptable reason.

SHAP gives us:
  - Global explanations: which features matter most across all customers
  - Local explanations: why THIS customer got THIS score

Run: python -m src.models.explainer
"""
import json
import os
import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sqlite3

from config.settings import PROCESSED_DB_PATH

MODELS_DIR = "models"
FEATURE_NAMES_PATH = "models/features_names.json"
PLOTS_DIR = "models/shap_plots"

# Human-readable feature names for explanations shown to customers/analysts
FEATURE_LABELS = {
    "debt_to_income_ratio":         "Debt-to-income ratio",
    "income_to_outflow_ratio":      "Income vs spending ratio",
    "avg_balance_proxy_ngn":        "Estimated monthly surplus",
    "platform_tenure_score":        "Time on platform",
    "transaction_frequency_score":  "Transaction activity level",
    "default_rate":                 "Past default rate",
    "repayment_score":              "Repayment track record",
    "income_stability_score":       "Income stability",
    "age":                          "Age",
    "years_employed":               "Years of employment",
    "monthly_income_ngn":           "Monthly income",
    "airtime_consistency_score":    "Airtime purchase consistency",
    "app_sessions_per_week":        "App engagement",
    "income_verified":              "Income verification status",
    "device_consistency":           "Device consistency",
    "employment_type_encoded":      "Employment type",
    "months_on_platform":           "Months as customer",
}


def load_sample(n: int = 500) -> pd.DataFrame:
    """Load a sample of features for SHAP computation."""
    with sqlite3.connect(PROCESSED_DB_PATH) as conn:
        df = pd.read_sql(f"SELECT * FROM features LIMIT {n}", conn)
    return df


def compute_shap_values(
    model,
    X: pd.DataFrame,
    feature_names: list[str],
) -> tuple[shap.TreeExplainer, np.ndarray]:
    """
    Compute SHAP values using TreeExplainer.
    TreeExplainer is the fast exact method for tree-based models
    (LightGBM, XGBoost, Random Forest) — much faster than the
    model-agnostic KernelExplainer.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X[feature_names].values.astype(np.float32))

    # For binary classification, shap_values is a list of two arrays
    # [shap_for_class_0, shap_for_class_1]
    # We want class 1 (default probability)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    return explainer, shap_values


def plot_feature_importance(
    shap_values: np.ndarray,
    feature_names: list[str],
    product_name: str,
    output_dir: str = PLOTS_DIR,
) -> str:
    """
    Plot mean absolute SHAP values (global feature importance).
    Shows which features matter most across all customers.
    """
    os.makedirs(output_dir, exist_ok=True)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    sorted_idx = np.argsort(mean_abs_shap)[::-1]

    labels = [
        FEATURE_LABELS.get(feature_names[i], feature_names[i])
        for i in sorted_idx
    ]
    values = mean_abs_shap[sorted_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(labels)), values[::-1], color="#2196F3", alpha=0.8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1], fontsize=10)
    ax.set_xlabel("Mean |SHAP value| (impact on default probability)", fontsize=11)
    ax.set_title(
        f"Feature Importance — {product_name.replace('_', ' ').title()}",
        fontsize=13, fontweight="bold"
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    path = os.path.join(output_dir, f"{product_name}_importance.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    return path


def explain_customer(
    shap_values_row: np.ndarray,
    feature_names: list[str],
    credit_score: float,
    top_n: int = 5,
) -> dict:
    """
    Generate a human-readable explanation for one customer's credit decision.

    Returns:
        dict with:
          - top_positive_factors: features that helped the score
          - top_negative_factors: features that hurt the score
          - shap_explanation: full feature → SHAP value mapping
    """
    shap_dict = {
        feature_names[i]: float(shap_values_row[i])
        for i in range(len(feature_names))
    }

    # Positive SHAP = increases P(default) = hurts creditworthiness
    # Negative SHAP = decreases P(default) = helps creditworthiness
    sorted_by_impact = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)

    positive_factors = []  # things that helped the score (negative SHAP)
    negative_factors = []  # things that hurt the score (positive SHAP)

    for feature, shap_val in sorted_by_impact:
        label = FEATURE_LABELS.get(feature, feature)
        if shap_val < 0:
            positive_factors.append(label)
        else:
            negative_factors.append(label)

    return {
        "top_positive_factors": positive_factors[:top_n],
        "top_negative_factors": negative_factors[:top_n],
        "shap_explanation": {
            FEATURE_LABELS.get(k, k): round(v, 4)
            for k, v in sorted_by_impact[:10]
        },
    }


def run():
    """Compute and save SHAP explainers for all three product models."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    with open(FEATURE_NAMES_PATH) as f:
        feature_names = json.load(f)

    df = load_sample(500)
    X_sample = df[feature_names]

    products = ["personal_loan", "bnpl", "sme_working_capital"]

    for product in products:
        model_path = os.path.join(MODELS_DIR, f"{product}.pkl")
        if not os.path.exists(model_path):
            print(f"Model not found: {model_path} — skipping")
            continue

        print(f"\nComputing SHAP values for: {product}")
        model = joblib.load(model_path)

        explainer, shap_values = compute_shap_values(model, X_sample, feature_names)

        # Save explainer for use by the scoring API
        explainer_path = os.path.join(MODELS_DIR, f"{product}_explainer.pkl")
        joblib.dump(explainer, explainer_path)
        print(f"  Explainer saved to {explainer_path}")

        # Plot global feature importance
        plot_path = plot_feature_importance(shap_values, feature_names, product)
        print(f"  Importance plot saved to {plot_path}")

        # Print top features
        mean_abs = np.abs(shap_values).mean(axis=0)
        top_idx = np.argsort(mean_abs)[::-1][:5]
        print(f"  Top 5 features:")
        for i in top_idx:
            label = FEATURE_LABELS.get(feature_names[i], feature_names[i])
            print(f"    {label:<35} {mean_abs[i]:.4f}")

        # Demo: explain one customer
        sample_shap = shap_values[0]
        explanation = explain_customer(sample_shap, feature_names, credit_score=0.65)
        print(f"  Sample customer explanation:")
        print(f"    Positive factors: {explanation['top_positive_factors'][:3]}")
        print(f"    Negative factors: {explanation['top_negative_factors'][:3]}")

    print("\nSHAP explainers ready. Next: python -m src.scoring.engine")


if __name__ == "__main__":
    run()