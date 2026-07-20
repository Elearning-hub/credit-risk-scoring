"""
Credit scoring engine.

Takes a loan application, loads the appropriate product model,
scores the customer, calculates the approved credit limit,
and generates a SHAP-based explanation.

This is the real-time serving layer — called by the FastAPI
endpoint for each incoming loan application.

Run standalone for testing: python -m src.scoring.engine
"""
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np

from config.settings import (
    BNPL_APPROVE_THRESHOLD,
    BNPL_REFER_THRESHOLD,
    BNPL_INCOME_MULTIPLE,
    CBN_MAX_PERSONAL_LOAN,
    CBN_MAX_SME_LOAN,
    PERSONAL_LOAN_APPROVE_THRESHOLD,
    PERSONAL_LOAN_REFER_THRESHOLD,
    PERSONAL_LOAN_INCOME_MULTIPLE,
    SME_APPROVE_THRESHOLD,
    SME_REFER_THRESHOLD,
    SME_INCOME_MULTIPLE,
)
from src.data.schemas import (
    CreditDecision,
    CreditDecisionType,
    CustomerFeatures,
    LoanApplication,
    LoanProduct,
)
from src.models.explainer import explain_customer

MODELS_DIR = "models"
FEATURE_NAMES_PATH = "models/features_names.json"

# Per-product config
PRODUCT_CONFIGS = {
    LoanProduct.PERSONAL_LOAN: {
        "model_name": "personal_loan",
        "approve_threshold": PERSONAL_LOAN_APPROVE_THRESHOLD,
        "refer_threshold": PERSONAL_LOAN_REFER_THRESHOLD,
        "income_multiple": PERSONAL_LOAN_INCOME_MULTIPLE,
        "max_amount": CBN_MAX_PERSONAL_LOAN,
    },
    LoanProduct.BNPL: {
        "model_name": "bnpl",
        "approve_threshold": BNPL_APPROVE_THRESHOLD,
        "refer_threshold": BNPL_REFER_THRESHOLD,
        "income_multiple": BNPL_INCOME_MULTIPLE,
        "max_amount": 100_000,
    },
    LoanProduct.SME_WORKING_CAPITAL: {
        "model_name": "sme_working_capital",
        "approve_threshold": SME_APPROVE_THRESHOLD,
        "refer_threshold": SME_REFER_THRESHOLD,
        "income_multiple": SME_INCOME_MULTIPLE,
        "max_amount": CBN_MAX_SME_LOAN,
    },
}


class CreditScoringEngine:
    """
    Loads all three product models once at startup and serves
    scoring requests in memory — no disk I/O per request.
    """

    def __init__(self):
        with open(FEATURE_NAMES_PATH) as f:
            self.feature_names = json.load(f)

        # Load threshold per product
        self.thresholds = {}
        for product in LoanProduct:
            config = PRODUCT_CONFIGS[product]
            threshold_path = os.path.join(
                MODELS_DIR, f"{config['model_name']}_threshold.json"
            )
            with open(threshold_path) as f:
                self.thresholds[product] = json.load(f)["threshold"]

        # Load models and explainers
        self.models = {}
        self.explainers = {}
        for product in LoanProduct:
            config = PRODUCT_CONFIGS[product]
            model_name = config["model_name"]

            self.models[product] = joblib.load(
                os.path.join(MODELS_DIR, f"{model_name}.pkl")
            )
            self.explainers[product] = joblib.load(
                os.path.join(MODELS_DIR, f"{model_name}_explainer.pkl")
            )

        print(f"Scoring engine loaded — {len(self.models)} product models ready")

    def _extract_features(self, customer: CustomerFeatures) -> np.ndarray:
        """Extract feature vector in correct order for model inference."""
        return np.array([[
            getattr(customer, fname) for fname in self.feature_names
        ]], dtype=np.float32)

    def _calculate_credit_limit(
        self,
        customer: CustomerFeatures,
        credit_score: float,
        product: LoanProduct,
        requested_amount: float,
    ) -> float:
        """
        Calculate approved credit limit based on:
        1. Income multiple (product-specific)
        2. Credit score (higher score = higher limit)
        3. Requested amount (never approve more than requested)
        4. CBN regulatory cap
        5. Debt-to-income constraint
        """
        config = PRODUCT_CONFIGS[product]

        # Base limit: income multiple × monthly income
        base_limit = customer.monthly_income_ngn * config["income_multiple"]

        # Scale by credit score: 0.65 threshold → 60-100% of base limit
        # Score of 1.0 → 100% of base, score at threshold → 60% of base
        threshold = config["approve_threshold"]
        score_factor = 0.6 + 0.4 * (
            (credit_score - threshold) / (1.0 - threshold)
        )
        score_factor = min(max(score_factor, 0.6), 1.0)

        # Apply debt-to-income constraint
        # If DTI > 1.5, reduce limit to protect customer from over-indebtedness
        dti_factor = 1.0
        if customer.debt_to_income_ratio > 1.5:
            dti_factor = max(0.5, 1.0 - (customer.debt_to_income_ratio - 1.5) * 0.2)

        calculated_limit = base_limit * score_factor * dti_factor

        # Apply caps
        limit = min(
            calculated_limit,
            requested_amount,        # never more than requested
            config["max_amount"],    # CBN/product cap
        )

        return round(limit, -3)  # round to nearest ₦1,000

    def _generate_decline_reasons(
        self,
        customer: CustomerFeatures,
        shap_values: np.ndarray,
        product: LoanProduct,
    ) -> list[str]:
        """
        Generate human-readable decline reasons from SHAP values.
        These are shown to the customer and required for CBN compliance.
        """
        from src.models.explainer import FEATURE_LABELS
        reasons = []

        # Rule-based reasons (clear thresholds)
        if customer.default_rate > 0.3:
            reasons.append("Previous loan defaults on record")
        if customer.repayment_score < 0.5:
            reasons.append("Insufficient repayment history")
        if customer.debt_to_income_ratio > 2.0:
            reasons.append("Existing debt burden too high relative to income")
        if customer.months_on_platform < 3:
            reasons.append("Insufficient account history (minimum 3 months required)")
        if customer.income_stability_score < 0.3:
            reasons.append("Income pattern is irregular or unverified")

        # SHAP-based reasons (top negative factors)
        shap_dict = dict(zip(self.feature_names, shap_values))
        top_negative = sorted(
            shap_dict.items(), key=lambda x: x[1], reverse=True
        )[:3]

        for feature, shap_val in top_negative:
            if shap_val > 0.1:
                label = FEATURE_LABELS.get(feature, feature)
                if label not in " ".join(reasons):
                    reasons.append(f"Risk factor: {label}")

        return reasons[:5]  # max 5 reasons

    def score(
        self,
        application: LoanApplication,
        customer: CustomerFeatures,
    ) -> CreditDecision:
        """
        Score a loan application and return a credit decision.

        Args:
            application: The loan application (product, amount, tenor)
            customer: The customer's engineered features

        Returns:
            CreditDecision with decision, approved amount, and explanation
        """
        product = application.product
        config = PRODUCT_CONFIGS[product]
        model = self.models[product]
        explainer = self.explainers[product]
        threshold = self.thresholds[product]

        # --- Model inference ---
        X = self._extract_features(customer)
        prob_default = float(model.predict_proba(X)[0][1])

        # Credit score = probability of repayment (inverse of default)
        credit_score = round(1.0 - prob_default, 4)

        # --- Decision routing ---
        approve_threshold = config["approve_threshold"]
        refer_threshold = config["refer_threshold"]

        if credit_score >= approve_threshold:
            decision = CreditDecisionType.APPROVE
        elif credit_score >= refer_threshold:
            decision = CreditDecisionType.REFER
        else:
            decision = CreditDecisionType.DECLINED

        # --- SHAP explanation ---
        shap_values = explainer.shap_values(X)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        shap_row = shap_values[0]

        explanation = explain_customer(shap_row, self.feature_names, credit_score)

        # --- Credit limit (only for approvals) ---
        approved_amount = None
        approved_tenor = None
        monthly_rate = None
        decline_reasons = []

        if decision == CreditDecisionType.APPROVE:
            approved_amount = self._calculate_credit_limit(
                customer, credit_score, product,
                application.requested_amount_ngn,
            )
            approved_tenor = application.requested_tenor_days
            monthly_rate = 0.05  # product-specific in production

        elif decision == CreditDecisionType.DECLINED:
            decline_reasons = self._generate_decline_reasons(
                customer, shap_row, product
            )

        return CreditDecision(
            application_id=application.application_id,
            customer_id=application.customer_id,
            product=product,
            decision=decision,
            credit_score=credit_score,
            approved_amount_ngn=approved_amount,
            approved_tenor_days=approved_tenor,
            monthly_rate=monthly_rate,
            decline_reasons=decline_reasons,
            shap_explanation=explanation["shap_explanation"],
            top_positive_factors=explanation["top_positive_factors"],
            top_negative_factors=explanation["top_negative_factors"],
            decided_at=datetime.now(timezone.utc),
        )


# Module-level singleton — loaded once when the API starts
_engine: CreditScoringEngine | None = None


def get_engine() -> CreditScoringEngine:
    global _engine
    if _engine is None:
        _engine = CreditScoringEngine()
    return _engine


if __name__ == "__main__":
    import uuid
    from src.data.schemas import EmploymentType

    print("Testing scoring engine...")
    engine = get_engine()

    # Test customer — low risk
    good_customer = CustomerFeatures(
        customer_id="TEST-001",
        debt_to_income_ratio=0.3,
        income_to_outflow_ratio=1.4,
        avg_balance_proxy_ngn=80_000,
        platform_tenure_score=0.8,
        transaction_frequency_score=0.6,
        default_rate=0.0,
        repayment_score=1.0,
        income_stability_score=0.9,
        age=35,
        years_employed=8.0,
        monthly_income_ngn=250_000,
        airtime_consistency_score=0.9,
        app_sessions_per_week=8.0,
        income_verified=1,
        device_consistency=1,
        employment_type_encoded=0,
        months_on_platform=24,
    )

    # Test customer — high risk
    risky_customer = CustomerFeatures(
        customer_id="TEST-002",
        debt_to_income_ratio=2.5,
        income_to_outflow_ratio=0.8,
        avg_balance_proxy_ngn=-10_000,
        platform_tenure_score=0.1,
        transaction_frequency_score=0.2,
        default_rate=0.5,
        repayment_score=0.2,
        income_stability_score=0.2,
        age=24,
        years_employed=0.5,
        monthly_income_ngn=60_000,
        airtime_consistency_score=0.2,
        app_sessions_per_week=1.0,
        income_verified=0,
        device_consistency=0,
        employment_type_encoded=3,
        months_on_platform=1,
    )

    for customer, label in [(good_customer, "LOW RISK"), (risky_customer, "HIGH RISK")]:
        app = LoanApplication(
            application_id=str(uuid.uuid4()),
            customer_id=customer.customer_id,
            product=LoanProduct.PERSONAL_LOAN,
            requested_amount_ngn=200_000,
            requested_tenor_days=90,
            applied_at=datetime.now(timezone.utc),
        )
        decision = engine.score(app, customer)
        print(f"\n{'='*50}")
        print(f"Customer: {label}")
        print(f"Decision:      {decision.decision.value}")
        print(f"Credit score:  {decision.credit_score}")
        print(f"Approved amt:  ₦{decision.approved_amount_ngn:,.0f}" if decision.approved_amount_ngn else "Approved amt:  N/A")
        print(f"Top positive:  {decision.top_positive_factors[:2]}")
        print(f"Top negative:  {decision.top_negative_factors[:2]}")
        if decision.decline_reasons:
            print(f"Decline reasons: {decision.decline_reasons[:2]}")