"""Inference helpers that reproduce the winning notebook exactly.

Winner: LogisticRegression (GridSearch C=0.5, class_weight='balanced')
Default threshold: 0.60. No SMOTE, no test-set tuning at inference time.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

NUMCOLS = [
    "ChargeRatio",
    "log_total_charges",
    "log_monthly_charges",
    "tenure",
    "RiskScore",
    "TenurePerService",
]

SERVICES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

BINARY_MAP = {
    "gender": {"Female": 0, "Male": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "PaperlessBilling": {"No": 0, "Yes": 1},
}

# The first category in each list is the baseline that pd.get_dummies(
# drop_first=True) removed when the model was trained. Building dummies from
# this fixed list (instead of calling get_dummies on the live input) makes a
# single-row prediction identical to a batch prediction.
CATEGORY_BASELINES = {
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
    "HouseholdType": ["0_0", "0_1", "1_0", "1_1"],
}

REQUIRED_RAW_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    *SERVICES,
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

CONTRACT_RISK = {"Month-to-month": 2, "One year": 1, "Two year": 0}


def load_artifacts() -> dict:
    """Load the saved model, scaler, column order and segmentation artifacts."""
    columns = json.loads((MODELS_DIR / "columns.json").read_text(encoding="utf-8"))
    metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
    segment_map = {
        int(k): v
        for k, v in json.loads(
            (MODELS_DIR / "segment_map.json").read_text(encoding="utf-8")
        ).items()
    }

    model = joblib.load(MODELS_DIR / "churn_model.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    pca = joblib.load(MODELS_DIR / "pca25.joblib")
    kmeans = joblib.load(MODELS_DIR / "kmeans_k3.joblib")

    if scaler.n_features_in_ != len(NUMCOLS):
        raise RuntimeError("Scaler feature count does not match NUMCOLS.")
    expected_dummies = {
        f"{col}_{cat}"
        for col, cats in CATEGORY_BASELINES.items()
        for cat in cats[1:]
    }
    actual_dummies = {
        col
        for col in columns
        if any(col.startswith(f"{prefix}_") for prefix in CATEGORY_BASELINES)
    }
    if expected_dummies != actual_dummies:
        raise RuntimeError("Dummy columns in columns.json do not match the baselines.")

    return {
        "model": model,
        "scaler": scaler,
        "pca": pca,
        "kmeans": kmeans,
        "columns": columns,
        "metrics": metrics,
        "segment_map": segment_map,
        "default_threshold": float(metrics.get("threshold", 0.60)),
    }


def prepare(raw: pd.DataFrame, artifacts: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (encoded features, cleaned raw rows). Mirrors notebook section 4-5."""
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))

    df = raw.copy()
    for col in ("MonthlyCharges", "TotalCharges"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    clean = df.dropna(subset=["MonthlyCharges", "TotalCharges"]).copy()
    if clean.empty:
        raise ValueError("No rows with valid MonthlyCharges / TotalCharges.")
    if "customerID" in clean.columns:
        clean = clean.drop(columns=["customerID"])
    clean = clean.reset_index(drop=True)

    # The notebook maps gender then drops it; Churn is the label and never a feature.
    work = clean.drop(
        columns=[c for c in ("gender", "Churn") if c in clean.columns]
    ).copy()

    for col, mapping in BINARY_MAP.items():
        if col in work.columns:
            work[col] = work[col].map(mapping)

    work["ChargeRatio"] = (
        work["MonthlyCharges"] / (work["TotalCharges"] + 1e-5)
    ).astype(np.float32)
    work["TotalServices"] = (work[SERVICES] == "Yes").sum(axis=1).astype(int)
    work["HasFiber"] = (work["InternetService"] == "Fiber optic").astype(int)
    work["IsMonthToMonth"] = (work["Contract"] == "Month-to-month").astype(int)
    work["IsElectronicCheck"] = (work["PaymentMethod"] == "Electronic check").astype(int)
    work["IsNewCustomer"] = (work["tenure"] <= 6).astype(int)
    work["RiskScore"] = (
        work["HasFiber"]
        + work["IsMonthToMonth"]
        + work["IsElectronicCheck"]
        + work["IsNewCustomer"]
        + (work["TotalServices"] < 2).astype(int)
    )
    work["TenurePerService"] = work["tenure"] / (work["TotalServices"] + 1)
    work["HighValue"] = (
        (work["MonthlyCharges"] > 70) & (work["tenure"] > 12)
    ).astype(int)
    work["LowTenureHighCharge"] = (
        (work["tenure"] < 12) & (work["MonthlyCharges"] > 70)
    ).astype(int)
    work["ContractRisk"] = work["Contract"].map(CONTRACT_RISK).fillna(0).astype(int)
    work["log_total_charges"] = np.log1p(work["TotalCharges"])
    work["log_monthly_charges"] = np.log1p(work["MonthlyCharges"])
    work["HouseholdType"] = (
        work["Partner"].astype(str) + "_" + work["Dependents"].astype(str)
    )
    work["IsAlone"] = (
        (work["Partner"] == 0) & (work["Dependents"] == 0)
    ).astype(int)
    work = work.drop(columns=["TotalCharges", "MonthlyCharges"])

    scaled = artifacts["scaler"].transform(work[NUMCOLS].astype(float))
    X = work.drop(columns=list(CATEGORY_BASELINES)).copy()
    for i, col in enumerate(NUMCOLS):
        X[col] = scaled[:, i]

    for col, cats in CATEGORY_BASELINES.items():
        values = work[col].astype(str)
        for cat in cats[1:]:
            X[f"{col}_{cat}"] = (values == cat).astype(np.int8)
    X = X.reindex(columns=artifacts["columns"], fill_value=0)
    return X, clean


def risk_band(probability: float) -> str:
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


def recommended_action(segment: str, probability: float) -> str:
    if "Inactive" in segment and probability >= 0.60:
        return "Special win-back offer + bundle discount"
    if "At-Risk" in segment and probability >= 0.50:
        return "Retention offer: 20% discount + support call"
    if "Loyal" in segment and probability >= 0.60:
        return "Loyalty reward + upgrade incentive"
    if "Loyal" in segment and probability >= 0.40:
        return "Engagement check-in + add-on trial"
    if "At-Risk" in segment and probability < 0.50:
        return "Onboarding help + usage tips"
    if probability >= 0.60:
        return "Proactive retention campaign"
    if probability >= 0.40:
        return "Monitor + upsell"
    return "No action"


def score(
    raw: pd.DataFrame,
    threshold: float = 0.60,
    artifacts: dict | None = None,
) -> pd.DataFrame:
    """Score raw Telco-schema rows and return them enriched with churn outputs."""
    art = artifacts if artifacts is not None else load_artifacts()
    X, clean = prepare(raw, art)

    proba = art["model"].predict_proba(X)[:, 1]
    clusters = art["kmeans"].predict(art["pca"].transform(X))
    segments = [art["segment_map"].get(int(c), "Unknown") for c in clusters]

    out = clean.copy()
    out["churn_proba"] = proba
    out["churn_pred"] = (proba >= threshold).astype(int)
    out["risk_band"] = [risk_band(p) for p in proba]
    out["segment"] = segments
    out["recommended_action"] = [
        recommended_action(s, p) for s, p in zip(segments, proba)
    ]
    return out
