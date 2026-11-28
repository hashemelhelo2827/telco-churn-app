# Telco Churn Predictor

Predict which telecom customers are likely to leave — without SMOTE leakage, target leakage, or test-set threshold tuning.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://telco-churn-app-wftuattfxsvmgfzfpphqmm.streamlit.app/)

**Live demo:** https://telco-churn-app-wftuattfxsvmgfzfpphqmm.streamlit.app/  
**Source code:** https://github.com/hashemelhelo2827/telco-churn-app

---

## The problem

Telco churn is imbalanced and easy to overfit. Two common shortcuts look good on paper but fail in production:

- Applying **SMOTE before cross-validation**, which leaks synthetic minority samples across folds.
- **Tuning the decision threshold on the test set**, which makes holdout numbers optimistic.

This project uses a simpler, more honest setup: stratified train/holdout split, `class_weight='balanced'` instead of SMOTE, hyperparameter search by 5-fold CV on training data only, and a threshold exposed as a user choice at inference time.

## Results

Held-out test set: 1,407 customers (374 churners), from 7,032 usable rows.

| Metric | Value |
|---|---|
| Model | LogisticRegression · GridSearch `C=0.5` · `class_weight='balanced'` |
| Accuracy | 0.7783 |
| Recall (churn) | 0.7299 |
| Precision (churn) | 0.5640 |
| F1 (churn) | 0.6364 |
| ROC-AUC | 0.8399 |
| Train–test accuracy gap | 0.0114 |
| Default threshold | 0.60 |

**Threshold trade-off:** at 0.60 the model catches 273 churners at F1 0.636; at 0.50 it catches 301 (recall 0.805) with lower precision. The app exposes this as a slider so the business can pick the operating point without retraining.

Why this model over the SMOTE + RandomForest alternative:

| | This model | SMOTE + RandomForest |
|---|---|---|
| Train–test accuracy gap | **0.0114** | ~0.10 |
| CV validity | GridSearchCV on training rows only | SMOTE applied before CV (optimistic) |
| Test F1 (churn) | **0.6364** | ~0.632 |
| Threshold | Validated 0.60, adjustable | Default 0.5, uncalibrated |

## What the app does

- **Single customer** — enter account, household, plan and service details; get churn probability, risk band, segment, and a recommended retention action.
- **Batch CSV** — upload customers in the original Telco schema, score them all, visualize risk and segments, and download the enriched CSV.
- **Model & segments** — held-out metrics, confusion matrix, threshold trade-off, segment risk profile, and methodology notes.

`sample_customers.csv` is included for a quick test of the batch tab.

## Tech stack

Python · pandas · NumPy · scikit-learn · joblib · Streamlit · Git / GitHub · Streamlit Cloud

## Run locally

```bash
cd churn-app
pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

## Project structure

```
churn-app/
├── app.py                     # Streamlit UI — 3 tabs
├── scoring.py                 # inference pipeline matching the notebook exactly
├── requirements.txt           # pinned dependencies
├── sample_customers.csv       # synthetic sample rows
├── Customer_Segmentation_Churn_CLEAN_SIMPLE_EXECUTED.ipynb
└── models/
    ├── churn_model.joblib     # LogisticRegression C=0.5
    ├── scaler.joblib
    ├── columns.json           # 44 trained feature columns
    ├── metrics.json
    ├── kmeans_k3.joblib
    ├── pca25.joblib
    └── segment_map.json
```

## Deployment

Deployed with **Streamlit Cloud** from this repository:

- Repository: `hashemelhelo2827/telco-churn-app`
- Branch: `main`
- Main file: `app.py`
- Dependencies: `requirements.txt` (pinned to reproduce local results)
- Live app: https://telco-churn-app-wftuattfxsvmgfzfpphqmm.streamlit.app/

## Reproducibility notes

- One-hot columns are generated from fixed categories stored in `columns.json`, not from `pd.get_dummies` on incoming data. A single-row form and a batch upload therefore produce identical features.
- Scores from the app were compared against the notebook's saved predictions for all 7,032 customers: maximum probability difference **1.1e-16**, with identical predictions, segments and recommended actions.
- The scaler is fit on training rows only; the raw customer CSV (real IDs and labels) and the 15 MB grid-search bundle are intentionally not committed to this public repo.

## Links

- Live app: https://telco-churn-app-wftuattfxsvmgfzfpphqmm.streamlit.app/
- GitHub: https://github.com/hashemelhelo2827/telco-churn-app
