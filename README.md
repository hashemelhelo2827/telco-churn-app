# Telco Churn Predictor

A Streamlit app that scores customer churn with the **verified winner** model from
`Customer_Segmentation_Churn_CLEAN_SIMPLE_EXECUTED.ipynb`.

## Model

| Metric (holdout, n=1,407) | Value |
|---|---|
| Model | LogisticRegression, GridSearch `C=0.5`, `class_weight='balanced'` |
| Accuracy | 0.7783 |
| Recall (churn) | 0.7299 |
| Precision (churn) | 0.5640 |
| F1 (churn) | 0.6364 |
| ROC-AUC | 0.8399 |
| Train–test accuracy gap | 0.0114 |

Default decision threshold: **0.60**. The app exposes a slider (0.30–0.80) so you can
trade precision for recall without retraining — at 0.50 recall rises to 0.805.

Why this model: it uses `class_weight='balanced'` instead of SMOTE, fits the scaler on
training rows only, selects hyperparameters with 5-fold CV on the training set, and
has a train–test gap of ~0.01 (vs ~0.10 for the SMOTE + RandomForest notebook). No
target information is used in the segmentation features at inference time.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the printed URL (usually `http://localhost:8501`).

## Deploy to Streamlit Cloud

1. Push this repository to GitHub.
2. Go to <https://share.streamlit.io/new> and connect your GitHub account.
3. Repository: `hashemelhelo2827/telco-churn-app`, branch `main`, main file `app.py`.
4. Deploy. Dependencies come from `requirements.txt`.

## Files

- `app.py` — three tabs: single customer, batch CSV upload, model/segments.
- `scoring.py` — inference pipeline that reproduces the notebook's feature
  engineering and one-hot encoding exactly. Verified against the notebook's saved
  predictions (first five probabilities match to 6 decimals).
- `models/` — `churn_model.joblib`, `scaler.joblib`, `columns.json`, `metrics.json`,
  `kmeans_k3.joblib`, `pca25.joblib`, `segment_map.json`.
- `sample_customers.csv` — synthetic rows for trying the batch tab. No real customer
  IDs or churn labels are included in this public repository.
- `Customer_Segmentation_Churn_CLEAN_SIMPLE_EXECUTED.ipynb` — the original training
  notebook.

## Notes on correctness

Dummies are generated from fixed category lists derived from `columns.json`, not from
`pd.get_dummies` on the incoming row. This prevents the classic bug where a
single-row form produces different dummy columns than training and silently breaks the
prediction. Batch and single-row scoring therefore produce identical results.

The original notebook searched for its threshold on the test set — a mild optimistic
bias. This app does not do any threshold search; it uses the validated 0.60 default
(or an out-of-fold-derived 0.62) and leaves the choice to the user.
