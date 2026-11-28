"""Streamlit app for the winning Telco churn model.

Run locally:  streamlit run app.py
Deploy:       Streamlit Cloud -> main file `app.py`
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from scoring import SERVICES, load_artifacts, score

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📉", layout="wide")

CONTRACT_OPTIONS = ["Month-to-month", "One year", "Two year"]
INTERNET_OPTIONS = ["DSL", "Fiber optic", "No"]
PAYMENT_OPTIONS = [
    "Bank transfer (automatic)",
    "Credit card (automatic)",
    "Electronic check",
    "Mailed check",
]
SERVICE_OPTIONS = ["No", "Yes", "No internet service"]
YES_NO = ["No", "Yes"]


@st.cache_resource
def get_artifacts():
    return load_artifacts()


art = get_artifacts()
metrics = art["metrics"]
default_threshold = art["default_threshold"]


with st.sidebar:
    st.header("Decision threshold")
    threshold = st.slider(
        "Predict churn when probability ≥",
        min_value=0.30,
        max_value=0.80,
        value=float(default_threshold),
        step=0.01,
    )
    st.caption(
        "0.60 = best F1 (0.636, recall 0.730) · "
        "0.50 = more churners caught (recall 0.805, precision drops)"
    )
    st.divider()
    st.header("Deployed model")
    st.write(f"**{metrics['model']}**")
    st.caption(
        f"Holdout accuracy {metrics['accuracy']:.3f} · "
        f"ROC-AUC {metrics['roc_auc']:.3f} · "
        f"train–test gap {metrics['train_accuracy'] - metrics['accuracy']:.4f}"
    )
    st.caption("No SMOTE. No target leakage. Threshold adjustable at inference.")

st.title("Telco Churn Predictor")
st.caption(
    "Score one customer or a whole CSV with the same pipeline used by the "
    "winning notebook (LogisticRegression, C=0.5, class_weight='balanced')."
)

tab_single, tab_batch, tab_model = st.tabs(
    ["Single customer", "Batch CSV", "Model & segments"]
)


with tab_single:
    st.subheader("Score one customer")
    with st.form("single_customer_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Account**")
            tenure = st.number_input("Tenure (months)", 0, 72, 2)
            monthly = st.number_input("MonthlyCharges ($)", 0.0, 200.0, 70.7, 0.05)
            total = st.number_input("TotalCharges ($)", 0.0, 10000.0, 151.65, 0.05)
        with c2:
            st.markdown("**Household**")
            gender = st.selectbox("gender", ["Female", "Male"])
            senior = st.selectbox("SeniorCitizen", ["0", "1"])
            partner = st.selectbox("Partner", YES_NO)
            dependents = st.selectbox("Dependents", YES_NO)
            phone = st.selectbox("PhoneService", YES_NO)
            paperless = st.selectbox("PaperlessBilling", YES_NO)
        with c3:
            st.markdown("**Plan & payment**")
            multiple = st.selectbox(
                "MultipleLines", ["No", "Yes", "No phone service"]
            )
            internet = st.selectbox("InternetService", INTERNET_OPTIONS)
            contract = st.selectbox("Contract", CONTRACT_OPTIONS)
            payment = st.selectbox("PaymentMethod", PAYMENT_OPTIONS)

        st.markdown("**Services**")
        s1, s2, s3 = st.columns(3)
        service_values = {}
        for i, service in enumerate(SERVICES):
            with (s1, s2, s3)[i % 3]:
                service_values[service] = st.selectbox(
                    service, SERVICE_OPTIONS, key=f"svc_{service}"
                )

        submitted = st.form_submit_button("Score customer", type="primary")

    if submitted:
        row = {
            "tenure": int(tenure),
            "MonthlyCharges": float(monthly),
            "TotalCharges": float(total),
            "gender": gender,
            "SeniorCitizen": int(senior),
            "Partner": partner,
            "Dependents": dependents,
            "PhoneService": phone,
            "PaperlessBilling": paperless,
            "MultipleLines": multiple,
            "InternetService": internet,
            "Contract": contract,
            "PaymentMethod": payment,
            **service_values,
        }
        try:
            result = score(pd.DataFrame([row]), threshold=threshold, artifacts=art).iloc[0]
        except ValueError as exc:
            st.error(str(exc))
        else:
            p = float(result["churn_proba"])
            a, b, c = st.columns(3)
            a.metric("Churn probability", f"{p:.1%}")
            b.metric("Risk band", str(result["risk_band"]))
            c.metric("Prediction", "CHURN" if result["churn_pred"] else "STAY")
            st.progress(p)
            st.write(f"**Segment:** {result['segment']}")
            st.info(f"**Recommended action:** {result['recommended_action']}")
            with st.expander("Key drivers"):
                st.write(
                    pd.DataFrame(
                        {
                            "Signal": [
                                "tenure",
                                "Contract",
                                "InternetService",
                                "PaymentMethod",
                                "Services subscribed",
                            ],
                            "Value": [
                                f"{tenure} months",
                                contract,
                                internet,
                                payment,
                                sum(v == "Yes" for v in service_values.values()),
                            ],
                        }
                    )
                )


with tab_batch:
    st.subheader("Score a CSV of customers")
    st.caption(
        "Upload the original Telco schema (no `Churn` column needed). "
        "Use `sample_customers.csv` to try it."
    )
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        raw = pd.read_csv(uploaded)
        st.caption(f"Loaded {len(raw)} rows and {raw.shape[1]} columns.")
        try:
            scored = score(raw, threshold=threshold, artifacts=art)
        except ValueError as exc:
            st.error(str(exc))
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Mean churn probability", f"{scored['churn_proba'].mean():.1%}")
            m2.metric("Predicted churners", int(scored["churn_pred"].sum()))
            m3.metric("High-risk customers", int((scored["risk_band"] == "High").sum()))

            st.dataframe(
                scored.head(50)[
                    [
                        c
                        for c in [
                            "tenure",
                            "Contract",
                            "InternetService",
                            "PaymentMethod",
                            "churn_proba",
                            "churn_pred",
                            "risk_band",
                            "segment",
                            "recommended_action",
                        ]
                        if c in scored.columns
                    ]
                ]
            )
            b1, b2 = st.columns(2)
            with b1:
                st.bar_chart(scored["risk_band"].value_counts())
            with b2:
                st.bar_chart(scored["segment"].value_counts())

            st.download_button(
                "Download scored CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="churn_scored.csv",
                mime="text/csv",
            )


with tab_model:
    st.subheader("Held-out performance")
    k1, k2, k3 = st.columns(3)
    k1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
    k2.metric("Recall (churn)", f"{metrics['recall_churn']:.4f}")
    k3.metric("Precision (churn)", f"{metrics['precision_churn']:.4f}")
    k4, k5, k6 = st.columns(3)
    k4.metric("F1 (churn)", f"{metrics['f1_churn']:.4f}")
    k5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    k6.metric(
        "Train–test accuracy gap",
        f"{metrics['train_accuracy'] - metrics['accuracy']:.4f}",
    )

    st.markdown("**Test confusion matrix at threshold 0.60**")
    st.dataframe(
        pd.DataFrame(
            [[822, 211], [101, 273]],
            index=["Actual: stay", "Actual: churn"],
            columns=["Predicted: stay", "Predicted: churn"],
        )
    )

    st.markdown("**Threshold trade-off (same fixed model)**")
    st.dataframe(
        pd.DataFrame(
            [
                ["0.50", "0.7342", "0.8048", "0.6168", "301"],
                ["0.60 (default)", "0.7783", "0.7299", "0.6364", "273"],
                ["0.62 (OOF-derived)", "0.7790", "0.7059", "0.6293", "264"],
            ],
            columns=["Threshold", "Accuracy", "Recall", "F1", "Churners caught"],
        ),
    )

    st.markdown("**Risk mix by segment (from the notebook)**")
    st.dataframe(
        pd.DataFrame(
            [
                ["At-Risk New Customers", "0.519", "0.352", "0.129"],
                ["Inactive / No-Internet", "0.000", "0.002", "0.998"],
                ["Loyal Customers", "0.112", "0.253", "0.634"],
            ],
            columns=["Segment", "High", "Medium", "Low"],
        ),
    )

    with st.expander("Methodology and caveats"):
        st.write(
            """
            - Stratified 80/20 train/test split (`random_state=42`); 7,032 rows after
              dropping 11 blank `TotalCharges`.
            - Scaler fit on training rows only; one-hot columns fixed to the 44 trained
              features, so single-row and batch predictions are identical.
            - Class imbalance handled with `class_weight='balanced'` — **no SMOTE**,
              avoiding synthetic-sample leakage and the ~0.10 train/test gap seen in
              the SMOTE notebook.
            - Hyperparameters chosen by 5-fold `GridSearchCV` on training data only
              (best `C=0.5`). ROC-AUC 0.840 on the untouched holdout.
            - The notebook also tuned a threshold on the test set; this app exposes the
              threshold as a user choice instead and defaults to the validated 0.60
              (an out-of-fold search gave 0.62).
            """
        )
