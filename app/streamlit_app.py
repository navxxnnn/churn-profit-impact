from __future__ import annotations

import sys
from pathlib import Path

# Ensure repo root is on path so `src` package is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
import streamlit as st

from src.features import prepare
from src.profit import campaign_profit, sweep

st.set_page_config(
    page_title="Churn Profit Impact",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path("models/churn_model.joblib")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Customer Scorer", "Campaign Profit", "Model Performance", "About"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Churn Profit Impact  •  End-to-end ML with business impact simulation"
)

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
if not MODEL_PATH.exists():
    st.error(
        "Model not found. Train first:\n\n```bash\npython -m src.train\n```"
    )
    st.stop()

model = joblib.load(MODEL_PATH)

# ---------------------------------------------------------------------------
# Page: Customer Scorer
# ---------------------------------------------------------------------------
if page == "Customer Scorer":
    st.title("Customer Churn Risk Scorer")
    st.caption(
        "Enter customer details to get a churn probability and retention recommendation."
    )

    with st.form("customer_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            monthly = st.number_input(
                "Monthly charges ($)", 18.0, 120.0, 70.0, step=1.0
            )
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"],
                index=0,
            )
        with col2:
            payment = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                index=0,
            )
            internet = st.selectbox(
                "Internet service", ["DSL", "Fiber optic", "No"], index=0
            )
            paperless = st.selectbox("Paperless billing", ["Yes", "No"], index=0)
        with col3:
            senior = st.selectbox("Senior citizen", ["No", "Yes"], index=0)
            partner = st.selectbox("Partner", ["No", "Yes"], index=0)
            dependents = st.selectbox("Dependents", ["No", "Yes"], index=0)

        submitted = st.form_submit_button(
            "Predict churn probability", type="primary", use_container_width=True
        )

    if submitted:
        row = {
            "gender": "Male",
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": internet,
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": monthly * tenure,
            "Churn": "No",
        }
        df = pd.DataFrame([row])
        prepared = prepare(df)
        proba = float(model.predict_proba(prepared)[0, 1])

        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Churn probability", f"{proba:.1%}")
        c2.metric("Retention value at risk", f"${monthly * 12:,.0f} / yr")
        c3.metric("Recommended action", "Contact now" if proba >= 0.4 else "Monitor")

        if proba >= 0.70:
            st.error("🔴 High risk — prioritize for immediate retention outreach.")
        elif proba >= 0.40:
            st.warning("🟡 Moderate risk — consider a targeted retention offer.")
        else:
            st.success("🟢 Low risk — continue standard engagement.")

# ---------------------------------------------------------------------------
# Page: Campaign Profit
# ---------------------------------------------------------------------------
elif page == "Campaign Profit":
    st.title("Campaign Profit Simulator")
    st.caption(
        "Simulate the financial impact of a targeted retention campaign at different coverage levels."
    )

    col1, col2 = st.columns(2)
    with col1:
        save_rate = st.slider("Save rate", 0.0, 1.0, 0.30, 0.05)
        contact_cost = st.number_input("Contact cost per customer ($)", 0.0, 200.0, 20.0)
    with col2:
        value_months = st.slider("Retained value (months)", 3, 36, 12)
        k_min, k_max = st.slider("Targeting range (k)", 0.0, 1.0, (0.02, 0.50), 0.02)

    st.info(
        "Using test-set probabilities and 12-month customer value. "
        "This is a simulation based on business assumptions — not causal impact."
    )

    # Use the last trained profit curve if available, otherwise show placeholder
    curve_path = Path("reports/figures/profit_curve.csv")
    if curve_path.exists():
        curve = pd.read_csv(curve_path)
        st.line_chart(curve.set_index("k")[["net_profit"]])
        st.dataframe(curve, use_container_width=True)
    else:
        st.warning("No profit curve found. Run `python -m src.train` to generate one.")

# ---------------------------------------------------------------------------
# Page: Model Performance
# ---------------------------------------------------------------------------
elif page == "Model Performance":
    st.title("Model Performance")
    st.caption("Training results and model comparison.")

    comp_path = Path("reports/figures/model_comparison.csv")
    meta_path = Path("models/model_metadata.json")

    if comp_path.exists() and meta_path.exists():
        import json

        comp = pd.read_csv(comp_path)
        meta = json.loads(meta_path.read_text())

        st.subheader("Model comparison (validation set)")
        st.dataframe(comp, use_container_width=True)

        st.subheader("Selected model")
        st.write(f"**Winner:** {meta['winner']}")
        st.write(f"**Test ROC-AUC:** {meta['test_roc_auc']:.3f}")
        st.write(f"**Test PR-AUC:** {meta['test_pr_auc']:.3f}")
    else:
        st.warning("No training artifacts found. Run `python -m src.train` first.")

# ---------------------------------------------------------------------------
# Page: About
# ---------------------------------------------------------------------------
else:
    st.title("About")
    st.markdown(
        """
        **Customer Churn: Prediction + Profit Impact**

        End-to-end machine learning project for predicting telco customer churn
        and estimating the financial impact of targeted retention campaigns.

        **Stack:** Python • DuckDB • scikit-learn • XGBoost • SHAP • Streamlit • FastAPI

        **What it does:**
        - Loads and cleans IBM Telco Customer Churn data (DuckDB)
        - Engineers risk features (tenure-adjusted charges, add-on count, autopay, etc.)
        - Trains Logistic Regression vs XGBoost, selects by PR-AUC
        - Simulates targeted campaign profit across coverage levels
        - Serves predictions via FastAPI and Streamlit

        **Business context:**
        Churn is expensive. This project shows how to rank customers by churn risk,
        target the most profitable segment, and estimate net campaign ROI before spending
        a dollar on outreach.

        **Author:** navxxnnn
        **License:** MIT
        """
    )
