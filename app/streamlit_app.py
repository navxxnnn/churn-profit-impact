"""Streamlit workspace for churn scoring and campaign planning."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.features import ADDONS, prepare
from src.profit import load_config, sweep
from src.train import main as train_main

st.set_page_config(page_title="Churn Profit Impact", page_icon="◈", layout="wide")

MODEL_PATH = Path("models/churn_model.joblib")
DATA_PATH = Path("data/sample/telco_churn_sample.csv")
META_PATH = Path("models/model_metadata.json")
PAGES = ["Customer Scorer", "Campaign Simulator", "Model Performance", "About"]

st.markdown(
    """
    <style>
    .block-container {max-width: 1320px; padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stSidebar"] {background: #F1F5F7; border-right: 1px solid #DCE5E9;}
    [data-testid="stSidebar"] .block-container {padding-top: 2rem;}
    .brand-mark {font-size: 1.5rem; font-weight: 750; letter-spacing: -.05em; color: #173348;}
    .brand-sub {font-size: .8rem; color: #526978; margin: .25rem 0 1.6rem;}
    .hero {background: linear-gradient(115deg, #16364A, #116A68);
      border-radius: 18px; padding: 1.7rem 2rem; color: #fff; margin-bottom: 1.5rem;}
    .hero .eyebrow {font-size: .72rem; font-weight: 700; letter-spacing: .14em;
      text-transform: uppercase; color: #9CE8D8;}
    .hero h1 {font-size: clamp(1.8rem, 3vw, 2.7rem); letter-spacing: -.045em;
      color: white; margin: .35rem 0 .45rem; line-height: 1.15;}
    .hero p {font-size: 1rem; color: #D9ECEB; margin: 0; max-width: 760px;}
    [data-testid="stMetric"] {background: #F5F8F9; border: 1px solid #DCE5E9;
      border-radius: 12px; padding: 1rem;}
    [data-testid="stMetricValue"] {color: #173348; letter-spacing: -.04em;}
    .status {display: inline-block; border-radius: 999px; padding: .25rem .65rem;
      font-size: .8rem; font-weight: 650; margin-bottom: .5rem;}
    .status-ready {background: #D9F2E9; color: #126247;}
    .status-wait {background: #FCEBCF; color: #795014;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="brand-mark">◈ Churn Profit</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    '<div class="brand-sub">Retention analytics workspace</div>', unsafe_allow_html=True
)
st.sidebar.caption("WORKSPACE")
page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")
st.sidebar.divider()
ready = MODEL_PATH.exists()
status_class = "status-ready" if ready else "status-wait"
status_text = "Model ready" if ready else "Model setup needed"
st.sidebar.markdown(
    f'<span class="status {status_class}">{status_text}</span>', unsafe_allow_html=True
)
st.sidebar.caption("Churn Profit Impact · v0.1")

HEADERS = {
    "Customer Scorer": (
        "Customer intelligence",
        "Customer risk scorer",
        "Explore a customer profile and estimate the likelihood of churn.",
    ),
    "Campaign Simulator": (
        "Retention planning",
        "Campaign simulator",
        "Adjust campaign assumptions to explore expected revenue and outreach costs.",
    ),
    "Model Performance": (
        "Model insights",
        "Model performance",
        "Review model selection and evaluation from the latest training run.",
    ),
    "About": (
        "Project overview",
        "Churn Profit Impact",
        "A workspace connecting churn prediction with retention economics.",
    ),
}
eyebrow, title, subtitle = HEADERS[page]
st.markdown(
    f'<div class="hero"><div class="eyebrow">{eyebrow}</div>'
    f"<h1>{title}</h1><p>{subtitle}</p></div>",
    unsafe_allow_html=True,
)

if not ready:
    with st.container(border=True):
        st.subheader("Set up your workspace")
        st.write("Train the demo model on the included synthetic dataset to enable scoring.")
        if not DATA_PATH.exists():
            st.error("The included sample dataset is missing.")
        elif st.button("Train demo model", type="primary"):
            try:
                with st.spinner("Training the demo model…"):
                    train_main(path=DATA_PATH, out_dir=".")
                st.rerun()
            except Exception as exc:
                st.error(f"Training failed: {exc}")
    st.stop()

metadata = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
demo = metadata.get("synthetic_sample", False)
if demo:
    st.caption("DEMO WORKSPACE · Synthetic training data; predictions are illustrative.")


@st.cache_resource
def load_model(path: str, modified: int):
    """Reload the model when the artifact changes."""
    return joblib.load(path)


model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)

if page == "Customer Scorer":
    with st.container(border=True):
        st.subheader("Customer profile")
        st.caption("Complete the profile, then calculate a risk score.")
        with st.form("customer_form"):
            a, b = st.columns(2)
            with a:
                st.markdown("**Account**")
                tenure = st.slider("Tenure (months)", 0, 72, 12)
                monthly = st.number_input("Monthly charges ($)", 0.0, 500.0, 70.0, step=1.0)
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                payment = st.selectbox(
                    "Payment method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                )
            with b:
                st.markdown("**Services and billing**")
                internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
                paperless = st.selectbox("Paperless billing", ["Yes", "No"])
                senior = st.selectbox("Senior citizen", ["No", "Yes"])
                partner = st.selectbox("Partner", ["No", "Yes"])
                dependents = st.selectbox("Dependents", ["No", "Yes"])
            with st.expander("Additional profile details"):
                gender = st.selectbox("Gender", ["Male", "Female"])
                phone = st.selectbox("Phone service", ["Yes", "No"])
                lines = st.selectbox("Multiple lines", ["No", "Yes"])
                addons = {name: st.selectbox(name, ["No", "Yes"]) for name in ADDONS}
                total = st.number_input(
                    "Total charges ($), optional",
                    min_value=0.0,
                    value=0.0,
                    help="Leave at zero to estimate monthly charges × tenure.",
                )
            submitted = st.form_submit_button("Calculate risk score", type="primary")
    if submitted:
        row = {
            "gender": gender,
            "SeniorCitizen": int(senior == "Yes"),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": lines if phone == "Yes" else "No phone service",
            "InternetService": internet,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total or monthly * tenure,
            **{
                name: value if internet != "No" else "No internet service"
                for name, value in addons.items()
            },
        }
        probability = float(model.predict_proba(prepare(pd.DataFrame([row])))[0, 1])
        band = "High" if probability >= 0.70 else "Moderate" if probability >= 0.40 else "Low"
        action = {"High": "Prioritize outreach", "Moderate": "Consider an offer", "Low": "Monitor"}[
            band
        ]
        st.subheader("Risk assessment")
        x, y, z = st.columns(3)
        x.metric("Churn probability", f"{probability:.1%}")
        y.metric("Risk band", band)
        z.metric("Annual revenue at risk", f"${monthly * 12:,.0f}")
        st.progress(probability, text=f"Estimated risk · {probability:.1%}")
        st.info(f"Suggested action: {action}. Review the customer context before outreach.")

elif page == "Campaign Simulator":
    config = load_config()
    with st.container(border=True):
        st.subheader("Campaign assumptions")
        a, b, c = st.columns(3)
        with a:
            save_rate = st.slider("Save rate", 0.0, 1.0, float(config.save_rate), 0.05)
        with b:
            cost = st.number_input(
                "Contact cost ($)", min_value=0.0, value=float(config.contact_cost)
            )
        with c:
            months = st.number_input("Retained months", min_value=1, value=config.value_months)
        low, high = st.slider(
            "Targeting range", 0.0, 1.0, (float(config.k_min), float(config.k_max)), 0.01
        )
    scores_path = Path("reports/figures/campaign_scores.csv")
    if demo:
        with st.expander("Hypothetical scenario inputs", expanded=True):
            a, b, c = st.columns(3)
            count = a.number_input("Customers", 1, 100000, 1000)
            risk = b.slider("Assumed churn probability", 0.0, 1.0, 0.5)
            charge = c.number_input("Monthly revenue ($)", min_value=0.0, value=70.0)
        probabilities, charges = np.full(count, risk), np.full(count, charge)
    elif scores_path.exists():
        scores = pd.read_csv(scores_path)
        probabilities, charges = (
            scores["probability"].to_numpy(),
            scores["monthly_charge"].to_numpy(),
        )
        st.caption("Population: held out customers from the latest training run.")
    else:
        st.warning("Train the model to generate campaign scores.")
        st.stop()
    fractions = np.unique(np.append(np.arange(low, high, config.k_step), high).round(10))
    curve = sweep(probabilities, charges * months, ks=fractions, save_rate=save_rate, cost=cost)
    best = curve.loc[curve["net_profit"].idxmax()]
    st.subheader("Scenario results")
    a, b, c = st.columns(3)
    a.metric("Best estimated net", f"${best['net_profit']:,.0f}")
    b.metric("Targeting share", f"{best['k']:.0%}")
    c.metric("Customers contacted", f"{int(best['targeted']):,}")
    with st.container(border=True):
        st.markdown("**Estimated net by targeting share**")
        st.line_chart(curve.set_index("k")[["net_profit"]])
        st.caption(
            "Net = expected retained revenue minus contact cost. Estimates depend on assumptions."
        )
    with st.expander("View scenario data"):
        st.dataframe(curve, use_container_width=True, hide_index=True)

elif page == "Model Performance":
    comparison = Path("reports/figures/model_comparison.csv")
    with st.container(border=True):
        st.subheader("Selected model")
        st.write(metadata.get("winner", "Unavailable").replace("_", " ").title())
        if demo:
            st.caption("Performance metrics are omitted for the synthetic demo.")
        elif metadata.get("test_pr_auc") is not None:
            a, b = st.columns(2)
            a.metric("Test average precision", f"{metadata['test_pr_auc']:.3f}")
            b.metric("Test ROC-AUC", f"{metadata['test_roc_auc']:.3f}")
    if comparison.exists():
        st.subheader("Validation comparison")
        st.dataframe(pd.read_csv(comparison), use_container_width=True, hide_index=True)

else:
    with st.container(border=True):
        st.subheader("How the workspace works")
        st.markdown(
            "1. **Score** a customer using the trained churn model.\n"
            "2. **Explore** campaign economics with adjustable assumptions.\n"
            "3. **Review** model selection and evaluation."
        )
    with st.container(border=True):
        st.subheader("Interpretation")
        st.write(
            "Campaign estimates use assumed save rates and revenue. They do not measure causal lift or margin."
        )
        st.caption("Built with Streamlit, scikit-learn, XGBoost, DuckDB and FastAPI · MIT license")
