"""Streamlit interface for bank customer churn prediction.
Run with: streamlit run app.py
If the model is missing, train.py is run automatically. If the dataset is missing,
upload the cleaned CSV in the setup panel.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from train import add_features

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "European_Bank_cleaned.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"
IMPORTANCE_PATH = ROOT / "reports" / "feature_importance.csv"

st.set_page_config(page_title="BankGuard AI | Churn Risk", page_icon="🏦", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 14px 16px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def train_model() -> tuple[bool, str]:
    result = subprocess.run(
        [sys.executable, str(ROOT / "train.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    output = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
    return result.returncode == 0, output


def load_artifacts():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    with METADATA_PATH.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return model, metadata


def risk_band(probability: float) -> tuple[str, str]:
    if probability < 0.25:
        return "Low", "🟢"
    if probability < 0.50:
        return "Moderate", "🟡"
    if probability < 0.75:
        return "High", "🟠"
    return "Very high", "🔴"


def show_setup_panel() -> None:
    st.title("🏦 BankGuard AI")
    st.subheader("Set up the churn prediction model")
    st.write(
        "The trained model is not present yet. This app can train it using "
        "the same modeling pipeline as train.py."
    )
    if DATA_PATH.exists():
        st.info("Dataset found. Start model training below.")
        if st.button("Train model", type="primary", use_container_width=True):
            with st.spinner("Training four classifiers. This may take a few minutes..."):
                success, output = train_model()
            if success:
                st.success("Training complete. Model and reports have been generated.")
                with st.expander("Training log"):
                    st.code(output[-12000:] or "Training completed.")
                st.rerun()
            st.error("Training failed. Review the log below.")
            st.code(output[-12000:] or "No console output was returned.")
    else:
        st.warning(
            "Dataset not found at data/European_Bank_cleaned.csv. "
            "Upload the cleaned CSV to train the model."
        )
        uploaded = st.file_uploader("Upload European_Bank_cleaned.csv", type=["csv"])
        if uploaded is not None and st.button(
            "Save dataset and train model", type="primary", use_container_width=True
        ):
            DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            DATA_PATH.write_bytes(uploaded.getvalue())
            with st.spinner("Training four classifiers. This may take a few minutes..."):
                success, output = train_model()
            if success:
                st.success("Dataset accepted and model training completed.")
                with st.expander("Training log"):
                    st.code(output[-12000:] or "Training completed.")
                st.rerun()
            st.error("Training failed. Check the uploaded CSV columns.")
            st.code(output[-12000:] or "No console output was returned.")


st.sidebar.title("🏦 BankGuard AI")
st.sidebar.caption("Customer churn intelligence")
st.sidebar.divider()

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    show_setup_panel()
    st.stop()

try:
    model, metadata = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the saved model: {exc}")
    st.stop()

page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Customer risk predictor", "Model performance", "Feature importance"],
)
st.sidebar.divider()
st.sidebar.caption(f"Selected model: {metadata.get('model_name', 'Unknown')}")
st.sidebar.caption("Educational project — not a production banking decision system.")

st.title("Bank customer churn intelligence")
st.caption(
    "Explore churn patterns, estimate customer-level churn probability, "
    "and review held-out model performance."
)

if page == "Overview":
    st.subheader("Portfolio overview")
    if not DATA_PATH.exists():
        st.info(
            "The model is available, but the source dataset is not present. "
            "Add the cleaned CSV to the data folder to enable portfolio charts."
        )
    else:
        data = pd.read_csv(DATA_PATH)
        if "Exited" not in data.columns:
            st.error("The dataset does not contain the required Exited target column.")
            st.stop()
        total = len(data)
        churned = int(data["Exited"].sum())
        retained = total - churned
        rate = churned / total * 100 if total else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customers", f"{total:,}")
        c2.metric("Churned", f"{churned:,}")
        c3.metric("Retained", f"{retained:,}")
        c4.metric("Observed churn rate", f"{rate:.1f}%")

        left, right = st.columns(2)
        with left:
            outcome = pd.DataFrame(
                {"Customer outcome": ["Retained", "Churned"], "Customers": [retained, churned]}
            )
            fig = px.pie(outcome, names="Customer outcome", values="Customers",
                         hole=0.58, title="Observed churn distribution")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            if "Geography" in data.columns:
                geo = data.groupby("Geography", dropna=False)["Exited"].agg(["mean", "count"]).reset_index()
                geo["Churn rate (%)"] = geo["mean"] * 100
                fig = px.bar(geo, x="Geography", y="Churn rate (%)",
                             title="Observed churn rate by geography")
                st.plotly_chart(fig, use_container_width=True)
        if "Age" in data.columns:
            fig = px.histogram(data, x="Age", color="Exited", barmode="overlay",
                               opacity=0.65, nbins=30,
                               labels={"Exited": "Churned (1 = yes)"},
                               title="Age distribution by customer outcome")
            st.plotly_chart(fig, use_container_width=True)
    st.caption("Portfolio charts describe the dataset, not future churn forecasts.")

elif page == "Customer risk predictor":
    st.subheader("Individual customer risk score")
    st.write("Enter account and engagement attributes to estimate churn probability.")
    with st.form("customer_prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            credit_score = st.number_input("Credit score", 300, 850, 650, 1)
            geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
            gender = st.selectbox("Gender", ["Female", "Male"])
            age = st.number_input("Age", 18, 100, 40, 1)
        with col2:
            tenure = st.number_input("Tenure (years)", 0, 10, 5, 1)
            balance = st.number_input("Account balance", min_value=0.0, value=75000.0, step=1000.0)
            products = st.number_input("Number of products", 1, 4, 2, 1)
        with col3:
            has_card = st.selectbox("Has credit card", ["Yes", "No"])
            active = st.selectbox("Active member", ["Yes", "No"])
            salary = st.number_input("Estimated salary", min_value=0.0, value=80000.0, step=1000.0)
        submitted = st.form_submit_button("Calculate churn risk", type="primary", use_container_width=True)

    if submitted:
        customer = pd.DataFrame([{
            "CreditScore": credit_score, "Geography": geography, "Gender": gender,
            "Age": age, "Tenure": tenure, "Balance": balance,
            "NumOfProducts": products, "HasCrCard": 1 if has_card == "Yes" else 0,
            "IsActiveMember": 1 if active == "Yes" else 0,
            "EstimatedSalary": salary,
        }])
        probability = float(model.predict_proba(add_features(customer))[0, 1])
        band, emoji = risk_band(probability)
        st.divider()
        r1, r2 = st.columns([1, 2])
        with r1:
            st.metric("Estimated churn probability", f"{probability:.1%}")
            st.markdown(f"### {emoji} {band} risk")
        with r2:
            st.progress(probability, text=f"Model score: {probability:.1%}")
            st.write("This is a statistical estimate, not a guarantee that the customer will leave.")
        st.info(
            "Use the score only as an aid for human-reviewed retention outreach. "
            "Do not use it to make credit, pricing, or eligibility decisions."
        )

elif page == "Model performance":
    st.subheader("Held-out model comparison")
    st.write("Metrics are generated by train.py on its stratified test split.")
    if COMPARISON_PATH.exists():
        comparison = pd.read_csv(COMPARISON_PATH)
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        metric_columns = [
            c for c in ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
            if c in comparison.columns
        ]
        if metric_columns:
            default_index = metric_columns.index("ROC_AUC") if "ROC_AUC" in metric_columns else 0
            metric = st.selectbox("Compare metric", metric_columns, index=default_index)
            chart = comparison.sort_values(metric, ascending=True)
            fig = px.bar(chart, x=metric, y="Model", orientation="h",
                         title=f"Model comparison — {metric}")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Model comparison report not found. Run the training pipeline again.")

elif page == "Feature importance":
    st.subheader("Permutation feature importance")
    st.write(
        "Importance is measured by the decrease in held-out ROC-AUC after a feature is shuffled. "
        "Higher values indicate greater contribution to the model's ranking performance."
    )
    if IMPORTANCE_PATH.exists():
        importance = pd.read_csv(IMPORTANCE_PATH).sort_values("Importance_Mean", ascending=True)
        fig = px.bar(importance, x="Importance_Mean", y="Feature", orientation="h",
                     error_x="Importance_Std",
                     title="Permutation importance (mean ± standard deviation)")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(importance.sort_values("Importance_Mean", ascending=False),
                     use_container_width=True, hide_index=True)
    else:
        st.info("Feature-importance report not found. Run the training pipeline again.")
