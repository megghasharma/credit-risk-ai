"""
Credit Risk Scoring Dashboard
=============================
Streamlit app for exploring the synthetic loan data, scoring one application
with the trained model, and generating a plain-English explanation.

Run from the repository root: streamlit run src/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle, json
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ai_explainer import explain_decision  # noqa: E402
from features import PURPOSES, SECTORS, engineer  # noqa: E402

st.set_page_config(page_title="Credit Risk AI", page_icon="🏦", layout="wide")

@st.cache_resource
def load_artifacts():
    base = Path(__file__).parent / "artifacts"
    if not base.exists(): base = Path("src/artifacts")
    # model.pkl is a fitted scikit-learn estimator (a scaler + model pipeline
    # for logistic regression); it takes the raw feature columns.
    with open(base / "model.pkl", "rb") as f: model = pickle.load(f)
    with open(base / "features.json") as f: features = json.load(f)
    with open(base / "metrics.json") as f: metrics = json.load(f)
    with open(base / "model_info.json") as f: info = json.load(f)
    return model, features, metrics, info

@st.cache_data
def load_data():
    for p in ["data/loan_applications.csv", "../data/loan_applications.csv"]:
        if Path(p).exists(): return pd.read_csv(p)
    return None

model, feature_cols, metrics, model_info = load_artifacts()
df = load_data()

page = st.sidebar.radio("Navigation", ["Portfolio Overview", "Score Application", "AI Decision Report", "Model Performance"])

if page == "Portfolio Overview":
    st.title("Credit Risk Portfolio Dashboard")
    st.markdown("1,500 synthetic small-business loan applications. No real applicant data is used.")

    if df is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Applications", f"{len(df):,}")
        c2.metric("Default Rate", f"{df['defaulted'].mean():.1%}")
        c3.metric("Avg Credit Score", f"{df['credit_score'].mean():.0f}")
        c4.metric("Avg Loan Size", f"£{df['loan_amount_gbp'].mean():,.0f}")

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Default Rate by Sector")
            sec = df.groupby("business_sector")["defaulted"].mean().sort_values(ascending=True).reset_index()
            sec.columns = ["Sector", "Default Rate"]
            fig = px.bar(sec, x="Default Rate", y="Sector", orientation="h",
                         color="Default Rate", color_continuous_scale="RdYlGn_r")
            fig.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")

        with col2:
            st.subheader("Default Rate by Loan Purpose")
            purp = df.groupby("loan_purpose")["defaulted"].mean().sort_values(ascending=True).reset_index()
            purp.columns = ["Purpose", "Default Rate"]
            fig2 = px.bar(purp, x="Default Rate", y="Purpose", orientation="h",
                          color="Default Rate", color_continuous_scale="RdYlGn_r")
            fig2.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig2, width="stretch")

        col3, col4 = st.columns(2)
        with col3:
            st.subheader("Credit Score Distribution")
            fig3 = px.histogram(df, x="credit_score", color="defaulted", barmode="overlay", nbins=40,
                                color_discrete_map={0: "#2ecc71", 1: "#e74c3c"})
            fig3.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig3, width="stretch")

        with col4:
            st.subheader("Risk Band in the Data")
            st.caption("Set by the data generator from its own default probability, not by the model.")
            risk_ct = df["risk_rating"].value_counts().reset_index()
            risk_ct.columns = ["Rating", "Count"]
            fig4 = px.pie(risk_ct, names="Rating", values="Count",
                          color="Rating", color_discrete_map={"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"})
            fig4.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig4, width="stretch")

elif page == "Score Application":
    st.title("Score Loan Application")

    with st.form("score_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            income = st.number_input("Annual Income (£)", 10000, 5000000, 60000, step=5000)
            loan_amt = st.number_input("Loan Amount (£)", 5000, 10000000, 100000, step=5000)
            credit = st.slider("Credit Score", 300, 850, 680)
            dti = st.slider("Debt-to-Income Ratio", 0.0, 0.6, 0.25, 0.01)
            ltv = st.slider("Loan-to-Value", 0.0, 1.0, 0.25, 0.01)
        with c2:
            emp_years = st.number_input("Employment Years", 0.5, 35.0, 5.0, 0.5)
            credit_lines = st.number_input("Credit Lines", 0, 20, 4)
            delinq = st.number_input("Delinquencies (2y)", 0, 10, 0)
            mortgage = st.selectbox("Has Mortgage", ["No", "Yes"])
        with c3:
            collateral = st.slider("Collateral Coverage", 0.0, 1.5, 0.8, 0.05)
            yib = st.number_input("Years in Business", 1, 50, 5)
            purpose = st.selectbox("Loan Purpose", PURPOSES)
            sector = st.selectbox("Business Sector", SECTORS)

        submitted = st.form_submit_button("Score Application", width="stretch")

    if submitted:
        app = {
            "annual_income_gbp": income, "loan_amount_gbp": loan_amt,
            "loan_to_value": ltv, "credit_score": credit,
            "debt_to_income": dti, "employment_years": emp_years,
            "num_credit_lines": credit_lines, "delinquencies_2y": delinq,
            "has_mortgage": 1 if mortgage == "Yes" else 0,
            "collateral_coverage": collateral, "years_in_business": yib,
            "loan_purpose": purpose, "business_sector": sector,
        }
        # Same feature engineering as training (src/features.py)
        X_in = engineer(pd.DataFrame([app]))[feature_cols]
        prob = float(model.predict_proba(X_in)[0][1])
        risk = "HIGH" if prob > 0.6 else "MEDIUM" if prob > 0.3 else "LOW"

        st.markdown("---")
        rc1, rc2 = st.columns([1, 2])
        with rc1:
            color = "#e74c3c" if risk == "HIGH" else "#f39c12" if risk == "MEDIUM" else "#2ecc71"
            st.metric("Default Probability", f"{prob:.1%}")
            st.metric("Risk Rating", f"{'🔴' if risk=='HIGH' else '🟡' if risk=='MEDIUM' else '🟢'} {risk}")
        with rc2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=prob * 100,
                title={"text": "Credit Risk Score"},
                gauge={"axis": {"range": [0, 100]},
                       "bar": {"color": color},
                       "steps": [{"range": [0, 30], "color": "#d5f5e3"},
                                 {"range": [30, 60], "color": "#fdebd0"},
                                 {"range": [60, 100], "color": "#fadbd8"}]}))
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, width="stretch")

        st.session_state["last_app"] = app
        st.session_state["last_prob"] = prob

elif page == "AI Decision Report":
    st.title("AI Credit Decision Report")
    st.markdown("A plain-English explanation of the last scored application. With `ANTHROPIC_API_KEY` set it "
                "comes from Claude; otherwise from simple rules. This is a demo on synthetic data, not a "
                "lending decision system, and it has not been checked against any regulatory standard.")

    if "last_app" not in st.session_state:
        st.info("Score an application first, then return here for the AI decision report.")
    else:
        app = st.session_state["last_app"]
        prob = st.session_state["last_prob"]

        if st.button("Generate AI Decision Report", width="stretch"):
            with st.spinner("Analysing application..."):
                result = explain_decision(app, prob)

            if result.get("error"):
                st.warning(result["error"])
            st.caption("Source: " + ("Claude API" if result["source"] == "claude" else "rule-based fallback"))
            rec = result["recommendation"]
            colour = "red" if "DECLINE" in rec else "orange" if "CONDITIONS" in rec else "green"
            st.markdown(f"### Suggested recommendation: :{colour}[{rec}]")

            st.subheader("Decision Summary")
            st.write(result["decision_summary"])

            st.subheader("Key Risk Factors")
            for rf in result["risk_factors"]:
                sev_icon = "🔴" if rf["severity"] == "High" else "🟡" if rf["severity"] == "Medium" else "🟢"
                with st.expander(f"{sev_icon} {rf['factor']} ({rf['severity']})", expanded=True):
                    st.write(rf["detail"])

            st.subheader("Conditions / Mitigations")
            for c in result["conditions"]:
                st.markdown(f"• {c}")

elif page == "Model Performance":
    st.title("Model Performance")
    selected = model_info["selected_model"]
    st.markdown(f"Deployed model: **{selected}**, chosen by {model_info['selected_by']}. "
                "Test figures are on a held-out 20% of applications (300, of which 41 defaulted), "
                "so they move a lot with a few cases.")

    for name, m in metrics.items():
        label = f"**{name}**: test ROC-AUC {m['roc_auc']:.4f}" + (" (deployed)" if name == selected else "")
        with st.expander(label, expanded=(name == selected)):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test ROC-AUC", f"{m['roc_auc']:.4f}")
            c2.metric("CV ROC-AUC", f"{m['cv_mean']:.4f} ± {m['cv_std']:.4f}")
            c3.metric("Defaults in top 10% by risk", f"{m['top10_capture']:.1%}")
            c4.metric("Defaults in top 20% by risk", f"{m['top20_capture']:.1%}")

            if "confusion" in m:
                cm = np.array(m["confusion"])
                fig = px.imshow(cm, text_auto=True, x=["Good", "Default"], y=["Good", "Default"],
                                labels=dict(x="Predicted", y="Actual"), color_continuous_scale="Blues")
                fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig, width="stretch")

    fi = pd.DataFrame(model_info["feature_importance"])
    if not fi.empty:
        st.subheader(f"Feature Weights ({selected})")
        st.caption(f"{fi['kind'].iloc[0].capitalize()}s. For logistic regression, positive values raise "
                   "predicted risk. Related features share weight, so read them together.")
        fig = px.bar(fi.head(12), x="value", y="feature", orientation="h")
        fig.update_layout(height=400, yaxis={"autorange": "reversed"}, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

st.sidebar.markdown("---")
st.sidebar.markdown("Built by **Megha Sharma**")
st.sidebar.markdown("MSc Management (Business Analytics), Swansea University")
