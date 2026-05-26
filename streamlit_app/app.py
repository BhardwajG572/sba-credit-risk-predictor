import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from prediction_pipeline import get_predictor
from config import (
    REPORTS_DIR, ARTIFACTS_DIR,
    HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD,
)

st.set_page_config(
    page_title="SBA Credit Risk Analyzer",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.risk-high   { background:#FCEBEB; color:#A32D2D; padding:12px 20px;
               border-radius:8px; font-size:22px; font-weight:600; text-align:center; }
.risk-medium { background:#FAEEDA; color:#854F0B; padding:12px 20px;
               border-radius:8px; font-size:22px; font-weight:600; text-align:center; }
.risk-low    { background:#EAF3DE; color:#3B6D11; padding:12px 20px;
               border-radius:8px; font-size:22px; font-weight:600; text-align:center; }
.metric-box  { background:#F1EFE8; border-radius:8px; padding:14px; text-align:center; }
.metric-val  { font-size:26px; font-weight:600; color:#185FA5; }
.metric-lbl  { font-size:12px; color:#5F5E5A; margin-top:2px; }
</style>
""", unsafe_allow_html=True)

SECTORS = [
    "Accommodation and food services",
    "Administrative and support and waste management",
    "Agriculture, forestry, fishing and hunting",
    "Arts, entertainment, and recreation",
    "Construction",
    "Educational services",
    "Finance and insurance",
    "Health care and social assistance",
    "Information",
    "Management of companies and enterprises",
    "Manufacturing",
    "Mining, quarrying, and oil and gas extraction",
    "Other services",
    "Professional, scientific, and technical services",
    "Public administration",
    "Real estate and rental and leasing",
    "Retail trade",
    "Transportation and warehousing",
    "Unknown / Undefined",
    "Utilities",
    "Wholesale trade",
]


@st.cache_resource
def load_predictor():
    return get_predictor()


def check_artifacts() -> bool:
    required = [
        ARTIFACTS_DIR / "model.pkl",
        ARTIFACTS_DIR / "encoder.pkl",
        ARTIFACTS_DIR / "scaler.pkl",
        ARTIFACTS_DIR / "feature_names.pkl",
    ]
    return all(p.exists() for p in required)


with st.sidebar:
    st.title("🏦 SBA Credit Risk")
    st.caption("XGBoost trained on 870k+ SBA loans")
    st.divider()
    page = st.radio(
        "Navigate",
        ["Single Prediction", "Batch Prediction", "Model Metrics", "SHAP Analysis"],
        label_visibility="collapsed",
    )
    st.divider()
    if check_artifacts():
        st.success("Model loaded", icon="✅")
    else:
        st.error("Run training_pipeline.py first", icon="❌")


# PAGE 1: Single Prediction

if page == "Single Prediction":
    st.title("Loan Default Risk Prediction")
    st.caption("Enter loan application details to get an instant risk assessment.")

    if not check_artifacts():
        st.error("Model artifacts not found. Run: python training_pipeline.py --data_path data/SBA_cleaned_new_dev.csv")
        st.stop()

    predictor = load_predictor()

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Loan Details")
            GrAppv    = st.number_input("Gross Amount Approved ($)", min_value=1000,  max_value=5000000, value=150000, step=1000)
            SBA_Appv  = st.number_input("SBA Guaranteed Amount ($)", min_value=500,   max_value=5000000, value=120000, step=1000)
            Term      = st.number_input("Loan Term (months)",        min_value=1,     max_value=480,     value=84)
            RevLineCr = st.selectbox("Revolving Line of Credit", ["N", "Y"])
            LowDoc    = st.selectbox("Low Documentation Loan",   ["N", "Y"])

        with col2:
            st.subheader("Business Details")
            NoEmp           = st.number_input("Number of Employees", min_value=0, max_value=10000, value=10)
            CreateJob       = st.number_input("Jobs to be Created",  min_value=0, max_value=1000,  value=2)
            NewExist        = st.selectbox("Business Type",       ["Existing_business", "New_business"])
            FranchiseStatus = st.selectbox("Franchise Status",    ["No Franchise", "Franchise"])
            Sector_Name     = st.selectbox("Industry Sector",     SECTORS, index=SECTORS.index("Retail trade"))

        with col3:
            st.subheader("Location")
            State      = st.text_input("State Code (e.g. CA, TX)", value="CA", max_chars=2).upper()
            UrbanRural = st.selectbox("Location Type", ["Urban", "Rural", "Undefined"])

        submitted = st.form_submit_button("Predict Risk", use_container_width=True, type="primary")

    if submitted:
        if SBA_Appv > GrAppv:
            st.error("SBA guaranteed amount cannot exceed gross approved amount.")
            st.stop()
        if len(State) != 2:
            st.error("State must be a 2-letter code (e.g. CA, TX, NY)")
            st.stop()

        input_data = {
            "NoEmp": NoEmp, "CreateJob": CreateJob,
            "GrAppv": GrAppv, "SBA_Appv": SBA_Appv, "Term": Term,
            "NewExist": NewExist, "FranchiseStatus": FranchiseStatus,
            "Sector_Name": Sector_Name,
            "UrbanRural": UrbanRural, "RevLineCr": RevLineCr,
            "LowDoc": LowDoc, "State": State,
        }

        with st.spinner("Calculating risk..."):
            result = predictor.predict(input_data)

        st.divider()

        col_r1, col_r2, col_r3 = st.columns(3)

        with col_r1:
            label = result["risk_label"]
            css   = {"High Risk": "risk-high", "Medium Risk": "risk-medium", "Low Risk": "risk-low"}.get(label, "risk-low")
            st.markdown(f'<div class="{css}">{label}</div>', unsafe_allow_html=True)

        with col_r2:
            prob = result["default_probability"]
            st.markdown(
                f'<div class="metric-box">'
                f'<div class="metric-val">{prob*100:.1f}%</div>'
                f'<div class="metric-lbl">Default Probability</div>'
                f'</div>', unsafe_allow_html=True
            )

        with col_r3:
            verdict = "Default" if result["prediction"] == 1 else "Paid in Full"
            st.markdown(
                f'<div class="metric-box">'
                f'<div class="metric-val">{"⚠️" if result["prediction"] else "✅"}</div>'
                f'<div class="metric-lbl">Prediction: {verdict}</div>'
                f'</div>', unsafe_allow_html=True
            )

        st.divider()
        st.subheader("Default Probability")
        fig, ax = plt.subplots(figsize=(8, 0.8))
        color = "#E24B4A" if prob >= HIGH_RISK_THRESHOLD else \
                "#EF9F27" if prob >= MEDIUM_RISK_THRESHOLD else "#639922"
        ax.barh([""], [prob],        color=color,    height=0.5)
        ax.barh([""], [1 - prob],    left=[prob],    color="#E8E6DF", height=0.5)
        ax.set_xlim(0, 1)
        ax.axvline(HIGH_RISK_THRESHOLD,   color="#A32D2D", linestyle="--", linewidth=1, alpha=0.6)
        ax.axvline(MEDIUM_RISK_THRESHOLD, color="#854F0B", linestyle="--", linewidth=1, alpha=0.6)
        ax.text(HIGH_RISK_THRESHOLD,   0.55, "High", fontsize=8, color="#A32D2D", ha="center")
        ax.text(MEDIUM_RISK_THRESHOLD, 0.55, "Med",  fontsize=8, color="#854F0B", ha="center")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9)
        ax.set_yticks([])
        ax.spines[["top","right","left"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.subheader("Why this prediction? (SHAP explanation)")
        st.caption("Positive = pushes toward default. Negative = pushes toward paid.")

        drivers  = result["top_risk_drivers"]
        features = list(drivers.keys())
        values   = list(drivers.values())

        fig2, ax2 = plt.subplots(figsize=(8, 3))
        colors = ["#E24B4A" if v > 0 else "#639922" for v in values]
        bars   = ax2.barh(features[::-1], values[::-1], color=colors[::-1], height=0.5)
        ax2.axvline(0, color="#888", linewidth=0.8)
        ax2.set_xlabel("SHAP value", fontsize=10)
        for bar, val in zip(bars, values[::-1]):
            ax2.text(
                val + (0.002 if val >= 0 else -0.002),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.4f}", va="center",
                ha="left" if val >= 0 else "right", fontsize=9,
            )
        ax2.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

        with st.expander("Raw prediction output (JSON)"):
            st.json(result)


# PAGE 2: Batch Prediction

elif page == "Batch Prediction":
    st.title("Batch Prediction")
    st.caption("Upload a CSV with multiple loan applications.")

    if not check_artifacts():
        st.error("Run training_pipeline.py first.")
        st.stop()

    predictor = load_predictor()

    st.info("""
**Required columns:**
NoEmp, CreateJob, GrAppv, SBA_Appv, Term,
NewExist, FranchiseStatus, Sector_Name,
UrbanRural, RevLineCr, LowDoc, State
    """)

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df_input = pd.read_csv(uploaded)
        st.write(f"Loaded {len(df_input):,} rows")
        st.dataframe(df_input.head(5))

        required_cols = [
            "NoEmp","CreateJob","GrAppv","SBA_Appv","Term",
            "NewExist","FranchiseStatus","Sector_Name",
            "UrbanRural","RevLineCr","LowDoc","State"
        ]
        missing = [c for c in required_cols if c not in df_input.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
            st.stop()

        if st.button("Run Batch Prediction", type="primary"):
            results  = []
            progress = st.progress(0)
            for i, row in df_input.iterrows():
                try:
                    r = predictor.predict(row.to_dict())
                    results.append({
                        "prediction"         : r["prediction"],
                        "default_probability": r["default_probability"],
                        "risk_label"         : r["risk_label"],
                    })
                except Exception as e:
                    results.append({"prediction":-1,"default_probability":-1,"risk_label":f"Error: {e}"})
                progress.progress((i + 1) / len(df_input))

            df_out = pd.concat([df_input.reset_index(drop=True), pd.DataFrame(results)], axis=1)
            st.success(f"Scored {len(df_out):,} loans")

            c1, c2, c3 = st.columns(3)
            c1.metric("High Risk",   (df_out["risk_label"] == "High Risk").sum())
            c2.metric("Medium Risk", (df_out["risk_label"] == "Medium Risk").sum())
            c3.metric("Low Risk",    (df_out["risk_label"] == "Low Risk").sum())

            st.dataframe(df_out)
            st.download_button("Download Results", df_out.to_csv(index=False), "sba_predictions.csv", "text/csv")


# PAGE 3: Model Metrics

elif page == "Model Metrics":
    st.title("Model Performance")

    if not check_artifacts():
        st.error("Artifacts not found.")
        st.stop()

    st.info("Metrics on held-out test set (20% of data, ~174k rows). Primary metric: **Recall** on defaults.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Recall",    "0.779", help="78% of actual defaults caught")
    col2.metric("Precision", "0.311", help="31% of flagged loans actually defaulted")
    col3.metric("F1 Score",  "0.444")
    col4.metric("ROC AUC",   "0.772")

    st.divider()
    st.subheader("Model Configuration")
    st.code("""
XGBoost Classifier:
  n_estimators     : 100
  learning_rate    : 0.1
  max_depth        : 6
  scale_pos_weight : 4.60  (paid/default ratio — cost-sensitive)
  eval_metric      : logloss

Training data (after ApprovalFY <= 2010 filter):
  Total  : 871,254 rows
  Train  : 697,003 (80%, stratified)
  Test   : 174,251 (20%, stratified)
  Class 0 (Paid)    : 82%
  Class 1 (Default) : 18%

Features (31 total):
  State (target encoded), NoEmp, CreateJob
  SBA_Guarantee_Ratio, Is_Real_Estate_Backed
  Is_Startup, Is_Franchise, Is_RevLineCr, Is_LowDoc
  UrbanRural_Undefined, UrbanRural_Urban
  20 x Sector dummies
    """)


# Page 4: SHAP Analysis


elif page == "SHAP Analysis":
    st.title("SHAP Feature Importance")
    st.caption("Which features drive the model's predictions across the test set.")

    shap_path = REPORTS_DIR / "shap_summary.png"

    if shap_path.exists():
        st.image(str(shap_path), use_column_width=True)
        st.caption(
            "Each dot = one loan. Color = feature value (red=high, blue=low). "
            "X-axis = SHAP value. Features sorted by mean absolute impact."
        )
    else:
        st.warning("SHAP plot not found. Run training_pipeline.py to generate it.")

    st.divider()
    st.subheader("How to read this chart")
    st.markdown("""
- **Positive SHAP** = feature pushed toward default
- **Negative SHAP** = feature pushed toward paid
- **Top feature** = most impactful on average
- **Wide spread** = feature has variable impact depending on its value
    """)
