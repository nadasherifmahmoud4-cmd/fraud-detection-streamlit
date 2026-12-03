import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "transaction_log.csv"
METRICS_FILE = ROOT / "model_metrics.csv"

FEATURES = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
st.set_page_config(page_title="Fraud Detection | ML Project", page_icon="💳", layout="wide")

st.markdown("""
<style>
.stApp {background: #0b1220;}
.block-container {padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1400px;}
[data-testid="stSidebar"] {background: #111c2f;}
[data-testid="stMetric"] {background: #142238; border: 1px solid #263954; padding: 15px; border-radius: 12px;}
div[data-testid="stMetric"] label, div[data-testid="stMetric"] [data-testid="stMetricValue"] {color: #f4f7fb;}
div[data-testid="stTabs"] button {font-weight: 600;}
.small-note {color: #a9b8cc; font-size: 0.9rem;}
.hero {padding: 1.1rem 1.3rem; border-radius: 16px; background: linear-gradient(115deg,#172b49,#142238); border: 1px solid #294263;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero">', unsafe_allow_html=True)
st.title("💳 Intelligent Credit Card Fraud Detection")
st.markdown("**ML-powered transaction risk scoring**  ·  Course deployment dashboard")
st.markdown('<p class="small-note">Analyze transactions, review potential fraud alerts, and compare trained models.</p>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

MODEL_DIR.mkdir(exist_ok=True)
model_paths = sorted(MODEL_DIR.glob("*.joblib"))

@st.cache_resource
def load_model(path):
    return joblib.load(path)

def read_threshold(model_name):
    cfg = MODEL_DIR / "threshold.json"
    if cfg.exists():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            return float(data.get(model_name, data.get("threshold", 0.5)))
        except Exception:
            pass
    return 0.5

def predict_fraud_probability(model, frame):
    if not hasattr(model, "predict_proba"):
        raise ValueError("Selected model must support predict_proba().")
    probs = model.predict_proba(frame)
    classes = list(getattr(model, "classes_", []))
    fraud_index = classes.index(1) if 1 in classes else 1
    return probs[:, fraud_index]

def load_log():
    if LOG_FILE.exists():
        try:
            return pd.read_csv(LOG_FILE)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

def save_rows(rows):
    df = pd.DataFrame(rows)
    df.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)

with st.sidebar:
    st.header("⚙️ Model settings")
    if model_paths:
        selected_path = st.selectbox("Active model", model_paths, format_func=lambda p: p.stem)
        threshold = read_threshold(selected_path.stem)
        st.metric("Fraud threshold", f"{threshold:.3f}")
        st.caption("Threshold is loaded from models/threshold.json when provided.")
    else:
        selected_path = None
        threshold = 0.5
        st.warning("No trained model loaded yet.")
        st.caption("The dashboard can be prepared now. Predictions become available after the team supplies a .joblib model.")
    st.divider()
    st.caption("Expected model inputs: Time, Amount, V1–V28")
    st.caption("Class mapping: 0 = Legitimate · 1 = Fraud")

log_df = load_log()
if not log_df.empty and "decision" in log_df.columns:
    fraud_count = int((log_df["decision"] == "Fraudulent").sum())
    legit_count = int((log_df["decision"] == "Legitimate").sum())
else:
    fraud_count = legit_count = 0
total_count = fraud_count + legit_count

overview, analyze, batch, performance, history = st.tabs([
    "📊 Overview", "🔎 Single transaction", "📂 Batch analysis",
    "🏆 Model comparison", "📋 History & alerts"
])

with overview:
    st.subheader("Deployment overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions analyzed", f"{total_count:,}")
    c2.metric("Fraud alerts", f"{fraud_count:,}")
    c3.metric("Legitimate", f"{legit_count:,}")
    c4.metric("Models available", f"{len(model_paths)}")
    st.caption("Transaction counters are based on analyses saved in this app. They are not pre-filled with invented results.")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### System workflow")
        st.markdown("""
        1. Receive transaction features  
        2. Apply the saved preprocessing pipeline  
        3. Estimate fraud probability  
        4. Compare probability with the selected threshold  
        5. Display the decision and record the result
        """)
    with right:
        st.markdown("#### Current deployment status")
        st.info("Dashboard is running locally.")
        if selected_path:
            st.success(f"Model loaded: **{selected_path.stem}**")
        else:
            st.warning("Waiting for the trained model files from the ML team.")
    if total_count:
        chart_data = pd.DataFrame({"Decision": ["Fraudulent", "Legitimate"], "Count": [fraud_count, legit_count]})
        fig = px.pie(chart_data, names="Decision", values="Count", hole=0.58,
                     title="Saved transaction decisions")
        fig.update_layout(paper_bgcolor="#0b1220", plot_bgcolor="#0b1220",
                          font_color="#f4f7fb", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.markdown('<p class="small-note">Charts will populate automatically after transactions are analyzed and saved.</p>', unsafe_allow_html=True)

with analyze:
    st.subheader("Analyze a single transaction")
    if not selected_path:
        st.warning("This section is ready, but prediction is locked until a trained model is added to the models folder.")
    else:
        try:
            model = load_model(selected_path)
            with st.form("single_form"):
                a, b = st.columns(2)
                time_value = a.number_input("Time", min_value=0.0, value=0.0)
                amount_value = b.number_input("Amount", min_value=0.0, value=100.0)
                with st.expander("PCA input features (V1–V28)", expanded=False):
                    st.caption("Enter a real dataset row for meaningful results. Zeroes are placeholders only.")
                    v = {}
                    cols = st.columns(4)
                    for i in range(1, 29):
                        v[f"V{i}"] = cols[(i-1) % 4].number_input(f"V{i}", value=0.0, format="%.6f", key=f"single_{i}")
                submitted = st.form_submit_button("Run fraud analysis", type="primary", use_container_width=True)
            if submitted:
                row = {"Time": time_value, "Amount": amount_value, **v}
                X = pd.DataFrame([row], columns=FEATURES)
                probability = float(predict_fraud_probability(model, X)[0])
                decision = "Fraudulent" if probability >= threshold else "Legitimate"
                x, y = st.columns(2)
                x.metric("Fraud probability", f"{probability:.2%}")
                y.metric("Decision", decision)
                st.progress(max(0.0, min(1.0, probability)))
                if decision == "Fraudulent":
                    st.error("🚨 Potential fraud detected — flag for review.")
                else:
                    st.success("✅ No fraud alert — transaction classified as legitimate.")
                st.session_state["pending_log"] = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "model": selected_path.stem, "amount": amount_value,
                    "fraud_probability": probability, "threshold": threshold,
                    "decision": decision
                }
            if "pending_log" in st.session_state:
                if st.button("Save this result to transaction history"):
                    save_rows([st.session_state.pop("pending_log")])
                    st.success("Result saved.")
                    st.rerun()
        except Exception as e:
            st.error(f"Model loading or prediction error: {e}")
            st.caption("Check the model file, preprocessing pipeline, and expected feature order.")

with batch:
    st.subheader("Batch transaction analysis")
    st.write("Upload a CSV containing all 30 required input columns.")
    st.download_button("Download CSV header template",
        data=(",".join(FEATURES) + "\n").encode("utf-8"),
        file_name="transaction_input_template.csv", mime="text/csv")
    if not selected_path:
        st.warning("Batch prediction will be enabled when a trained model is added.")
    else:
        uploaded = st.file_uploader("Choose transaction CSV", type=["csv"])
        if uploaded is not None:
            try:
                data = pd.read_csv(uploaded)
                missing = [f for f in FEATURES if f not in data.columns]
                if missing:
                    st.error("Missing columns: " + ", ".join(missing))
                elif data[FEATURES].isnull().any().any():
                    st.error("Required input columns contain missing values.")
                else:
                    if st.button("Analyze uploaded transactions", type="primary"):
                        model = load_model(selected_path)
                        probabilities = predict_fraud_probability(model, data[FEATURES])
                        results = data.copy()
                        results["Fraud_Probability"] = probabilities
                        results["Decision"] = ["Fraudulent" if p >= threshold else "Legitimate" for p in probabilities]
                        st.dataframe(results.head(100), use_container_width=True)
                        st.metric("Potential fraud alerts", int((results["Decision"] == "Fraudulent").sum()))
                        st.download_button("Download prediction results",
                            data=results.to_csv(index=False).encode("utf-8"),
                            file_name="fraud_predictions.csv", mime="text/csv")
                        now = datetime.now().isoformat(timespec="seconds")
                        save_rows([{
                            "timestamp": now, "model": selected_path.stem,
                            "amount": r["Amount"], "fraud_probability": r["Fraud_Probability"],
                            "threshold": threshold, "decision": r["Decision"]
                        } for _, r in results.iterrows()])
                        st.success("Batch results added to transaction history.")
            except Exception as e:
                st.error(f"Could not analyze this file: {e}")

with performance:
    st.subheader("Trained model performance comparison")
    st.write("This page will display the real evaluation results supplied by the ML team.")
    if METRICS_FILE.exists():
        metrics = pd.read_csv(METRICS_FILE)
        required = {"Model", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"}
        if required.issubset(metrics.columns):
            st.dataframe(metrics, use_container_width=True)
            metric_choice = st.selectbox("Metric to compare", ["Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"])
            fig = px.bar(metrics, x="Model", y=metric_choice, title=f"Model comparison — {metric_choice}")
            fig.update_layout(paper_bgcolor="#0b1220", plot_bgcolor="#0b1220",
                              font_color="#f4f7fb", yaxis_range=[0, 1])
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.error("model_metrics.csv exists but does not contain the required columns.")
            st.code("Model,Precision,Recall,F1,ROC_AUC,PR_AUC")
    else:
        st.info("No model_metrics.csv yet. This is intentional: real scores will be added after model evaluation.")
        st.code("Model,Precision,Recall,F1,ROC_AUC,PR_AUC\nLogistic Regression,,,,,\nRandom Forest,,,,,\nXGBoost,,,,,\nLightGBM,,,,,\nDeep Learning,,,,,", language="csv")

with history:
    st.subheader("Transaction history & fraud alerts")
    current = load_log()
    if current.empty:
        st.info("No saved transactions yet. Analyze a transaction and save the result to populate this page.")
    else:
        if "decision" in current:
            st.dataframe(current.sort_values("timestamp", ascending=False), use_container_width=True)
            st.download_button("Download transaction log",
                data=current.to_csv(index=False).encode("utf-8"),
                file_name="transaction_log.csv", mime="text/csv")
            alerts = current[current["decision"] == "Fraudulent"]
            st.markdown("#### Fraud alerts")
            if alerts.empty:
                st.success("No fraud alerts in the saved history.")
            else:
                st.dataframe(alerts.sort_values("timestamp", ascending=False), use_container_width=True)

st.divider()
st.caption("Academic prototype only. It is not connected to a real bank or payment gateway. Never enter real card numbers, CVVs, or personal payment details.")
