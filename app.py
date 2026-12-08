import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "transaction_log.csv"
METRICS_FILE = ROOT / "model_metrics.csv"

# الأعمدة الخام للواجهة وملف الـ CSV
RAW_FEATURES = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]

# الأعمدة والترتيب الفعلي للـ Scaler والموديل
SCALER_COLS = ['Time', 'Amount', 'Hour', 'Log_Amount']
MODEL_COLS = [
    'V17', 'V14', 'V12', 'V10', 'V3', 'V16', 'V7', 'V18',
    'V9', 'V1', 'V5', 'V2', 'V4', 'V11', 'V19', 'Hour',
    'Amount', 'Log_Amount', 'Time', 'V8', 'V28', 'V6', 'V27', 'V21'
]

# تعريف معمارية الشبكة العصبية (PyTorch DNN) مطابقة للنوتبوك
class FraudDNN(nn.Module):
    def __init__(self, input_size=24):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)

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
st.markdown("**ML & Deep Learning transaction risk scoring**  ·  Course deployment dashboard")
st.markdown('<p class="small-note">Analyze transactions, review potential fraud alerts, and compare trained models.</p>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

MODEL_DIR.mkdir(exist_ok=True)

all_files = sorted(
    list(MODEL_DIR.glob("*.joblib"))
    + list(MODEL_DIR.glob("*.pkl"))
    + list(MODEL_DIR.glob("*.pth"))
)
model_paths = [p for p in all_files if "scaler" not in p.stem.lower()]
scaler_paths = [p for p in all_files if "scaler" in p.stem.lower()]

@st.cache_resource
def load_artifact(path):
    if path.suffix.lower() == ".pth":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            in_size = int(checkpoint.get("input_size", len(MODEL_COLS)))
            dnn_th = float(checkpoint.get("threshold", 0.5))
            state_dict = checkpoint["state_dict"]
        else:
            in_size = len(MODEL_COLS)
            dnn_th = 0.5
            state_dict = checkpoint
        net = FraudDNN(input_size=in_size)
        net.load_state_dict(state_dict)
        net.eval()
        return {"type": "torch", "model": net, "threshold": dnn_th}
    return joblib.load(path)

def preprocess_features(frame, scaler_obj=None):
    df = frame.copy()
    if "Hour" not in df.columns:
        df["Hour"] = (df["Time"] / 3600.0) % 24.0
    if "Log_Amount" not in df.columns:
        df["Log_Amount"] = np.log1p(df["Amount"].clip(lower=0))
    if scaler_obj is not None:
        df[SCALER_COLS] = scaler_obj.transform(df[SCALER_COLS])
    return df[MODEL_COLS]

def read_threshold(model_path, fallback=0.5):
    if model_path.suffix.lower() == ".pth":
        try:
            artifact = load_artifact(model_path)
            return float(artifact.get("threshold", fallback))
        except Exception:
            pass
    cfg = MODEL_DIR / "threshold.json"
    if cfg.exists():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            return float(data.get(model_path.stem, data.get("threshold", fallback)))
        except Exception:
            pass
    return fallback

def predict_fraud_probability(model_artifact, frame, scaler_obj=None):
    # دعم موديل PyTorch DNN
    if isinstance(model_artifact, dict) and model_artifact.get("type") == "torch":
        net = model_artifact["model"]
        X_ready = preprocess_features(frame, scaler_obj)
        tensor_x = torch.tensor(X_ready.to_numpy(dtype=np.float32), dtype=torch.float32)
        with torch.no_grad():
            logits = net(tensor_x)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
        return probs

    # دعم موديلات Scikit-Learn / XGBoost / LightGBM
    if not hasattr(model_artifact, "predict_proba"):
        raise ValueError("Selected model must support predict_proba().")
    expected_n = getattr(model_artifact, "n_features_in_", len(MODEL_COLS))
    if expected_n == len(MODEL_COLS):
        X_ready = preprocess_features(frame, scaler_obj)
    else:
        X_ready = frame[RAW_FEATURES]
    probs = model_artifact.predict_proba(X_ready)
    classes = list(getattr(model_artifact, "classes_", []))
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

active_scaler = load_artifact(scaler_paths[0]) if scaler_paths else None

# جعل LightGBM_Tuned هو الاختيار الافتراضي في القائمة لو موجود
default_idx = 0
for idx, p in enumerate(model_paths):
    if "lightgbm" in p.stem.lower() or "best" in p.stem.lower():
        default_idx = idx
        break

with st.sidebar:
    st.header("⚙️ Model settings")
    if model_paths:
        selected_path = st.selectbox("Primary (Best) model", model_paths, index=default_idx, format_func=lambda p: p.stem)
        default_th = read_threshold(selected_path)
        threshold = st.slider("Primary model threshold", min_value=0.05, max_value=0.95, value=float(round(default_th, 2)), step=0.01)
        st.metric("Active threshold", f"{threshold:.2f}")
    else:
        selected_path = None
        threshold = 0.5
        st.warning("No trained model loaded yet.")
        st.caption("Place your model (.pkl, .joblib, .pth) and scaler next to app.py.")
    
    if active_scaler is not None:
        st.success(f"Scaler loaded: {scaler_paths[0].name}")
    else:
        st.warning("Scaler file not found (expected *scaler*.pkl or .joblib).")
        
    st.divider()
    st.caption("Pipeline: Feature Engineering (Hour, Log_Amount) → RobustScaler → 24 Selected Features")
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
    st.caption("Transaction counters are based on analyses saved in this app.")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### System workflow")
        st.markdown("""
1. Receive transaction features (`Time`, `Amount`, `V1–V28`)  
2. Compute engineered features (`Hour`, `Log_Amount`)  
3. Apply saved `RobustScaler` and select top 24 features  
4. Score transaction via primary model & compare all deployed ML/DL models  
5. Compare probabilities with thresholds and log decision
        """)
    with right:
        st.markdown("#### Current deployment status")
        st.info("Dashboard is live and connected.")
        if selected_path:
            st.success(f"Primary model: **{selected_path.stem}** ({len(model_paths)} models loaded)")
        else:
            st.warning("Waiting for the trained model files.")
    if total_count:
        chart_data = pd.DataFrame({"Decision": ["Fraudulent", "Legitimate"], "Count": [fraud_count, legit_count]})
        fig = px.pie(chart_data, names="Decision", values="Count", hole=0.58,
                     title="Saved transaction decisions",
                     color="Decision", color_discrete_map={"Fraudulent": "#ef4444", "Legitimate": "#10b981"})
        fig.update_layout(paper_bgcolor="#0b1220", plot_bgcolor="#0b1220",
                          font_color="#f4f7fb", legend_title_text="")
        st.plotly_chart(fig, width="stretch")
    else:
        st.markdown('<p class="small-note">Charts will populate automatically after transactions are analyzed and saved.</p>', unsafe_allow_html=True)

with analyze:
    st.subheader("Analyze a single transaction")
    if not selected_path:
        st.warning("This section is ready, but prediction is locked until a trained model is added.")
    else:
        normal_preset = {
            "Time": 40000.0, "Amount": 25.50,
            "V1": -0.42, "V2": 0.95, "V3": 1.15, "V4": -0.10, "V5": 0.25,
            "V6": -0.35, "V7": 0.60, "V8": 0.12, "V9": -0.20, "V10": 0.05,
            "V11": 0.45, "V12": 0.30, "V14": 0.18, "V16": 0.22, "V17": -0.15,
            "V18": 0.08, "V19": -0.12, "V21": -0.05, "V27": 0.02, "V28": 0.01
        }

        fraud_preset = {
            "Time": 406.0, "Amount": 0.00,
            "V1": -2.312227, "V2": 1.951992, "V3": -1.609851, "V4": 3.997906,
            "V5": -0.522188, "V6": -1.426545, "V7": -2.537387, "V8": 1.391657,
            "V9": -2.770089, "V10": -2.772272, "V11": 3.202033, "V12": -2.899907,
            "V14": -4.289254, "V16": -1.140747, "V17": -2.830056, "V18": -0.016822,
            "V19": 0.416956, "V21": 0.517232, "V27": 0.261145, "V28": -0.143276
        }

        def apply_preset(preset_dict):
            st.session_state["single_time"] = float(preset_dict.get("Time", 0.0))
            st.session_state["single_amount"] = float(preset_dict.get("Amount", 0.0))
            for i in range(1, 29):
                st.session_state[f"single_{i}"] = float(preset_dict.get(f"V{i}", 0.0))

        if "single_time" not in st.session_state:
            apply_preset(normal_preset)

        p1, p2, _ = st.columns([1, 1, 2])
        if p1.button("✅ Load Normal sample", width="stretch"):
            apply_preset(normal_preset)
            st.rerun()
        if p2.button("🚨 Load Fraud sample", width="stretch"):
            apply_preset(fraud_preset)
            st.rerun()

        try:
            with st.form("single_form"):
                a, b = st.columns(2)
                time_value = a.number_input("Time", min_value=0.0, key="single_time")
                amount_value = b.number_input("Amount", min_value=0.0, key="single_amount")
                with st.expander("PCA input features (V1–V28)", expanded=False):
                    st.caption("Edit individual V features or use the quick sample buttons above.")
                    v = {}
                    cols = st.columns(4)
                    for i in range(1, 29):
                        key_name = f"V{i}"
                        v[key_name] = cols[(i - 1) % 4].number_input(
                            key_name, format="%.6f", key=f"single_{i}"
                        )
                submitted = st.form_submit_button("Run fraud analysis", type="primary", width="stretch")

            if submitted:
                row = {"Time": time_value, "Amount": amount_value, **v}
                X = pd.DataFrame([row], columns=RAW_FEATURES)

                comparison_rows = []
                for m_path in model_paths:
                    m_obj = load_artifact(m_path)
                    m_th = threshold if m_path == selected_path else read_threshold(m_path, fallback=0.5)
                    prob = float(predict_fraud_probability(m_obj, X, active_scaler)[0])
                    dec = "Fraudulent" if prob >= m_th else "Legitimate"
                    comparison_rows.append({
                        "Model": m_path.stem,
                        "Role": "⭐ Primary" if m_path == selected_path else "Comparison",
                        "Fraud Probability": f"{prob:.2%}",
                        "Raw_Prob": prob,
                        "Threshold": round(m_th, 4),
                        "Decision": dec
                    })

                comp_df = pd.DataFrame(comparison_rows)

                primary_row = comp_df[comp_df["Model"] == selected_path.stem].iloc[0]
                probability = float(primary_row["Raw_Prob"])
                decision = primary_row["Decision"]
                fraud_votes = int((comp_df["Decision"] == "Fraudulent").sum())

                x, y, z = st.columns(3)
                x.metric(f"Fraud probability ({selected_path.stem})", f"{probability:.2%}")
                y.metric("Primary Decision", decision)
                z.metric("Models Consensus (Fraud)", f"{fraud_votes} / {len(comp_df)}")

                st.progress(max(0.0, min(1.0, probability)))
                if decision == "Fraudulent":
                    st.error("🚨 Potential fraud detected — flag for review.")
                else:
                    st.success("✅ No fraud alert — transaction classified as legitimate.")

                if len(comp_df) > 1:
                    st.markdown("#### 🔄 Cross-model comparison for this transaction")
                    st.dataframe(comp_df.drop(columns=["Raw_Prob"]), width="stretch", hide_index=True)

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

with batch:
    st.subheader("Batch transaction analysis")
    st.write("Upload a CSV containing the required transaction columns (`Time`, `Amount`, `V1–V28`).")
    st.download_button("Download CSV header template",
        data=(",".join(RAW_FEATURES) + "\n").encode("utf-8"),
        file_name="transaction_input_template.csv", mime="text/csv")
    if not selected_path:
        st.warning("Batch prediction will be enabled when a trained model is added.")
    else:
        uploaded = st.file_uploader("Choose transaction CSV", type=["csv"])
        if uploaded is not None:
            try:
                data = pd.read_csv(uploaded)
                required_batch = [c for c in MODEL_COLS if c not in ["Hour", "Log_Amount"]]
                missing = [f for f in required_batch if f not in data.columns]
                if missing:
                    st.error("Missing columns: " + ", ".join(missing))
                elif data[required_batch].isnull().any().any():
                    st.error("Required input columns contain missing values.")
                else:
                    if st.button("Analyze uploaded transactions", type="primary"):
                        results = data.copy()
                        batch_summary = []

                        for m_path in model_paths:
                            m_obj = load_artifact(m_path)
                            m_th = threshold if m_path == selected_path else read_threshold(m_path, fallback=0.5)
                            probs = predict_fraud_probability(m_obj, data, active_scaler)
                            decs = ["Fraudulent" if p >= m_th else "Legitimate" for p in probs]

                            results[f"{m_path.stem}_Prob"] = probs
                            results[f"{m_path.stem}_Decision"] = decs

                            f_cnt = sum(1 for d in decs if d == "Fraudulent")
                            l_cnt = len(decs) - f_cnt
                            batch_summary.append({
                                "Model": m_path.stem,
                                "Role": "⭐ Primary" if m_path == selected_path else "Comparison",
                                "Threshold": round(m_th, 4),
                                "Fraud Alerts": f_cnt,
                                "Legitimate": l_cnt,
                                "Fraud Rate": f"{(f_cnt / len(decs)):.2%}" if len(decs) else "0.00%",
                                "Avg Fraud Prob": f"{float(np.mean(probs)):.2%}"
                            })

                        active_prob_col = f"{selected_path.stem}_Prob"
                        active_dec_col = f"{selected_path.stem}_Decision"

                        st.metric(
                            f"Potential fraud alerts ({selected_path.stem})",
                            int((results[active_dec_col] == "Fraudulent").sum())
                        )

                        if len(batch_summary) > 1:
                            st.markdown("#### 🔄 Cross-model batch comparison")
                            st.dataframe(pd.DataFrame(batch_summary), width="stretch", hide_index=True)

                        st.markdown("#### Transaction-level predictions (first 100 rows)")
                        st.dataframe(results.head(100), width="stretch")

                        st.download_button("Download prediction results (all models)",
                            data=results.to_csv(index=False).encode("utf-8"),
                            file_name="fraud_predictions_all_models.csv", mime="text/csv")
                        now = datetime.now().isoformat(timespec="seconds")
                        save_rows([{
                            "timestamp": now, "model": selected_path.stem,
                            "amount": r["Amount"], "fraud_probability": r[active_prob_col],
                            "threshold": threshold, "decision": r[active_dec_col]
                        } for _, r in results.iterrows()])
                        st.success("Batch results added to transaction history.")
            except Exception as e:
                st.error(f"Could not analyze this file: {e}")

with performance:
    st.subheader("Trained model performance comparison")
    if METRICS_FILE.exists():
        metrics = pd.read_csv(METRICS_FILE)
    else:
        metrics = pd.DataFrame({
            "Model": [
                "Logistic Regression", "Random Forest", "XGBoost",
                "XGBoost Tuned", "LightGBM", "LightGBM Tuned", "DNN"
            ],
            "Accuracy": [0.9992, 0.9995, 0.9995, 0.9996, 0.9947, 0.9996, 0.9994],
            "Precision": [0.8657, 0.9583, 0.9000, 0.9605, 0.1605, 0.9615, 0.8539],
            "Recall": [0.6105, 0.7263, 0.7579, 0.7684, 0.5053, 0.7895, 0.8000],
            "F1": [0.7160, 0.8263, 0.8229, 0.8538, 0.2437, 0.8671, 0.8261],
            "ROC_AUC": [0.9644, 0.9408, 0.9398, 0.9822, 0.7017, 0.9793, 0.9663],
            "AUPRC": [0.7337, 0.8426, 0.8109, 0.8559, 0.1658, 0.8604, 0.7370]
        })

    st.dataframe(metrics, width="stretch")
    st.success("🏆 **Best Overall Model:** `LightGBM Tuned` achieved the highest **F1-Score (0.8671)**, **AUPRC (0.8604)**, and **Precision (0.9615)**.")
    
    available_metrics = [c for c in ["F1", "AUPRC", "Precision", "Recall", "ROC_AUC", "Accuracy"] if c in metrics.columns]
    metric_choice = st.selectbox("Metric to compare", available_metrics)
    fig = px.bar(
        metrics, x="Model", y=metric_choice, text=metric_choice,
        title=f"Model comparison — {metric_choice}",
        color="Model"
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_layout(paper_bgcolor="#0b1220", plot_bgcolor="#0b1220",
                      font_color="#f4f7fb", yaxis_range=[0, 1.1], showlegend=False)
    st.plotly_chart(fig, width="stretch")

with history:
    st.subheader("Transaction history & fraud alerts")
    current = load_log()
    if current.empty:
        st.info("No saved transactions yet. Analyze a transaction and save the result to populate this page.")
    else:
        col_dl, col_clr, _ = st.columns([1.2, 1, 2.8])
        col_dl.download_button(
            "⬇️ Download transaction log",
            data=current.to_csv(index=False).encode("utf-8"),
            file_name="transaction_log.csv",
            mime="text/csv",
            width="stretch"
        )
        if col_clr.button("🗑️ Clear history", type="secondary", width="stretch"):
            if LOG_FILE.exists():
                LOG_FILE.unlink()
            st.session_state.pop("pending_log", None)
            st.rerun()

        if "decision" in current:
            st.caption(f"Showing latest 1,000 of {len(current):,} logged transactions.")
            st.dataframe(current.tail(1000).iloc[::-1], width="stretch")
            alerts = current[current["decision"] == "Fraudulent"]
            st.markdown("#### Fraud alerts")
            if alerts.empty:
                st.success("No fraud alerts in the saved history.")
            else:
                st.dataframe(alerts.tail(1000).iloc[::-1], width="stretch")

st.divider()
st.caption("Academic prototype only. It is not connected to a real bank or payment gateway. Never enter real card numbers, CVVs, or personal payment details.")