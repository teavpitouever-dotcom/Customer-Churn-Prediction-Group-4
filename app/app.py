import sys
import types
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best_model.joblib"
RESULTS_PATH = ROOT / "results" / "seng_kudoum_logistic_regression.csv"
DATA_PATH = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# ---------------------------------------------------------------------------
# Preprocessing used inside the saved pipeline (same as the EDA notebook).
# It lives here so the app works without a separate src/ folder.
# ---------------------------------------------------------------------------
NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORIES = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": ["Bank transfer (automatic)", "Credit card (automatic)",
                      "Electronic check", "Mailed check"],
    "TenureGroup": ["New Customer", "Medium-Term Customer", "Long-Term Customer"],
}
RAW_COLUMNS = NUMERIC_COLS + [c for c in CATEGORIES if c != "TenureGroup"]


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning + TenureGroup feature (the first step of the saved pipeline)."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["TenureGroup"] = pd.cut(
        df["tenure"].astype(float), bins=[-1, 12, 24, float("inf")],
        labels=CATEGORIES["TenureGroup"]).astype(str)
    return df[NUMERIC_COLS + list(CATEGORIES)]


# The saved model remembers this function under the name "src.churn_features.clean_raw".
# Register it under that name so joblib can find it.
clean_raw.__module__ = "src.churn_features"
_pkg = types.ModuleType("src")
_pkg.__path__ = []
_mod = types.ModuleType("src.churn_features")
_mod.clean_raw = clean_raw
sys.modules.setdefault("src", _pkg)
sys.modules.setdefault("src.churn_features", _mod)

st.set_page_config(page_title="Customer Churn Prediction - Christmas Edition",
                   page_icon="🎄", layout="wide")


# =============================================================================
# THEME (CSS + decorations)  -  design only, no model logic here
# =============================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

:root{
  --green-deep:#0B2B22; --green-forest:#123C32; --gold:#D6B46A;
  --snow:#F8FAFC; --red:#A83232; --glass:rgba(255,255,255,.07);
  --glass-border:rgba(214,180,106,.28);
}
html, body, .stApp, [class*="css"]{ font-family:'Inter',system-ui,sans-serif; }
.stApp{
  background:
    radial-gradient(1200px 600px at 85% -10%, rgba(214,180,106,.14), transparent 60%),
    radial-gradient(900px 500px at -10% 10%, rgba(168,50,50,.12), transparent 55%),
    linear-gradient(180deg, var(--green-deep) 0%, var(--green-forest) 100%);
  color:var(--snow);
}
header[data-testid="stHeader"]{ background:transparent; }
.block-container{ padding-top:1.6rem; max-width:1250px; }
.stApp p, .stApp li, .stApp span, .stApp label{ color:#E8EFEA; }
[data-testid="stWidgetLabel"] p{ color:#E9DFC2 !important; font-weight:500; font-size:.88rem; }
[data-testid="stCaptionContainer"] p{ color:#A9C2B5 !important; }
/* hide the Deploy button */
[data-testid="stAppDeployButton"], .stDeployButton{ display:none !important; }

/* ---------- hero ---------- */
.hero{
  position:relative; overflow:hidden; border-radius:22px; padding:30px 36px 28px;
  background:linear-gradient(135deg, rgba(18,60,50,.95), rgba(11,43,34,.95) 60%, rgba(70,20,26,.85));
  border:1px solid var(--glass-border);
  box-shadow:0 18px 50px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.08);
  margin-bottom:18px;
}
.hero .lights{ display:flex; justify-content:space-between; margin:-12px -8px 16px; }
.hero .bulb{ width:10px; height:14px; border-radius:50% 50% 50% 50%/60% 60% 40% 40%;
  animation:twinkle 2.6s ease-in-out infinite; }
.hero .bulb:nth-child(4n+1){ background:#D6B46A; box-shadow:0 0 12px 3px rgba(214,180,106,.7); }
.hero .bulb:nth-child(4n+2){ background:#C84545; box-shadow:0 0 12px 3px rgba(200,69,69,.6); animation-delay:.5s; }
.hero .bulb:nth-child(4n+3){ background:#F8FAFC; box-shadow:0 0 12px 3px rgba(248,250,252,.55); animation-delay:1s; }
.hero .bulb:nth-child(4n+4){ background:#5FAE86; box-shadow:0 0 12px 3px rgba(95,174,134,.6); animation-delay:1.5s; }
@keyframes twinkle{ 0%,100%{opacity:1} 50%{opacity:.35} }
.hero .badge{ display:inline-block; font-size:.72rem; letter-spacing:.16em; text-transform:uppercase;
  color:var(--gold); border:1px solid var(--glass-border); padding:4px 12px; border-radius:999px;
  background:rgba(214,180,106,.08); margin-bottom:10px; }
.hero h1{ font-family:'Playfair Display',Georgia,serif; font-size:2.6rem; margin:0; color:var(--snow);
  letter-spacing:.01em; }
.hero h1 .tree{ filter:drop-shadow(0 0 10px rgba(214,180,106,.5)); }
.hero .sub{ color:#CFE0D6; font-size:1.05rem; margin-top:6px; }
.hero .star{ position:absolute; right:34px; top:34px; font-size:2.4rem; opacity:.9;
  filter:drop-shadow(0 0 14px rgba(214,180,106,.8)); }
.hero .orn{ position:absolute; right:92px; bottom:20px; font-size:1.5rem; opacity:.75; }

/* ---------- KPI cards ---------- */
.kpis{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-bottom:18px; }
@media (max-width:900px){ .kpis{ grid-template-columns:repeat(2,1fr);} .hero h1{font-size:1.9rem;} }
.kpi{ background:var(--glass); backdrop-filter:blur(10px); border:1px solid var(--glass-border);
  border-radius:18px; padding:16px 18px; transition:transform .25s, box-shadow .25s, border-color .25s;
  animation:rise .6s ease both; }
.kpi:hover{ transform:translateY(-4px); border-color:var(--gold); box-shadow:0 14px 30px rgba(0,0,0,.35); }
.kpi .ic{ font-size:1.3rem; }
.kpi .lb{ color:#BFD3C8; font-size:.78rem; letter-spacing:.06em; text-transform:uppercase; margin-top:6px; }
.kpi .val{ font-family:'Playfair Display',Georgia,serif; font-size:2rem; color:var(--gold); line-height:1.2; }
.kpi .sb{ color:#9DB8AA; font-size:.78rem; }
@keyframes rise{ from{opacity:0; transform:translateY(10px)} to{opacity:1; transform:none} }

/* ---------- section cards (st.container with key card_*) ---------- */
[class*="st-key-card_"]{
  background:var(--glass); backdrop-filter:blur(10px); border:1px solid var(--glass-border);
  border-radius:18px; padding:18px 20px 8px; margin-bottom:14px;
  box-shadow:0 10px 30px rgba(0,0,0,.22); transition:border-color .25s, box-shadow .25s;
}
[class*="st-key-card_"]:hover{ border-color:rgba(214,180,106,.6); box-shadow:0 14px 34px rgba(0,0,0,.32); }
.sec{ display:flex; align-items:center; gap:10px; margin-bottom:8px; }
.sec .dot{ width:34px; height:34px; border-radius:10px; display:grid; place-items:center;
  background:linear-gradient(135deg, rgba(214,180,106,.25), rgba(168,50,50,.2)); font-size:1.05rem; }
.sec .t{ font-weight:600; color:var(--snow); font-size:1.05rem; }
.sec .d{ color:#9DB8AA; font-size:.78rem; }

/* ---------- inputs ---------- */
div[data-baseweb="select"] > div{
  background:rgba(255,255,255,.08) !important; border:1px solid rgba(214,180,106,.35) !important;
  border-radius:10px !important; transition:border-color .2s;
}
div[data-baseweb="select"] > div:hover{ border-color:var(--gold) !important; }
div[data-baseweb="select"] *{ color:var(--snow) !important; }
div[data-baseweb="select"] svg{ fill:var(--gold) !important; }
div[data-baseweb="popover"] > div{ background:#123C32 !important; }
div[data-baseweb="popover"] li{ color:var(--snow) !important; }
div[data-baseweb="popover"] li:hover{ background:rgba(214,180,106,.18) !important; }
[data-testid="stSliderThumbValue"]{ color:var(--gold) !important; }
[data-baseweb="slider"] [role="slider"]{ background:var(--gold) !important; box-shadow:0 0 10px rgba(214,180,106,.7); }
[data-testid="stFileUploaderDropzone"]{ background:var(--glass); border:1px dashed var(--glass-border); }
[data-testid="stFileUploaderDropzone"] *{ color:#DCE8E0 !important; }

/* ---------- buttons ---------- */
.stButton > button, .stDownloadButton > button{
  background:linear-gradient(135deg,#B63A3A,#8E2626); color:var(--snow) !important;
  border:1px solid var(--gold); border-radius:12px; font-weight:600; padding:.65rem 1.1rem;
  box-shadow:0 8px 20px rgba(168,50,50,.35); transition:transform .2s, box-shadow .2s, filter .2s;
}
.stButton > button:hover, .stDownloadButton > button:hover{
  transform:translateY(-2px); filter:brightness(1.12); box-shadow:0 12px 26px rgba(214,180,106,.3);
  border-color:var(--snow);
}
.stButton > button p, .stDownloadButton > button p{ color:var(--snow) !important; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#0A2219 0%,#0E3027 100%); border-right:1px solid var(--glass-border);
}
[data-testid="stSidebar"] .side-title{ font-family:'Playfair Display',Georgia,serif; font-size:1.3rem;
  color:var(--gold); margin-bottom:2px; }
.sidebox{ background:var(--glass); border:1px solid var(--glass-border); border-radius:14px;
  padding:12px 14px; margin:8px 0 12px; font-size:.84rem; color:#D5E4DA; }
.sidebox b{ color:var(--gold); }
.mrow{ display:grid; grid-template-columns:1fr 1fr; gap:8px; margin:8px 0; }
.mini{ background:rgba(0,0,0,.2); border-radius:12px; padding:8px 10px; border:1px solid rgba(214,180,106,.18); }
.mini .l{ font-size:.68rem; color:#9DB8AA; text-transform:uppercase; letter-spacing:.06em; }
.mini .v{ font-size:1.25rem; color:var(--gold); font-weight:600; }

/* ---------- prediction result ---------- */
.result{ border-radius:22px; padding:22px 24px; display:flex; gap:20px; align-items:center;
  justify-content:space-between; border:1px solid; animation:rise .5s ease both;
  box-shadow:0 16px 40px rgba(0,0,0,.35); margin-bottom:12px; }
.result.churn{ background:linear-gradient(135deg, rgba(168,50,50,.55), rgba(120,40,20,.5));
  border-color:rgba(255,150,120,.55); --c:#FF8A5C; }
.result.stay{ background:linear-gradient(135deg, rgba(18,80,58,.65), rgba(60,70,30,.45));
  border-color:rgba(214,180,106,.7); --c:#D6B46A; }
.result .tag{ font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:#FFE7C2; opacity:.85; }
.result .ttl{ font-family:'Playfair Display',Georgia,serif; font-size:1.8rem; color:var(--snow); margin:4px 0 6px; }
.ring{ --p:50; flex:none; width:128px; height:128px; border-radius:50%; position:relative;
  display:grid; place-items:center; text-align:center;
  background:conic-gradient(var(--c) calc(var(--p)*1%), rgba(255,255,255,.14) 0); }
.ring::before{ content:""; position:absolute; inset:11px; border-radius:50%; background:#0E2E25; }
.ring .in{ position:relative; z-index:1; }
.ring .pc{ font-family:'Playfair Display',Georgia,serif; font-size:1.55rem; color:var(--snow); line-height:1; }
.ring .pl{ font-size:.55rem; color:#BFD3C8; text-transform:uppercase; letter-spacing:.02em; max-width:80px; line-height:1.15; }
.chips{ display:flex; flex-wrap:wrap; gap:8px; margin:4px 0 10px; }
.chip{ padding:5px 11px; border-radius:999px; font-size:.78rem; border:1px solid; }
.chip.up{ background:rgba(168,50,50,.28); border-color:rgba(255,140,120,.5); color:#FFD9CF; }
.chip.down{ background:rgba(60,140,100,.25); border-color:rgba(130,210,170,.5); color:#D5F5E3; }
.ptitle{ font-weight:600; color:var(--gold); font-size:.9rem; margin:8px 0 2px; }
.empty{ text-align:center; padding:34px 18px; color:#BFD3C8; }
.empty .big{ font-size:2.6rem; }

/* ---------- result visuals ---------- */
.result .left{ flex:1; min-width:0; }
.split{ margin:12px 0 4px; }
.bar{ position:relative; display:flex; height:14px; border-radius:999px; overflow:hidden;
  background:rgba(255,255,255,.12); }
.bar .st{ background:linear-gradient(90deg,#5FAE86,#D6B46A); }
.bar .ch{ background:linear-gradient(90deg,#E07A5F,#A83232); }
.bar .mid{ position:absolute; left:50%; top:0; bottom:0; width:2px; background:#fff; opacity:.9; }
.legend{ display:flex; justify-content:space-between; font-size:.8rem; margin-top:6px; color:#F1E8D6; }
.legend .th{ opacity:.65; font-size:.7rem; }
.scale{ display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin-top:12px; }
.seg{ text-align:center; padding:7px 4px; border-radius:10px; font-size:.78rem; font-weight:600;
  background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.12); color:#BFD3C8; opacity:.55;
  transition:all .25s; }
.seg small{ display:block; font-size:.66rem; font-weight:400; opacity:.85; }
.seg.on{ opacity:1; color:#fff; border-color:var(--gold); box-shadow:0 0 14px rgba(214,180,106,.4); }
.seg.c0.on{ background:rgba(60,140,100,.5); }
.seg.c1.on{ background:rgba(214,150,60,.45); }
.seg.c2.on{ background:rgba(168,50,50,.6); }

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"]{ gap:6px; border-bottom:1px solid var(--glass-border); }
.stTabs [data-baseweb="tab"]{ color:#BFD3C8; font-weight:600; border-radius:10px 10px 0 0; padding:8px 16px; }
.stTabs [aria-selected="true"]{ color:var(--gold) !important; }
.stTabs [data-baseweb="tab-highlight"]{ background:var(--gold) !important; }

/* ---------- snow (subtle, never blocks clicks) ---------- */
.snow{ position:fixed; top:-30px; color:#fff; opacity:.55; z-index:0; pointer-events:none;
  animation-name:fall; animation-timing-function:linear; animation-iteration-count:infinite; }
@keyframes fall{ 0%{transform:translate(0,-5vh)} 50%{transform:translate(22px,50vh)} 100%{transform:translate(-14px,105vh)} }
"""

random.seed(11)
SNOW = "".join(
    f'<div class="snow" style="left:{random.randint(0, 100)}vw;font-size:{random.randint(9, 20)}px;'
    f'animation-duration:{random.randint(10, 22)}s;animation-delay:-{random.randint(0, 20)}s;">❄</div>'
    for _ in range(26)
)
st.markdown(f"<style>{CSS}</style>{SNOW}", unsafe_allow_html=True)


# =============================================================================
# MODEL + DATA (unchanged logic)
# =============================================================================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_scores():
    return pd.read_csv(RESULTS_PATH).iloc[0] if RESULTS_PATH.exists() else None


@st.cache_data
def load_dataset_stats():
    """Real numbers from the dataset file (customers, historical retention rate)."""
    if not DATA_PATH.exists():
        return None
    d = pd.read_csv(DATA_PATH, usecols=["Churn"])
    return len(d), 1 - (d["Churn"] == "Yes").mean()


model = load_model()

# Example customers (for the live demo)
DEFAULTS = dict(
    gender="Female", SeniorCitizen="No", Partner="No", Dependents="No",
    tenure=12, MonthlyCharges=70.0, PhoneService="Yes", MultipleLines="No",
    InternetService="DSL", OnlineSecurity="No", OnlineBackup="No",
    DeviceProtection="No", TechSupport="No", StreamingTV="No",
    StreamingMovies="No", Contract="Month-to-month", PaperlessBilling="Yes",
    PaymentMethod="Electronic check",
)
EXAMPLES = {
    "Custom (set your own)": {},
    "1. New fiber customer, month-to-month (high risk)": dict(
        tenure=2, MonthlyCharges=89.9, InternetService="Fiber optic",
        MultipleLines="Yes", StreamingTV="Yes", StreamingMovies="Yes",
        Contract="Month-to-month", PaymentMethod="Electronic check"),
    "2. Loyal family on a 2-year contract (low risk)": dict(
        Partner="Yes", Dependents="Yes", tenure=60, MonthlyCharges=64.5,
        OnlineSecurity="Yes", OnlineBackup="Yes", TechSupport="Yes",
        Contract="Two year", PaperlessBilling="No",
        PaymentMethod="Bank transfer (automatic)"),
    "3. Mid-tenure, 1-year contract, no support (borderline)": dict(
        tenure=18, MonthlyCharges=74.0, InternetService="Fiber optic",
        Contract="One year", PaymentMethod="Credit card (automatic)"),
}

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("predicted", False)


def load_example():
    ex = EXAMPLES[st.session_state["example_choice"]]
    if st.session_state["example_choice"] != "Custom (set your own)":
        for k, v in {**DEFAULTS, **ex}.items():
            st.session_state[k] = v
        st.session_state["predicted"] = True  # show the result right away in the demo


# Helpers (unchanged)
def explain(row: pd.DataFrame, top_n: int = 5):
    enc = model.named_steps["encode"].transform(model.named_steps["clean"].transform(row))
    z = model.named_steps["scaler"].transform(enc)[0]
    coef = model.named_steps["model"].coef_[0]
    names = model.named_steps["encode"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    contrib = pd.Series(coef * z, index=names)
    contrib = contrib[contrib.abs() >= 0.05]
    # Label dummies by what is TRUE for this customer ("not Two year" when the dummy is 0)
    labels = {}
    for n, v in zip(names, enc[0]):
        if n in NUMERIC_COLS:
            labels[n] = f"{n} = {v:g}"
        else:
            col, level = n.split("_", 1)
            labels[n] = f"{col}: {level}" if v == 1 else f"{col}: not {level}"
    contrib.index = [labels[n] for n in contrib.index]
    return contrib.nlargest(top_n), contrib.nsmallest(top_n)


def nice(name: str) -> str:
    return name


def risk_band(p: float):
    if p >= 0.65:
        return "HIGH RISK", "🔴"
    if p >= 0.40:
        return "MEDIUM RISK", "🟠"
    return "LOW RISK", "🟢"


def advice(top_up: pd.Series) -> list[str]:
    tips = {
        "Contract_One year": "Offer a discount to move them to a 1- or 2-year contract.",
        "Contract_Two year": "Offer a discount to move them to a 1- or 2-year contract.",
        "tenure": "Run an onboarding / early-life program: check-in calls and welcome offers.",
        "TenureGroup_Medium-Term Customer": "Run an onboarding / early-life program: check-in calls and welcome offers.",
        "TenureGroup_Long-Term Customer": "Run an onboarding / early-life program: check-in calls and welcome offers.",
        "InternetService_Fiber optic": "Check fiber service quality and price; offer a speed or price review.",
        "PaymentMethod_Electronic check": "Encourage automatic payment (bank transfer or card) with a small credit.",
        "OnlineSecurity_Yes": "Bundle free online security / tech support trial.",
        "TechSupport_Yes": "Bundle free online security / tech support trial.",
        "MonthlyCharges": "Review the plan price; offer a better-value bundle.",
        "TotalCharges": "Review the plan price; offer a better-value bundle.",
        "PaperlessBilling_Yes": "Make billing clear and simple; send a friendly usage summary.",
        "SeniorCitizen": "Offer a dedicated support line for senior customers.",
    }
    out = []
    for feat in top_up.index:
        key = feat.replace(": not ", "_").replace(": ", "_").split(" = ")[0]
        t = tips.get(key) or tips.get(key.replace("not ", ""))
        if t and t not in out:
            out.append(t)
    return out[:3]


# Small HTML helpers (design only)
def section(icon, title, desc):
    st.markdown(f'<div class="sec"><div class="dot">{icon}</div><div><div class="t">{title}</div>'
                f'<div class="d">{desc}</div></div></div>', unsafe_allow_html=True)


def kpi(icon, label, value, sub):
    return (f'<div class="kpi"><div class="ic">{icon}</div><div class="lb">{label}</div>'
            f'<div class="val">{value}</div><div class="sb">{sub}</div></div>')


# =============================================================================
# SIDEBAR
# =============================================================================
scores = load_scores()
with st.sidebar:
    st.markdown('<div class="side-title">🎄 Churn Intelligence</div>', unsafe_allow_html=True)
    st.caption("Christmas Edition · Group 4")
    st.markdown('<div class="sidebox"><b>Project</b><br>Customer churn prediction for a telecom company '
                '(IBM Telco dataset). Final Machine Learning project.</div>', unsafe_allow_html=True)

    st.markdown("##### 🎁 Try an example")
    st.selectbox("Pick a customer profile", list(EXAMPLES), key="example_choice")
    st.button("Load this example", on_click=load_example, use_container_width=True)

    st.markdown("##### 🤖 Model information")
    st.markdown('<div class="sidebox"><b>Logistic Regression</b><br>C = 0.01, balanced classes<br>'
                'Saved as one scikit-learn Pipeline (preprocessing + model).</div>', unsafe_allow_html=True)
    if scores is not None:
        st.caption("Held-out test set (1,409 customers)")
        st.markdown(
            '<div class="mrow">'
            f'<div class="mini"><div class="l">Recall</div><div class="v">{scores["Recall"]:.2f}</div></div>'
            f'<div class="mini"><div class="l">ROC-AUC</div><div class="v">{scores["ROC-AUC"]:.2f}</div></div>'
            f'<div class="mini"><div class="l">F1</div><div class="v">{scores["Test F1"]:.2f}</div></div>'
            f'<div class="mini"><div class="l">Precision</div><div class="v">{scores["Precision"]:.2f}</div></div>'
            '</div>', unsafe_allow_html=True)
    st.caption("The model catches about 8 in 10 customers who really churn, at the cost "
               "of some false alarms (precision about 0.5) - a sensible trade-off when "
               "a retention offer is cheaper than losing a customer.")

# =============================================================================
# HERO + KPI SLOT
# =============================================================================
bulbs = "".join('<span class="bulb"></span>' for _ in range(24))
st.markdown(
    '<div class="hero">'
    f'<div class="lights">{bulbs}</div>'
    '<span class="star">✨</span><span class="orn">🎄 🎁 🔔</span>'
    '<div class="badge">❄ Christmas Edition</div>'
    '<h1><span class="tree">🎄</span> Customer Churn Prediction</h1>'
    '</div>', unsafe_allow_html=True)

kpi_slot = st.empty()  # filled after the prediction is computed

tab_single, tab_batch = st.tabs(["🎯 Single customer", "📂 Upload CSV (batch)"])

# =============================================================================
# SINGLE CUSTOMER
# =============================================================================
with tab_single:
    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.container(key="card_profile"):
            section("👤", "Customer Profile", "Who is the customer?")
            a, b = st.columns(2)
            gender = a.selectbox("Gender", ["Female", "Male"], key="gender")
            senior = b.selectbox("Senior citizen", ["No", "Yes"], key="SeniorCitizen")
            partner = a.selectbox("Has partner", ["No", "Yes"], key="Partner")
            dependents = b.selectbox("Has dependents", ["No", "Yes"], key="Dependents")

        with st.container(key="card_account"):
            section("💳", "Account Information", "How long and how much?")
            tenure = st.slider("Tenure (months with the company)", 0, 72, key="tenure",
                               help="Short tenure is one of the strongest churn signals.")
            monthly = st.slider("Monthly charges ($)", 18.0, 120.0, step=0.5, key="MonthlyCharges")
            total = round(tenure * monthly, 2)
            st.caption(f"Total charges estimated as tenure x monthly = **${total:,.2f}**")

        with st.container(key="card_services"):
            section("📡", "Internet & Phone Services", "Which services does the customer use?")
            a, b = st.columns(2)
            phone = a.selectbox("Phone service", ["Yes", "No"], key="PhoneService")
            if phone == "Yes":
                lines = b.selectbox("Multiple lines", ["No", "Yes"], key="MultipleLines")
            else:
                lines = "No phone service"
                b.selectbox("Multiple lines", ["No phone service"], disabled=True, key="ml_disabled")
            internet = a.selectbox("Internet service", ["DSL", "Fiber optic", "No"], key="InternetService")

            addons = {}
            labels = {"OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
                      "DeviceProtection": "Device protection", "TechSupport": "Tech support",
                      "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies"}
            cols = st.columns(3)
            for i, (k, lab) in enumerate(labels.items()):
                if internet == "No":
                    addons[k] = "No internet service"
                else:
                    addons[k] = cols[i % 3].selectbox(lab, ["No", "Yes"], key=k)
            if internet == "No":
                st.caption("No internet service, so internet add-ons are set automatically.")

        with st.container(key="card_contract"):
            section("📜", "Contract & Payment Information", "How does the customer pay?")
            a, b, c = st.columns(3)
            contract = a.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="Contract",
                                   help="Longer contracts usually mean lower churn.")
            paperless = b.selectbox("Paperless billing", ["Yes", "No"], key="PaperlessBilling")
            payment = c.selectbox("Payment method", CATEGORIES["PaymentMethod"], key="PaymentMethod")

    # ---- prediction logic (unchanged) ----
    row = pd.DataFrame([{
        "SeniorCitizen": 1 if senior == "Yes" else 0, "tenure": tenure,
        "MonthlyCharges": monthly, "TotalCharges": total, "gender": gender,
        "Partner": partner, "Dependents": dependents, "PhoneService": phone,
        "MultipleLines": lines, "InternetService": internet, **addons,
        "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
    }])[RAW_COLUMNS]

    prob = float(model.predict_proba(row)[0, 1])
    pred = int(model.predict(row)[0])
    band, icon = risk_band(prob)
    up, down = explain(row)

    with right:
        if st.button("🎅 Predict churn risk", use_container_width=True, type="primary"):
            st.session_state["predicted"] = True

        if not st.session_state["predicted"]:
            st.markdown('<div class="result stay" style="justify-content:center"><div class="empty">'
                        '<div class="big">🎁</div><b>Your prediction will appear here</b><br>'
                        'Fill in the customer details, then press <b>Predict churn risk</b>.'
                        '</div></div>', unsafe_allow_html=True)
        else:
            keep = 1 - prob
            active = 0 if prob < 0.40 else (1 if prob < 0.65 else 2)
            scale = "".join(
                f'<div class="seg c{i}{" on" if i == active else ""}">{n}<small>{r}</small></div>'
                for i, (n, r) in enumerate([("Low", "&lt; 40%"), ("Medium", "40-65%"), ("High", "&ge; 65%")]))
            visual = (
                '<div class="split"><div class="bar">'
                f'<div class="st" style="width:{keep * 100:.1f}%"></div>'
                f'<div class="ch" style="width:{prob * 100:.1f}%"></div><div class="mid"></div></div>'
                f'<div class="legend"><span>🟢 Stay {keep:.1%}</span><span class="th">│ 50% line</span>'
                f'<span>🔴 Churn {prob:.1%}</span></div></div>'
                f'<div class="scale">{scale}</div>')

            if pred == 1:
                title = "High Churn Risk" if prob >= 0.65 else "Elevated Churn Risk"
                st.markdown(
                    f'<div class="result churn"><div class="left"><div class="tag">{icon} {band}</div>'
                    f'<div class="ttl">{title}</div>{visual}</div>'
                    f'<div class="ring" style="--p:{prob * 100:.1f}"><div class="in">'
                    f'<div class="pc">{prob:.1%}</div><div class="pl">churn probability</div></div></div></div>',
                    unsafe_allow_html=True)
            else:
                st.markdown(
                    f'<div class="result stay"><div class="left"><div class="tag">{icon} {band}</div>'
                    f'<div class="ttl">Customer Likely to Stay</div>{visual}</div>'
                    f'<div class="ring" style="--p:{keep * 100:.1f}"><div class="in">'
                    f'<div class="pc">{keep:.1%}</div><div class="pl">retention probability</div></div></div></div>',
                    unsafe_allow_html=True)

            with st.container(key="card_drivers"):
                st.markdown('<div class="ptitle">What pushes this customer toward churn</div>', unsafe_allow_html=True)
                chips = "".join(f'<span class="chip up">🔺 {nice(n)} (+{v:.2f})</span>' for n, v in up[up > 0].items())
                st.markdown(f'<div class="chips">{chips or "<span class=chip>None</span>"}</div>', unsafe_allow_html=True)
                if (down < 0).any():
                    st.markdown('<div class="ptitle">What keeps this customer</div>', unsafe_allow_html=True)
                    chips = "".join(f'<span class="chip down">🔻 {nice(n)} ({v:.2f})</span>'
                                    for n, v in down[down < 0].items())
                    st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
                if prob >= 0.40:
                    tips = advice(up[up > 0])
                    if tips:
                        st.markdown('<div class="ptitle">Suggested retention actions</div>', unsafe_allow_html=True)
                        for t in tips:
                            st.write(f"🎁 {t}")

    # ---- KPI cards (real values only) ----
    ds = load_dataset_stats()
    cards = [
        kpi("👥", "Total customers", f"{ds[0]:,}" if ds else "n/a", "in the Telco dataset"),
        kpi("🎯", "Model accuracy", f"{scores['Accuracy']:.1%}" if scores is not None else "n/a",
            "on the held-out test set"),
        kpi("🔮", "Churn probability",
            f"{prob:.1%}" if st.session_state["predicted"] else "—",
            ("above 50%: likely to churn" if pred == 1 else "below 50%: likely to stay")
            if st.session_state["predicted"] else "press Predict"),
        kpi("🤝", "Retention rate", f"{ds[1]:.1%}" if ds else "n/a", "historical, in the dataset"),
    ]
    kpi_slot.markdown(f'<div class="kpis">{"".join(cards)}</div>', unsafe_allow_html=True)

# =============================================================================
# BATCH CSV (logic unchanged)
# =============================================================================
with tab_batch:
    with st.container(key="card_batch"):
        section("📂", "Predict for every row of a CSV", "Score a whole customer list at once")
        st.write("Columns needed (same names as the Telco dataset): "
                 + ", ".join(f"`{c}`" for c in RAW_COLUMNS) + ". Extra columns "
                 "(e.g. `customerID`, `Churn`) are kept and ignored by the model.")
        sample = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
        if sample.exists():
            st.download_button("Download a sample file (first 20 customers)",
                               pd.read_csv(sample).head(20).to_csv(index=False),
                               "sample_customers.csv", "text/csv")
        up_file = st.file_uploader("Upload CSV", type="csv")
        if up_file is not None:
            df = pd.read_csv(up_file)
            missing = [c for c in RAW_COLUMNS if c not in df.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
            else:
                try:
                    p = model.predict_proba(df[RAW_COLUMNS])[:, 1]
                except Exception as e:  # unknown category, bad values, ...
                    st.error(f"Could not score the file: {e}")
                else:
                    out = df.copy()
                    out["churn_probability"] = np.round(p, 4)
                    out["prediction"] = np.where(p >= 0.5, "Churn", "Stay")
                    out["risk_level"] = [risk_band(x)[0] for x in p]
                    st.markdown(
                        '<div class="kpis" style="grid-template-columns:repeat(3,1fr)">'
                        + kpi("👥", "Customers", f"{len(out):,}", "in this file")
                        + kpi("⚠️", "Predicted to churn", f"{(p >= 0.5).sum():,}", "probability >= 50%")
                        + kpi("📊", "Average churn probability", f"{p.mean():.1%}", "across the file")
                        + '</div>', unsafe_allow_html=True)
                    st.dataframe(out.sort_values("churn_probability", ascending=False),
                                 use_container_width=True, hide_index=True)
                    st.download_button("Download predictions", out.to_csv(index=False),
                                       "churn_predictions.csv", "text/csv")