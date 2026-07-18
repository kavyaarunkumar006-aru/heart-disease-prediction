import streamlit as st
import pandas as pd
import pickle

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="🫀",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=DM+Serif+Display&display=swap');

/* ── Root palette ── */
:root {
    --red:      #e63946;
    --red-soft: #ff6b7a;
    --navy:     #1d3557;
    --teal:     #2a9d8f;
    --amber:    #e9c46a;
    --cream:    #f8f4f0;
    --white:    #ffffff;
    --border:   #dde3ed;
    --text:     #1d2b3a;
    --muted:    #6b7a8d;
    --card-bg:  #ffffff;
    --section:  #f0f4fb;
}

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: var(--text);
}
.stApp {
    background: linear-gradient(155deg, #eaf0fb 0%, #fdf4f5 50%, #e8f7f5 100%);
    min-height: 100vh;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, var(--navy) 0%, #2c4a7c 50%, var(--teal) 100%);
    border-radius: 20px;
    padding: 2.4rem 2rem 2rem;
    margin-bottom: 1.8rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    box-shadow: 0 12px 40px rgba(29,53,87,0.25);
}
.hero::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(ellipse at 70% 40%, rgba(255,255,255,0.07) 0%, transparent 60%);
}
.hero-icon  { font-size: 3rem; line-height: 1; margin-bottom: .5rem; }
.hero h1    {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem; font-weight: 400;
    color: var(--white); margin: 0 0 .4rem;
    letter-spacing: -.5px;
}
.hero p     { color: rgba(255,255,255,.75); font-size: .95rem; margin: 0; }

/* ── Section cards ── */
.section-card {
    background: var(--card-bg);
    border-radius: 16px;
    padding: 1.5rem 1.6rem 1.2rem;
    margin-bottom: 1.2rem;
    border: 1px solid var(--border);
    box-shadow: 0 2px 12px rgba(29,53,87,0.07);
}
.section-title {
    font-size: .7rem;
    font-weight: 700;
    letter-spacing: .12em;
    text-transform: uppercase;
    color: var(--teal);
    margin-bottom: 1rem;
    display: flex; align-items: center; gap: .5rem;
}
.section-title::after {
    content: '';
    flex: 1; height: 1px;
    background: linear-gradient(90deg, var(--teal) 0%, transparent 100%);
    opacity: .3;
}

/* ── Inputs ── */
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] > div > div {
    border-radius: 10px !important;
    border: 1.5px solid var(--border) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: .9rem !important;
    transition: border-color .2s;
}
div[data-testid="stNumberInput"] input:focus,
div[data-testid="stSelectbox"] > div > div:focus-within {
    border-color: var(--teal) !important;
    box-shadow: 0 0 0 3px rgba(42,157,143,.12) !important;
}

/* ── Labels ── */
label[data-testid="stWidgetLabel"] p,
div[data-testid="stWidgetLabel"] p {
    font-weight: 600 !important;
    font-size: .85rem !important;
    color: var(--navy) !important;
}

/* ── Radio model selector ── */
div[data-testid="stRadio"] > label {
    background: var(--section);
    border-radius: 12px;
    padding: .8rem 1.2rem;
    margin-bottom: .5rem;
    border: 1.5px solid var(--border);
    transition: all .2s;
    cursor: pointer;
    display: flex; align-items: center; gap: .6rem;
}
div[data-testid="stRadio"] > label:hover {
    border-color: var(--teal);
    background: #eaf7f5;
}

/* ── Predict button ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, var(--red) 0%, #c1121f 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: .75rem 2.5rem !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    letter-spacing: .03em !important;
    width: 100% !important;
    margin-top: .5rem !important;
    cursor: pointer !important;
    transition: transform .15s, box-shadow .15s !important;
    box-shadow: 0 6px 20px rgba(230,57,70,.35) !important;
}
div[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 28px rgba(230,57,70,.45) !important;
}
div[data-testid="stButton"] > button:active {
    transform: translateY(0) !important;
}

/* ── Alert boxes ── */
div[data-testid="stAlert"] {
    border-radius: 14px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 1rem 1.4rem !important;
    margin-top: .8rem !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 1.2rem 0 !important; }

/* ── Metric pills ── */
.badge {
    display: inline-block;
    background: var(--section);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: .25rem .8rem;
    font-size: .75rem;
    font-weight: 600;
    color: var(--navy);
    margin: .15rem .1rem;
}
.badge.teal  { background:#e6f5f3; border-color:#a8ddd8; color: var(--teal); }
.badge.red   { background:#fdecea; border-color:#f8c0c4; color: var(--red);  }
</style>
""", unsafe_allow_html=True)

# ── Load models ───────────────────────────────────────────────────────────────
dt_model = pickle.load(open("decision_tree.pkl", "rb"))
rf_model = pickle.load(open("random_forest.pkl", "rb"))

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-icon">🫀</div>
    <h1>Heart Disease Prediction System</h1>
    <p>Clinical decision support · Enter patient vitals below</p>
</div>
""", unsafe_allow_html=True)

# ── Section 1 — Demographics ──────────────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">👤 &nbsp;Demographics</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", 1, 100, 50)
with col2:
    sex_option = st.selectbox("Sex", ("Female", "Male"))
    sex = 1 if sex_option == "Male" else 0

st.markdown('</div>', unsafe_allow_html=True)

# ── Section 2 — Cardiac Indicators ───────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">❤️ &nbsp;Cardiac Indicators</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    cp_option = st.selectbox(
        "Chest Pain Type",
        ("Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic")
    )
    cp_dict = {"Typical Angina": 1, "Atypical Angina": 2,
               "Non-anginal Pain": 3, "Asymptomatic": 4}
    cp = cp_dict[cp_option]

    trestbps = st.number_input("Resting Blood Pressure (mmHg)", 80, 250, 120)
    chol     = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)

with col2:
    thalach = st.number_input("Maximum Heart Rate (bpm)", 60, 250, 150)
    oldpeak = st.number_input("Oldpeak (ST depression)", 0.0, 10.0, 1.0)

    exang_sel = st.selectbox("Exercise Induced Angina", ("No", "Yes"))
    exang = 1 if exang_sel == "Yes" else 0

st.markdown('</div>', unsafe_allow_html=True)

# ── Section 3 — Diagnostics ───────────────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">🔬 &nbsp;Diagnostics</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    fbs_sel = st.selectbox("Fasting Blood Sugar > 120", ("No", "Yes"))
    fbs = 1 if fbs_sel == "Yes" else 0

    restecg_sel = st.selectbox("Rest ECG", ("Normal", "ST-T Abnormality", "LV Hypertrophy"))
    restecg_dict = {"Normal": 0, "ST-T Abnormality": 1, "LV Hypertrophy": 2}
    restecg = restecg_dict[restecg_sel]

with col2:
    slope_option = st.selectbox("Slope", ("Upsloping", "Flat", "Downsloping"))
    slope_dict   = {"Upsloping": 1, "Flat": 2, "Downsloping": 3}
    slope = slope_dict[slope_option]

    ca = st.selectbox("Number of Major Vessels", (0, 1, 2, 3))

with col3:
    thal_option = st.selectbox("Thal", ("Normal", "Fixed Defect", "Reversible Defect"))
    thal_dict   = {"Normal": 3, "Fixed Defect": 6, "Reversible Defect": 7}
    thal = thal_dict[thal_option]

st.markdown('</div>', unsafe_allow_html=True)

# ── Section 4 — Model & Predict ───────────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">🤖 &nbsp;Model Selection</div>', unsafe_allow_html=True)

model_choice = st.radio(
    "Choose Model",
    ("Decision Tree", "Random Forest"),
    horizontal=True,
    label_visibility="collapsed",
)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔍  Run Prediction"):
    input_data = pd.DataFrame([[
        age, sex, cp, trestbps, chol, fbs, restecg,
        thalach, exang, oldpeak, slope, ca, thal
    ]], columns=[
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
    ])

    if model_choice == "Decision Tree":
        prediction = dt_model.predict(input_data)
    else:
        prediction = rf_model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️  Heart Disease Detected — Please consult a cardiologist.")
    else:
        st.success("✅  No Heart Disease Detected — Patient appears healthy.")

    st.markdown(
        f'<div style="margin-top:.8rem">'
        f'<span class="badge teal">Model: {model_choice}</span>'
        f'<span class="badge">Age: {age}</span>'
        f'<span class="badge">Sex: {sex_option}</span>'
        f'</div>',
        unsafe_allow_html=True
    )

st.markdown('</div>', unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<p style="text-align:center;color:#9aabb8;font-size:.75rem;margin-top:1.5rem;">
    For clinical decision support only · Not a substitute for professional medical advice
</p>
""", unsafe_allow_html=True)