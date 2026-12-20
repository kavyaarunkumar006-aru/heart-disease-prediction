"""
Heart disease risk explorer (Streamlit app)

Run:  streamlit run app.py

Educational project. It is NOT a medical device and must not be used to diagnose anyone.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

st.set_page_config(page_title="Heart disease risk explorer", page_icon="🫀", layout="wide")

# ---------------------------------------------------------------------------
# Feature definitions: plain-language labels, help text and coded options
# ---------------------------------------------------------------------------

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

LABELS = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure",
    "chol": "Cholesterol",
    "fbs": "Fasting blood sugar above 120 mg/dL",
    "restecg": "Resting ECG result",
    "thalach": "Maximum heart rate reached",
    "exang": "Chest pain during exercise",
    "oldpeak": "ST depression during exercise",
    "slope": "Slope of the ST segment",
    "ca": "Major vessels seen on fluoroscopy",
    "thal": "Thallium stress test result",
}

HELP = {
    "age": "Age in years. The data covers patients aged 29 to 77.",
    "sex": "Biological sex as recorded in the original study.",
    "cp": "Typical angina is classic heart-related chest pain. 'No chest pain' (asymptomatic) "
          "is, perhaps surprisingly, the type most linked to disease in this dataset.",
    "trestbps": "Blood pressure at rest, in mm Hg, measured on admission to hospital.",
    "chol": "Serum cholesterol in mg/dL.",
    "fbs": "Whether blood sugar after fasting was above 120 mg/dL, a sign of diabetes risk.",
    "restecg": "Electrocardiogram at rest: normal, an ST-T wave abnormality, or signs of an "
               "enlarged left ventricle (left ventricular hypertrophy).",
    "thalach": "Highest heart rate reached during an exercise test, in beats per minute. "
               "Lower values are linked to higher risk.",
    "exang": "Whether exercise brought on chest pain (exercise-induced angina).",
    "oldpeak": "How far the ST segment of the ECG dropped during exercise compared with rest. "
               "Larger drops suggest the heart muscle is short of oxygen.",
    "slope": "Shape of the ST segment at peak exercise. Upsloping is the healthiest pattern.",
    "ca": "Number of major blood vessels (0 to 3) coloured by dye in an X-ray (fluoroscopy). "
          "More vessels showing narrowing means higher risk.",
    "thal": "Result of a thallium heart scan: normal blood flow, a fixed defect (permanent "
            "damage) or a reversible defect (reduced flow during stress).",
}

OPTIONS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "No chest pain (asymptomatic)"},
    "fbs": {0: "No", 1: "Yes"},
    "restecg": {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"},
    "exang": {0: "No", 1: "Yes"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
}

# min, max, step and unit for number inputs (wider than the data; we warn outside the data range)
NUMBER_INPUTS = {
    "age": (18, 100, 1, "years"),
    "trestbps": (80, 220, 1, "mm Hg"),
    "chol": (100, 600, 1, "mg/dL"),
    "thalach": (60, 220, 1, "bpm"),
    "oldpeak": (0.0, 7.0, 0.1, ""),
}

MODEL_COLORS = {"logistic_regression": "#2b6f8f", "decision_tree": "#9aa5b1", "random_forest": "#6b4c9a"}
COLORS = {"lower": "#2b8a6e", "moderate": "#c98a1b", "higher": "#b8324a", "neutral": "#7b8794"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@st.cache_resource
def load_everything():
    metrics = json.loads((MODEL_DIR / "metrics.json").read_text())
    models = {key: joblib.load(MODEL_DIR / f"{key}.joblib") for key in metrics["models"]}
    return metrics, models


try:
    METRICS, MODELS = load_everything()
except Exception as err:  # missing files or a scikit-learn version mismatch
    st.error(
        "The trained models could not be loaded. From the project folder, run "
        "`python train.py` to train them again, then refresh this page.\n\n"
        f"Details: {err}"
    )
    st.stop()

RANGES = METRICS["dataset"]["ranges"]
BEST = METRICS["best_model"]
MODEL_LABELS = {k: v["label"] for k, v in METRICS["models"].items()}


def default_values():
    """Typical values (medians) from the data, plus the most common categories."""
    values = {f: RANGES[f]["median"] for f in RANGES}
    values.update({"age": int(RANGES["age"]["median"]), "trestbps": int(RANGES["trestbps"]["median"]),
                   "chol": int(RANGES["chol"]["median"]), "thalach": int(RANGES["thalach"]["median"]),
                   "sex": 1, "cp": 3, "fbs": 0, "restecg": 0, "exang": 0, "slope": 1, "ca": 0, "thal": 3})
    return values


def set_patient(values):
    for f in FEATURES:
        v = values[f]
        if f in NUMBER_INPUTS:
            st.session_state[f] = float(v) if f == "oldpeak" else int(v)
        else:
            st.session_state[f] = int(v)


if "age" not in st.session_state:
    set_patient(default_values())


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def patient_frame():
    row = {f: st.session_state[f] for f in FEATURES}
    return pd.DataFrame([row], columns=FEATURES).astype(float)


def risk_band(p):
    if p < 0.30:
        return "lower", "Lower estimated risk"
    if p < 0.60:
        return "moderate", "Moderate estimated risk"
    return "higher", "Higher estimated risk"


def contributions(patient):
    """Per-input contribution to the Logistic Regression estimate (log-odds)."""
    spec = METRICS["models"]["logistic_regression"]["explain"]
    prep = MODELS["logistic_regression"].named_steps["prep"]
    x = np.asarray(prep.transform(patient))[0]
    raw = np.array(spec["coefficients"]) * (x - np.array(spec["train_means"]))
    totals = {}
    for name, value in zip(spec["transformed_names"], raw):
        feature = name.split("__", 1)[1]
        feature = feature.split("_")[0] if name.startswith("cat__") else feature
        totals[feature] = totals.get(feature, 0.0) + value
    return pd.Series(totals).reindex(FEATURES)


def display_value(f, v):
    if f in OPTIONS:
        return OPTIONS[f][int(v)]
    unit = NUMBER_INPUTS[f][3]
    text = f"{v:.1f}" if f == "oldpeak" else f"{int(v)}"
    return f"{text} {unit}".strip()


def gauge(probability, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={"suffix": "%", "valueformat": ".0f", "font": {"size": 44}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "ticksuffix": "%"},
            "bar": {"color": color, "thickness": 0.32},
            "steps": [
                {"range": [0, 30], "color": "rgba(43,138,110,0.14)"},
                {"range": [30, 60], "color": "rgba(201,138,27,0.14)"},
                {"range": [60, 100], "color": "rgba(184,50,74,0.14)"},
            ],
            "borderwidth": 0,
        },
    ))
    fig.update_layout(height=240, margin=dict(l=40, r=40, t=24, b=0))
    return fig


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("Heart disease risk explorer")
st.caption(
    f"Three machine-learning models trained on {METRICS['dataset']['rows_used']} patients from the "
    "UCI Cleveland heart disease study. An educational project: it does not diagnose anyone, "
    "and it is no substitute for a doctor."
)

tab_predict, tab_models, tab_about = st.tabs(["Estimate risk", "How good are the models?", "About the data"])

# ---------------------------------------------------------------------------
# Tab 1: Estimate risk
# ---------------------------------------------------------------------------

with tab_predict:
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        b1, b2, b3 = st.columns(3)
        b1.button("Load lower-risk example", on_click=set_patient, args=(METRICS["examples"]["lower_risk"],),
                  use_container_width=True, help="A real patient from the test data without heart disease")
        b2.button("Load higher-risk example", on_click=set_patient, args=(METRICS["examples"]["higher_risk"],),
                  use_container_width=True, help="A real patient from the test data with heart disease")
        b3.button("Reset to typical values", on_click=set_patient, args=(default_values(),),
                  use_container_width=True)

        def number(f):
            lo, hi, step, unit = NUMBER_INPUTS[f]
            label = f"{LABELS[f]} ({unit})" if unit else LABELS[f]
            st.number_input(label, min_value=lo, max_value=hi, step=step, key=f, help=HELP[f],
                            format="%.1f" if f == "oldpeak" else "%d")

        def choice(f, horizontal=False):
            opts = OPTIONS[f]
            if horizontal:
                st.radio(LABELS[f], list(opts), format_func=opts.get, key=f, help=HELP[f], horizontal=True)
            else:
                st.selectbox(LABELS[f], list(opts), format_func=opts.get, key=f, help=HELP[f])

        with st.container(border=True):
            st.markdown("##### The patient")
            c1, c2 = st.columns(2)
            with c1:
                number("age")
            with c2:
                choice("sex", horizontal=True)
            c1, c2 = st.columns(2)
            with c1:
                number("trestbps")
            with c2:
                number("chol")
            choice("fbs", horizontal=True)

        with st.container(border=True):
            st.markdown("##### Symptoms and exercise test")
            choice("cp")
            c1, c2 = st.columns(2)
            with c1:
                number("thalach")
            with c2:
                number("oldpeak")
            c1, c2 = st.columns(2)
            with c1:
                choice("slope")
            with c2:
                choice("exang", horizontal=True)

        with st.container(border=True):
            st.markdown("##### Heart scans")
            c1, c2 = st.columns(2)
            with c1:
                choice("restecg")
            with c2:
                choice("thal")
            choice("ca", horizontal=True)

    # ---- results ----
    patient = patient_frame()
    probabilities = {k: float(m.predict_proba(patient)[0, 1]) for k, m in MODELS.items()}

    with right:
        with st.container(border=True):
            main = st.segmented_control(
                "Model", options=list(MODEL_LABELS), format_func=MODEL_LABELS.get,
                default=BEST, key="main_model",
            ) or BEST
            p = probabilities[main]
            band, band_text = risk_band(p)

            st.plotly_chart(gauge(p, COLORS[band]), use_container_width=True, config={"displayModeBar": False})
            st.markdown(f"#### :{ {'lower': 'green', 'moderate': 'orange', 'higher': 'red'}[band] }[{band_text}]")
            st.write(
                f"The **{MODEL_LABELS[main]}** model puts the chance of heart disease at **{p:.0%}** for "
                f"these values. In the study, {METRICS['dataset']['disease_rate']:.0%} of patients had heart disease."
            )

            # Out-of-range warnings
            outside = [LABELS[f] for f in NUMBER_INPUTS
                       if not RANGES[f]["min"] <= st.session_state[f] <= RANGES[f]["max"]]
            if outside:
                st.warning(
                    "Outside the range of the training data: " + ", ".join(outside) +
                    ". The models have never seen values like these, so treat the estimate with extra caution.",
                    icon="⚠️",
                )

        with st.container(border=True):
            st.markdown("##### All three models")
            order = sorted(probabilities, key=probabilities.get)
            fig = go.Figure(go.Bar(
                x=[probabilities[k] * 100 for k in order],
                y=[MODEL_LABELS[k] for k in order],
                orientation="h",
                marker_color=[COLORS[risk_band(probabilities[k])[0]] for k in order],
                text=[f"{probabilities[k]:.0%}" for k in order], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}: %{x:.0f}%<extra></extra>",
            ))
            fig.update_layout(height=170, margin=dict(l=0, r=44, t=4, b=0),
                              xaxis=dict(range=[0, 100], ticksuffix="%", showgrid=True), yaxis=dict(title=None))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            spread = max(probabilities.values()) - min(probabilities.values())
            if spread > 0.25:
                st.caption("The models disagree a lot for this patient, a sign the case is borderline.")
            else:
                st.caption("The models broadly agree for this patient.")

        with st.container(border=True):
            st.markdown("##### What moved the estimate")
            contrib = contributions(patient)
            top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(6)[::-1]
            fig = go.Figure(go.Bar(
                x=top.values,
                y=[f"{LABELS[f]}: {display_value(f, st.session_state[f])}" for f in top.index],
                orientation="h",
                marker_color=[COLORS["higher"] if v > 0 else COLORS["lower"] for v in top.values],
                hovertemplate="%{y}<extra></extra>",
            ))
            fig.update_layout(height=250, margin=dict(l=0, r=8, t=4, b=0),
                              xaxis=dict(title="Pulls the estimate down  ←   →  Pushes it up",
                                         zeroline=True, showticklabels=False),
                              yaxis=dict(title=None))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                "Based on the Logistic Regression model, compared with an average patient in the data. "
                "Red inputs raise the estimate, green inputs lower it."
            )

# ---------------------------------------------------------------------------
# Tab 2: How good are the models?
# ---------------------------------------------------------------------------

with tab_models:
    d = METRICS["dataset"]
    st.write(
        f"The {d['rows_used']} patients were split into **{d['train_rows']} for training** and "
        f"**{d['test_rows']} held back for testing**. Each model was also checked with **5-fold "
        "cross-validation** on the training patients: trained five times, each time tested on a "
        "different fifth. The ± value shows how much the score moved between those five runs."
    )

    metric_names = {"accuracy": "Accuracy", "recall": "Recall", "precision": "Precision",
                    "f1": "F1 score", "roc_auc": "ROC-AUC"}
    rows = []
    for key, m in METRICS["models"].items():
        row = {"Model": m["label"] + (" (best)" if key == BEST else "")}
        for mk, mlabel in metric_names.items():
            row[f"{mlabel} (CV)"] = f"{m['cv'][mk]['mean']:.0%} ± {m['cv'][mk]['std']:.0%}" if mk != "roc_auc" \
                else f"{m['cv'][mk]['mean']:.2f} ± {m['cv'][mk]['std']:.2f}"
        row["Accuracy (test)"] = f"{m['test']['accuracy']:.0%}"
        row["Recall (test)"] = f"{m['test']['recall']:.0%}"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    with st.expander("What do these scores mean?"):
        st.markdown(
            "- **Accuracy**: share of all patients classified correctly.\n"
            "- **Recall**: of the patients who really had heart disease, the share the model caught. "
            "For a screening tool this matters most, because a missed case is the costly mistake.\n"
            "- **Precision**: of the patients the model flagged, the share who really had heart disease.\n"
            "- **F1 score**: a balance of precision and recall.\n"
            "- **ROC-AUC**: how well the model ranks sick patients above healthy ones, from 0.5 "
            "(coin toss) to 1.0 (perfect)."
        )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("##### ROC curves on the test patients")
            fig = go.Figure()
            for key, m in METRICS["models"].items():
                fig.add_trace(go.Scatter(x=m["roc_curve"]["fpr"], y=m["roc_curve"]["tpr"], mode="lines",
                                         name=f"{m['label']} (AUC {m['test']['roc_auc']:.2f})",
                                         line=dict(width=2.5, color=MODEL_COLORS[key])))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Coin toss",
                                     line=dict(dash="dot", color=COLORS["neutral"], width=1.5)))
            fig.update_layout(height=380, margin=dict(l=0, r=0, t=8, b=0),
                              xaxis_title="Healthy patients wrongly flagged", yaxis_title="Sick patients caught",
                              legend=dict(orientation="h", y=-0.25), xaxis_tickformat=".0%", yaxis_tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.markdown("##### Confusion matrix on the test patients")
            cm_model = st.selectbox("Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get,
                                    index=list(MODEL_LABELS).index(BEST), key="cm_model")
            (tn, fp), (fn, tp) = METRICS["models"][cm_model]["confusion_matrix"]
            fig = go.Figure(go.Heatmap(
                z=[[tn, fp], [fn, tp]],
                x=["Predicted: no disease", "Predicted: disease"],
                y=["Actually: no disease", "Actually: disease"],
                text=[[f"{tn}<br>correct", f"{fp}<br>false alarm"], [f"{fn}<br>missed", f"{tp}<br>correct"]],
                texttemplate="%{text}", textfont={"size": 15},
                colorscale=[[0, "rgba(123,135,148,0.10)"], [1, "rgba(43,138,110,0.55)"]], showscale=False,
                hoverinfo="skip",
            ))
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=8, b=0),
                              xaxis=dict(showgrid=False), yaxis=dict(autorange="reversed", showgrid=False))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.caption(f"{fn} of {fn + tp} patients with heart disease were missed by this model.")

    with st.container(border=True):
        st.markdown("##### Which inputs the Random Forest relies on most")
        imp = pd.Series(METRICS["models"]["random_forest"]["feature_importance"]).sort_values()
        fig = go.Figure(go.Bar(x=imp.values, y=[LABELS[f] for f in imp.index], orientation="h",
                               marker_color="#3d6b8f", hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_layout(height=420, margin=dict(l=0, r=0, t=8, b=0), xaxis_title="Importance")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    params = METRICS["models"]["decision_tree"].get("best_params")
    if params:
        st.caption(
            f"The Decision Tree is pruned: cross-validation chose a maximum depth of {params['max_depth']} "
            f"and at least {params['min_samples_leaf']} patients per leaf, so it cannot simply memorise the training data."
        )

# ---------------------------------------------------------------------------
# Tab 3: About the data
# ---------------------------------------------------------------------------

with tab_about:
    d = METRICS["dataset"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients in the study", d["rows_raw"])
    c2.metric("Used after cleaning", d["rows_used"], help="6 patients had missing test results and were removed")
    c3.metric("Had heart disease", f"{d['disease_rate']:.0%}")
    c4.metric("Inputs per patient", len(FEATURES))

    st.markdown("##### The dataset")
    st.write(
        "Patient records from the Cleveland Clinic Foundation, donated in 1988 to the UCI Machine "
        "Learning Repository (Janosi, Steinbrunn, Pfisterer and Detrano, *Heart Disease*, "
        "doi:[10.24432/C52P4X](https://doi.org/10.24432/C52P4X), CC BY 4.0). The original label runs "
        "from 0 (no disease) to 4; this project predicts presence (1 to 4) versus absence (0)."
    )

    st.markdown("##### What each input means")
    st.markdown("\n".join(f"- **{LABELS[f]}** (`{f}`): {HELP[f]}" for f in FEATURES))

    st.markdown("##### Limitations")
    st.markdown(
        "- **Small and old data**: about 300 patients from one US hospital in the 1980s. Results may "
        "not hold for other populations today.\n"
        "- **Uncertain scores**: with 60 test patients, one patient changes accuracy by almost 2%. "
        "That is why the cross-validation spread (±) is shown.\n"
        "- **Hospital patients only**: everyone in the study was already being checked for heart "
        "disease, so the estimates do not apply to the general public.\n"
        "- **Not a diagnosis**: a real diagnosis needs a doctor, the full history and more tests."
    )

    st.markdown("##### Credits")
    st.write(
        "Original project built together by a team of three: Kavya Arunkumar "
        "([kavyaarunkumar006-aru](https://github.com/kavyaarunkumar006-aru)), Kusuma "
        "([kusumalingaraju](https://github.com/kusumalingaraju)) and Moksha. "
        "Reworked and extended in this fork by Kavya Arunkumar."
    )
