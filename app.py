"""Streamlit app: Household Appliance Energy Consumption Prediction (educational).
Run:  streamlit run app.py
"""
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import common as C

st.set_page_config(page_title="Appliance Energy Predictor", page_icon="⚡", layout="wide")
ART, FIG = C.ART_DIR, C.FIG_DIR

if not (ART / "results.json").exists():
    st.error("No trained models found. Run `python train.py` first (see README).")
    st.stop()


@st.cache_resource
def load_models():
    return {k: joblib.load(ART / f"model_{k}.joblib") for k in C.FEATURE_SETS}


@st.cache_data
def load_results():
    return json.load(open(ART / "results.json"))


@st.cache_data
def load_test():
    raw = C.load_raw(json.load(open(ART / "results.json"))["data_path"])
    df = C.prepare(raw)
    return C.split_dev_test(df)[1]


models, R = load_models(), load_results()
LABEL = {"env_only": "Environment + time only", "with_history": "Environment + time + past consumption"}
UNITS = {**{f"T{i}": "°C" for i in range(1, 10)}, **{f"RH_{i}": "%" for i in range(1, 10)},
         "T_out": "°C", "Press_mm_hg": "mmHg", "RH_out": "%", "Windspeed": "m/s", "Visibility": "km", "Tdewpoint": "°C"}
NAMES = {"T1": "Kitchen", "T2": "Living room", "T3": "Laundry room", "T4": "Office", "T5": "Bathroom",
         "T6": "Outside (north wall)", "T7": "Ironing room", "T8": "Teenager room", "T9": "Parents room"}
rng = R["input_ranges"]

st.title("⚡ Household Appliance Energy Consumption Predictor")
st.caption("AIT511 Machine Learning - Project II. **Educational prediction only** - not for billing, safety or grid-control decisions.")

tab_pred, tab_cmp, tab_imp, tab_diag, tab_about = st.tabs(["🔮 Predict", "📊 Model comparison", "🔍 Feature importance", "🩺 Diagnostics", "ℹ️ About & limitations"])


# ---------------- Predict ----------------
def set_defaults():
    for c in C.RAW_INPUTS + C.LAG_COLS:
        st.session_state[f"in_{c}"] = float(rng[c]["median"])
    st.session_state["in_date"] = pd.Timestamp("2016-04-20").date()
    st.session_state["in_time"] = pd.Timestamp("2016-04-20 18:00").time()


def load_sample(i):
    test = load_test()
    row = test.iloc[int(i)]
    for c in C.RAW_INPUTS + C.LAG_COLS:
        st.session_state[f"in_{c}"] = float(row[c])
    st.session_state["in_date"] = row["date"].date()
    st.session_state["in_time"] = row["date"].time()
    st.session_state["actual"] = float(row[C.TARGET])


if "in_T1" not in st.session_state:
    set_defaults()

with tab_pred:
    left, right = st.columns([3, 2])
    with left:
        variant = st.radio("Model variant", list(C.FEATURE_SETS), format_func=LABEL.get, horizontal=True,
                           help="The history variant also needs recent appliance consumption readings.")
        c1, c2 = st.columns(2)
        c1.date_input("Date", key="in_date"); c2.time_input("Time (10-min slot)", key="in_time", step=600)
        with st.expander("🏠 Indoor temperatures (°C)", expanded=True):
            cols = st.columns(4)
            for j, c in enumerate([f"T{i}" for i in range(1, 10)]):
                cols[j % 4].number_input(f"{c} {NAMES[c]}", min_value=float(rng[c]["min"]) - 5, max_value=float(rng[c]["max"]) + 5,
                                         step=0.1, key=f"in_{c}")
        with st.expander("💧 Indoor humidity (%)"):
            cols = st.columns(4)
            for j, c in enumerate([f"RH_{i}" for i in range(1, 10)]):
                cols[j % 4].number_input(f"{c} {NAMES[f'T{c[3:]}']}", min_value=0.0, max_value=100.0, step=0.5, key=f"in_{c}")
        with st.expander("🌤️ Outdoor weather", expanded=True):
            cols = st.columns(3)
            for j, c in enumerate(C.WEATHER_COLS):
                cols[j % 3].number_input(f"{c} ({UNITS[c]})", min_value=float(rng[c]["min"]) - 10, max_value=float(rng[c]["max"]) + 10,
                                         step=0.1, key=f"in_{c}")
        if variant == "with_history":
            with st.expander("🕒 Recent appliance consumption (Wh per 10 min)", expanded=True):
                cols = st.columns(3)
                labels = {"app_lag1": "10 min ago", "app_lag2": "20 min ago", "app_lag3": "30 min ago", "app_lag6": "60 min ago",
                          "app_roll6": "Mean of previous hour", "app_roll36": "Mean of previous 6 h"}
                for j, c in enumerate(C.LAG_COLS):
                    cols[j % 3].number_input(labels[c], min_value=0.0, max_value=2000.0, step=10.0, key=f"in_{c}")
        b1, b2 = st.columns(2)
        b1.button("Reset to typical values", on_click=set_defaults)
        n_test = len(load_test())
        idx = b2.number_input("…or load real test sample #", 0, n_test - 1, 0, help="Loads a real, unseen record from the held-out test period.")
        b2.button("Load sample", on_click=load_sample, args=(idx,))

    with right:
        st.subheader("Prediction")
        when = pd.Timestamp.combine(st.session_state["in_date"], st.session_state["in_time"])
        inputs = {c: st.session_state[f"in_{c}"] for c in C.RAW_INPUTS}
        hist = {c: st.session_state[f"in_{c}"] for c in C.LAG_COLS} if variant == "with_history" else None
        row = C.make_row(inputs, when, hist)
        feats = C.FEATURE_SETS[variant]
        pred = float(max(models[variant].predict(row[feats])[0], 0.0))
        lo, hi = R["sets"][variant]["resid_q10_q90"]
        st.metric("Predicted appliance energy", f"{pred:,.0f} Wh / 10 min")
        st.write(f"≈ **{pred * 6:,.0f} W** average power over this interval.")
        st.write(f"Empirical 80% interval: **{max(pred + lo, 0):,.0f} – {pred + hi:,.0f} Wh** (from test-set residuals).")
        if "actual" in st.session_state:
            st.info(f"Actual value of the last loaded test sample: {st.session_state['actual']:.0f} Wh "
                    "(only meaningful right after clicking 'Load sample', before editing inputs).")
        S = R["sets"][variant]
        st.caption(f"Model: **{S['final_model']}** ({S['final_config']}). Test MAE {S['test']['mae']:.1f} Wh, R² {S['test']['r2']:.2f}.")
        st.warning("Educational estimate. Spikes caused by occupant activity are inherently hard to predict.")

# ---------------- Comparison ----------------
with tab_cmp:
    st.subheader("Cross-validated model comparison (time-ordered folds)")
    sel = st.selectbox("Feature set", list(C.FEATURE_SETS), format_func=LABEL.get, key="cmp_sel")
    d = pd.DataFrame(R["sets"][sel]["models"])[["model", "group", "config", "cv_mae", "cv_mae_std", "cv_rmse", "cv_r2"]].sort_values("cv_mae")
    d.columns = ["Model", "Group", "Best config", "CV MAE", "± sd", "CV RMSE", "CV R²"]
    st.dataframe(d.round(3), use_container_width=True, hide_index=True)
    st.image(str(FIG / "model_comparison.png"), caption="CV MAE for all models (lower is better)")
    st.subheader("Final held-out test results")
    t = pd.DataFrame({LABEL[k]: v["test"] for k, v in R["sets"].items()}).T[["mae", "rmse", "r2"]]
    t.insert(0, "Final model", [R["sets"][k]["final_model"] for k in R["sets"]])
    st.dataframe(t.round(3), use_container_width=True)

# ---------------- Importance ----------------
with tab_imp:
    st.subheader("Permutation importance (test set)")
    sel = st.selectbox("Feature set", list(C.FEATURE_SETS), format_func=LABEL.get, key="imp_sel")
    pi = pd.read_csv(ART / f"perm_importance_{sel}.csv").head(15)
    st.bar_chart(pi.set_index("feature")["importance"])
    st.caption("Increase in MAE (Wh) when a feature is shuffled. Shows predictive association, not causation.")
    cf = ART / f"ridge_coef_{sel}.csv"
    if cf.exists():
        st.subheader("Ridge standardised coefficients (linear view)")
        st.bar_chart(pd.read_csv(cf).head(15).set_index("feature")["std_coef"])

# ---------------- Diagnostics ----------------
with tab_diag:
    st.subheader("Test-set diagnostics")
    st.image(str(FIG / "residuals_scatter.png"), caption="Actual vs predicted and residual plots")
    st.image(str(FIG / "residual_diagnostics.png"), caption="Residual distribution, drift and error by hour")
    st.image(str(FIG / "test_timeline.png"), caption="Last three days of the test period")

# ---------------- About ----------------
with tab_about:
    st.markdown("""
### Problem
Predict the electricity used by household appliances (Wh per 10 minutes) from indoor temperature/humidity,
outdoor weather and time. Data: UCI *Appliances Energy Prediction* (one low-energy house in Belgium, ~4.5 months, 10-minute sampling).

### How it was built
* Chronological split: first 80 % for development (time-ordered cross-validation), last 20 % as a held-out test.
* Pipelines fitted on training folds only (scaling, PCA/clustering inside the pipeline). History features use past values only.
* 17+ model configurations compared (OLS, polynomial, Ridge, Lasso, Bayesian Ridge, trees, bagging, random forest, gradient boosting, log-target variants, PCA/K-Means/GMM-augmented models).

### Intended use
Educational demonstration of a regression workflow for time-dependent data.

### Limitations
* One house and one season - will not generalise to other homes without retraining.
* Occupant behaviour (cooking, laundry) causes spikes that sensors do not capture; large errors on spikes are expected.
* The environment-only model uses same-time sensor readings (nowcasting), not multi-step forecasts.
* Not a billing tool, not for safety or grid control. Fine-grained energy data can reveal household routines (privacy).
""")
