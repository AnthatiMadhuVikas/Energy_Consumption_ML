"""Generates Appliance_Energy_Project.ipynb (nbformat 4) without needing nbformat installed."""
import json, sys
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
# Household Appliance Energy Consumption Prediction
**AIT511 - Machine Learning - Project II**

Workflow: **EDA → Preprocessing → Model training → Evaluation → Save model**, then the Streamlit app (`app.py`) loads the saved model.

* Dataset: UCI *Appliances Energy Prediction* (`data/energydata_complete.csv`), target = `Appliances` (Wh per 10 min).
* Validation: chronological (last 20 % = test set, time-ordered CV on the rest) - no shuffling, no future information.
* Run the cells top to bottom (**Run All**). Set `FAST` in the first code cell.
""")
md("## 0. Setup")
code('''
import json, time, warnings
import joblib, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

import common as C                      # feature engineering + shared helpers (also used by app.py)
from train import zoo, metrics, fmt_params, persistence_cv, SCORING, SEED

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3, "font.size": 9})
C.ART_DIR.mkdir(exist_ok=True); C.FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- CONFIG ----------------
FAST = True          # True: reduced grids (about 20-40 min).  False: full grids (1-3 h).
DATA_PATH = C.DEFAULT_DATA
SMOKE_ROWS = None    # leave None. (Only for quick code tests: e.g. 3000)
import os
if os.environ.get("NB_SMOKE_ROWS"): SMOKE_ROWS = int(os.environ["NB_SMOKE_ROWS"])
print("FAST =", FAST, "| data:", DATA_PATH)
''')

md("""
## 1. Load data
We read the CSV and run basic quality checks: shape, time range, regular sampling, missing values, duplicates.
""")
code('''
raw = C.load_raw(DATA_PATH)
if SMOKE_ROWS: raw = raw.iloc[:SMOKE_ROWS]
print("Shape:", raw.shape, "| from", raw["date"].min(), "to", raw["date"].max())
print("Missing values:", int(raw.isna().sum().sum()), "| duplicate rows:", int(raw.drop(columns="date").duplicated().sum()))
print("Timestamp gaps:\\n", raw["date"].diff().dropna().value_counts().head(3))
display(raw.head())
display(raw.describe().T.round(2))
''')

md("""
## 2. Exploratory Data Analysis
We build the modelling table (features are explained in Section 3) and split it **chronologically**. All EDA below uses the **development set only (first 80 %)** so the test period stays unseen.
""")
code('''
df = C.prepare(raw)                      # time + engineered + past-consumption features
dev, test = C.split_dev_test(df)         # last 20 % = test
raw_dev = raw[raw["date"] <= dev["date"].max()]
y = dev[C.TARGET]
print(f"Development rows: {len(dev):,}  ({dev['date'].min():%Y-%m-%d} to {dev['date'].max():%Y-%m-%d})")
print(f"Test rows:        {len(test):,}  ({test['date'].min():%Y-%m-%d} to {test['date'].max():%Y-%m-%d})")
''')
md("### 2.1 Target distribution")
code('''
q1, q3 = y.quantile([.25, .75]); fence = q3 + 1.5 * (q3 - q1)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
ax[0].hist(y, bins=60, color="#3b6ea5"); ax[0].axvline(fence, color="r", ls="--", label="IQR fence"); ax[0].legend(); ax[0].set(title="Appliances (Wh/10 min)")
ax[1].hist(np.log1p(y), bins=60, color="#5aa469"); ax[1].set(title="log(1 + Appliances)")
ax[2].boxplot(y); ax[2].set(title="Box plot")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "nb_target_distribution.png"); plt.show()
print(f"mean {y.mean():.1f} | median {y.median():.1f} | std {y.std():.1f} | max {y.max():.0f}")
print(f"skew {y.skew():.2f} (log1p: {np.log1p(y).skew():.2f}) | {100*(y>fence).mean():.1f}% of rows above the IQR fence ({fence:.0f} Wh)")
''')
md("""
**Observation guide (write your own in the viva):** the target is strongly right-skewed. Peaks are real appliance events, so we **keep** them (no outlier deletion) and use MAE as the primary metric; a log-target is tested as an experiment.
""")
md("### 2.2 Temporal behaviour")
code('''
daily = dev.set_index("date")[C.TARGET].resample("D").mean()
hourly = dev.assign(h=dev["date"].dt.hour, we=dev["is_weekend"]).groupby(["we", "h"])[C.TARGET].mean().unstack(0)
hourly.columns = ["Weekday", "Weekend"]
lags = np.arange(1, 150); acf = [y.autocorr(int(k)) for k in lags]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
ax[0].plot(daily.index, daily.values); ax[0].set(title="Daily mean consumption"); ax[0].tick_params(axis="x", rotation=30)
hourly.plot(ax=ax[1], marker="o", ms=3); ax[1].set(title="Mean by hour of day", xlabel="Hour")
ax[2].bar(lags, acf); ax[2].set(title="Autocorrelation (lag = 10-min steps)", xlabel="Lag")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "nb_temporal.png"); plt.show()
print("ACF lag1 %.2f | lag6 (1h) %.2f | lag36 (6h) %.2f | lag144 (24h) %.2f" % tuple(y.autocorr(k) for k in (1, 6, 36, 144)))
print("Peak hour weekday:", int(hourly["Weekday"].idxmax()), "| weekend:", int(hourly["Weekend"].idxmax()))
''')
md("""
Strong short-term autocorrelation means the data are **time dependent** → random shuffling would leak information, and *past consumption* is a candidate feature set.
""")
md("### 2.3 Relationships and collinearity")
code('''
cols = [C.TARGET] + C.EXCLUDED + C.RAW_INPUTS
corr = raw_dev[cols].corr()[C.TARGET].drop(C.TARGET)
top = corr.reindex(corr.abs().sort_values(ascending=False).index)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
top.head(20)[::-1].plot.barh(ax=ax[0], color="#3b6ea5"); ax[0].set(title="Pearson correlation with target (top 20)")
feats = list(top.head(14).index) + [C.TARGET]; cm = raw_dev[feats].corr().values
im = ax[1].imshow(cm, cmap="coolwarm", vmin=-1, vmax=1); ax[1].set_xticks(range(len(feats))); ax[1].set_xticklabels(feats, rotation=90)
ax[1].set_yticks(range(len(feats))); ax[1].set_yticklabels(feats); ax[1].grid(False); plt.colorbar(im, ax=ax[1], shrink=.8)
plt.tight_layout(); plt.savefig(C.FIG_DIR / "nb_correlation.png"); plt.show()
print("rv1 / rv2 correlation with target (random noise columns):", round(corr["rv1"], 3), round(corr["rv2"], 3))
Xc = dev[C.ENV_FEATURES].corr().abs().to_numpy(copy=True); np.fill_diagonal(Xc, 0); iu = np.triu_indices_from(Xc, 1)
print("Feature pairs with |r| > 0.9:", int((Xc[iu] > .9).sum()))
for k in np.argsort(-Xc[iu])[:5]: print("  ", C.ENV_FEATURES[iu[0][k]], "-", C.ENV_FEATURES[iu[1][k]], round(Xc[iu][k], 3))
''')
md("""
No single variable is strongly correlated with the target; many sensors are highly collinear. This motivates regularised models (Ridge/Lasso), PCA, and non-linear models. `rv1`/`rv2` are pure noise.
""")
md("### 2.4 Dimensionality reduction and unsupervised exploration (PCA, K-Means, GMM)")
code('''
Z = StandardScaler().fit_transform(dev[C.ENV_FEATURES])
pca = PCA().fit(Z); cum = np.cumsum(pca.explained_variance_ratio_)
print("PCA: 1st component %.1f%% | components for 90/95/99%% variance: %d / %d / %d (of %d)" % (
      100 * pca.explained_variance_ratio_[0], np.searchsorted(cum, .9) + 1, np.searchsorted(cum, .95) + 1, np.searchsorted(cum, .99) + 1, Z.shape[1]))
idx = np.random.RandomState(0).choice(len(Z), min(4000, len(Z)), replace=False)
ks = list(range(2, 11)); inertia, sil, bic = [], [], []
for k in ks:
    km = KMeans(k, n_init=5, random_state=0).fit(Z); inertia.append(km.inertia_)
    sil.append(silhouette_score(Z[idx], km.labels_[idx]))
    bic.append(GaussianMixture(k, covariance_type="diag", random_state=0).fit(Z).bic(Z))
fig, ax = plt.subplots(1, 4, figsize=(15, 3))
ax[0].plot(range(1, len(cum) + 1), cum, marker="o", ms=3); ax[0].axhline(.95, color="r", ls="--"); ax[0].set(title="PCA cumulative variance")
ax[1].plot(ks, inertia, marker="o"); ax[1].set(title="K-Means elbow")
ax[2].plot(ks, sil, marker="o", color="g"); ax[2].set(title="Silhouette")
ax[3].plot(ks, bic, marker="o", color="m"); ax[3].set(title="GMM BIC")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "nb_pca_clusters.png"); plt.show()
kb = ks[int(np.argmax(sil))]; km = KMeans(kb, n_init=10, random_state=0).fit(Z)
prof = dev.assign(cluster=km.labels_).groupby("cluster")[C.TARGET].agg(["mean", "median", "count"]).round(1)
print(f"Best K-Means k by silhouette = {kb}; best GMM k by BIC = {ks[int(np.argmin(bic))]}")
display(prof)
''')
md("""
PCA shows the sensors are redundant, so it is worth testing PCA before the regressors. Clusters are only useful if their mean target differs; we test them as **extra features** in Section 4 (fitted on training folds only).
""")

md("""
## 3. Preprocessing and feature engineering
Everything is **leakage-safe**:

| Step | What | Why |
|---|---|---|
| Drop `rv1`, `rv2` | random noise columns | no information |
| Drop `lights` | another energy meter measured at the same time as the target | not available in a realistic prediction |
| Time features | `hour_sin`, `hour_cos`, `dow`, `is_weekend` | cyclic encoding of time of day; weekday effect |
| Engineered | `T_in_mean`, `RH_in_mean`, `T_diff_in_out` | compact indoor state / heating gradient |
| History (2nd feature set) | `app_lag1/2/3/6`, `app_roll6`, `app_roll36` | past consumption only (`shift(>=1)`) |
| Scaling / PCA / clustering | inside sklearn **Pipelines** | re-fitted on every training fold only |
| Split | last 20 % test; expanding-window CV on the rest with a 6-hour gap | respects time order |
""")
code('''
print("env_only features      :", len(C.ENV_FEATURES))
print("with_history features  :", len(C.HIST_FEATURES))
display(dev[C.HIST_FEATURES].head(3).T.round(2).head(12))

# ---- leakage checks ----
assert dev["date"].max() < test["date"].min(), "test must be after development data"
assert np.allclose(df["app_lag1"].iloc[1:].values, df[C.TARGET].iloc[:-1].values), "lag1 must equal previous target"
assert np.allclose(df["app_roll6"].iloc[10], df[C.TARGET].iloc[4:10].mean()), "rolling mean must use past rows only"
print("Leakage checks passed: lags/rolling use only the past; test period is strictly after development period.")

cv = TimeSeriesSplit(C.CV_SPLITS, gap=C.CV_GAP)
fig, ax = plt.subplots(figsize=(10, 2.6))
for i, (tr, va) in enumerate(cv.split(dev)):
    ax.barh(i, len(tr), color="#3b6ea5"); ax.barh(i, len(va), left=va[0], color="#e0a030")
ax.barh(C.CV_SPLITS, len(dev), color="#3b6ea5", alpha=.5); ax.barh(C.CV_SPLITS, len(test), left=len(dev), color="#5aa469")
ax.set_yticks(range(C.CV_SPLITS + 1)); ax.set_yticklabels([f"fold {i+1}" for i in range(C.CV_SPLITS)] + ["final"]); ax.grid(False); ax.invert_yaxis()
ax.set_title("Expanding-window CV (blue train, orange validation) + held-out test (green)"); plt.tight_layout(); plt.show()
''')

md("""
## 4. Model training and experimentation
Models (all from the course): OLS, polynomial regression + Ridge, Ridge, Lasso, Bayesian Ridge, Decision Tree, Bagging, Random Forest, Gradient Boosting, log-target variants, and PCA / K-Means / GMM-augmented models, plus baselines. Each is tuned with `GridSearchCV` on the time-ordered folds, selection metric = **CV MAE**.

Each finished model is cached on disk, so if the run is interrupted just **run the cell again** and it resumes.
""")
code('''
models_def = zoo(FAST)
display(pd.DataFrame([{"model": n, "group": g, "grid": str(grid) if grid else "-"} for n, (g, e, grid) in models_def.items()]))
''')
code('''
cache_dir = C.ART_DIR / ("cache_fast" if FAST else "cache"); cache_dir.mkdir(exist_ok=True)
if SMOKE_ROWS: cache_dir = C.ART_DIR / "cache_smoke"; cache_dir.mkdir(exist_ok=True)
ALL_ROWS, FITTED = {}, {}
for set_name, feats in C.FEATURE_SETS.items():
    print(f"\\n===== Feature set: {set_name} ({len(feats)} features) =====")
    Xd, yd = dev[feats], dev[C.TARGET]
    rows, fitted = [], {}
    for name, (group, est, grid) in zoo(FAST).items():
        cf = cache_dir / f"{set_name}__{name.replace(' ', '_').replace('/', '_')}.joblib"
        if cf.exists():
            row, best_est = joblib.load(cf); rows.append(row); fitted[name] = best_est; print(f"  [cached] {name}"); continue
        t0 = time.time()
        gs = GridSearchCV(est, grid, cv=cv, scoring=SCORING, refit="mae", n_jobs=-1).fit(Xd, yd)
        i, r = gs.best_index_, gs.cv_results_
        row = {"model": name, "group": group, "config": fmt_params(gs.best_params_), "n_candidates": int(len(r["params"])),
               "cv_mae": -float(r["mean_test_mae"][i]), "cv_mae_std": float(r["std_test_mae"][i]),
               "cv_rmse": -float(r["mean_test_rmse"][i]), "cv_rmse_std": float(r["std_test_rmse"][i]),
               "cv_r2": float(r["mean_test_r2"][i]), "cv_r2_std": float(r["std_test_r2"][i]), "fit_seconds": round(time.time() - t0, 1)}
        rows.append(row); fitted[name] = gs.best_estimator_; joblib.dump((row, gs.best_estimator_), cf)
        print(f"  {name:36s} CV-MAE {row['cv_mae']:7.2f}  RMSE {row['cv_rmse']:7.2f}  R2 {row['cv_r2']:6.3f}  ({row['fit_seconds']}s)")
    if set_name == "with_history":
        m, s = persistence_cv(Xd, yd, cv)
        rows.append({"model": "Persistence (y[t] = y[t-1])", "group": "Baseline", "config": "no training", "n_candidates": 0,
                     "cv_mae": m["mae"], "cv_mae_std": s["mae"], "cv_rmse": m["rmse"], "cv_rmse_std": s["rmse"],
                     "cv_r2": m["r2"], "cv_r2_std": s["r2"], "fit_seconds": 0.0})
    ALL_ROWS[set_name], FITTED[set_name] = rows, fitted
print("\\nTraining finished.")
''')
md("### 4.1 Consolidated model-comparison tables (cross-validation)")
code('''
for set_name in C.FEATURE_SETS:
    d = pd.DataFrame(ALL_ROWS[set_name]).sort_values("cv_mae")
    print(f"\\n=== {set_name} ===")
    display(d[["model", "group", "config", "cv_mae", "cv_mae_std", "cv_rmse", "cv_r2"]].round(3).reset_index(drop=True))

fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
for a, sn in zip(ax, C.FEATURE_SETS):
    d = pd.DataFrame(ALL_ROWS[sn]).sort_values("cv_mae", ascending=False)
    a.barh(d["model"], d["cv_mae"], xerr=d["cv_mae_std"], color=["#999" if g == "Baseline" else "#3b6ea5" for g in d["group"]])
    a.set(title=f"CV MAE - {sn}", xlabel="MAE (Wh)")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "model_comparison.png"); plt.show()
''')

md("""
## 5. Evaluation on the held-out test set
For each feature set the model with the **lowest CV MAE** (baselines excluded) is chosen. Only that model touches the test set - once.

Metrics: **MAE** (primary, in Wh, robust to spikes), **RMSE** (penalises large errors), **R²**, MSE.
""")
code('''
RESULTS = {"data_path": str(DATA_PATH), "fast_mode": FAST, "n_dev": len(dev), "n_test": len(test),
           "cv": f"TimeSeriesSplit(n_splits={C.CV_SPLITS}, gap={C.CV_GAP}) on the development set",
           "primary_metric": "MAE (CV)", "sets": {}}
FINAL, PREDS = {}, {"date": test["date"].values, "actual": test[C.TARGET].values}
for set_name, feats in C.FEATURE_SETS.items():
    cand = [r for r in ALL_ROWS[set_name] if r["group"] != "Baseline"]
    best = min(cand, key=lambda r: r["cv_mae"]); mdl = FITTED[set_name][best["model"]]
    Xt, yt = test[feats], test[C.TARGET]
    p = np.clip(mdl.predict(Xt), 0, None)
    tm = metrics(yt, p); bm = metrics(yt, np.full(len(yt), dev[C.TARGET].mean()))
    pm = metrics(yt, Xt["app_lag1"]) if set_name == "with_history" else None
    RESULTS["sets"][set_name] = {"features": feats, "models": ALL_ROWS[set_name], "final_model": best["model"], "final_config": best["config"],
                                 "test": tm, "test_mean_baseline": bm, "test_persistence": pm,
                                 "resid_q10_q90": np.quantile(yt.values - p, [.1, .9]).tolist()}
    FINAL[set_name] = mdl; PREDS[f"pred_{set_name}"] = p
summary = []
for sn, S in RESULTS["sets"].items():
    summary.append({"feature set": sn, "final model": S["final_model"], **{f"test {k}": round(v, 3) for k, v in S["test"].items()}})
    summary.append({"feature set": sn, "final model": "(mean baseline)", **{f"test {k}": round(v, 3) for k, v in S["test_mean_baseline"].items()}})
    if S["test_persistence"]:
        summary.append({"feature set": sn, "final model": "(persistence baseline)", **{f"test {k}": round(v, 3) for k, v in S["test_persistence"].items()}})
display(pd.DataFrame(summary))
''')
md("### 5.1 Residual analysis")
code('''
pr = pd.DataFrame(PREDS)
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
for j, sn in enumerate(C.FEATURE_SETS):
    a_, p_ = pr["actual"], pr[f"pred_{sn}"]
    ax[0, j].hexbin(a_, p_, gridsize=40, cmap="viridis", mincnt=1, bins="log"); lim = [0, max(a_.max(), p_.max())]; ax[0, j].plot(lim, lim, "r--")
    ax[0, j].set(title=f"Actual vs predicted - {sn}", xlabel="Actual", ylabel="Predicted")
    ax[1, j].hexbin(p_, a_ - p_, gridsize=40, cmap="viridis", mincnt=1, bins="log"); ax[1, j].axhline(0, color="r")
    ax[1, j].set(title=f"Residuals vs predicted - {sn}", xlabel="Predicted", ylabel="Residual")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "residuals_scatter.png"); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
for sn, c in zip(C.FEATURE_SETS, ["#c0504d", "#3b6ea5"]):
    r_ = pr["actual"] - pr[f"pred_{sn}"]
    ax[0].hist(r_, bins=80, alpha=.55, color=c, label=sn, range=(-400, 400))
    ax[1].plot(pr["date"], r_.rolling(36).mean(), color=c, lw=.8, label=sn)
    h = pd.DataFrame({"h": pr["date"].dt.hour, "e": r_.abs()}).groupby("h")["e"].mean(); ax[2].plot(h.index, h.values, marker="o", ms=3, color=c, label=sn)
ax[0].set(title="Residual distribution"); ax[0].legend(); ax[1].set(title="Residual drift (6-h rolling mean)"); ax[1].tick_params(axis="x", rotation=30)
ax[2].set(title="MAE by hour of day", xlabel="Hour")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "residual_diagnostics.png"); plt.show()

last = pr[pr["date"] >= pr["date"].max() - pd.Timedelta(days=3)]
plt.figure(figsize=(11, 3.2)); plt.plot(last["date"], last["actual"], "k", lw=1, label="Actual")
for sn, c in zip(C.FEATURE_SETS, ["#c0504d", "#3b6ea5"]): plt.plot(last["date"], last[f"pred_{sn}"], color=c, lw=.9, label=sn)
plt.legend(); plt.title("Last 3 days of the test period"); plt.tight_layout(); plt.savefig(C.FIG_DIR / "test_timeline.png"); plt.show()
''')
md("### 5.2 Feature importance (permutation importance on the test set)")
code('''
PERM = {}
for set_name, feats in C.FEATURE_SETS.items():
    pi = permutation_importance(FINAL[set_name], test[feats], test[C.TARGET], scoring="neg_mean_absolute_error",
                                n_repeats=3 if SMOKE_ROWS else 5, random_state=SEED, n_jobs=-1)
    PERM[set_name] = pd.DataFrame({"feature": feats, "importance": pi.importances_mean, "std": pi.importances_std}).sort_values("importance", ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for a, (sn, t) in zip(ax, PERM.items()):
    t = t.head(12)[::-1]; a.barh(t["feature"], t["importance"], xerr=t["std"], color="#3b6ea5"); a.set(title=f"Permutation importance - {sn}", xlabel="Increase in MAE (Wh)")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "permutation_importance.png"); plt.show()
for sn, t in PERM.items(): print(sn, "top 5:", ", ".join(f"{r.feature} (+{r.importance:.2f})" for r in t.head(5).itertuples()))
''')
md("""
**Discussion prompts (answer these in the report/viva):** Which family wins without past consumption, and why might trees *not* beat Ridge here? How much does adding past consumption help compared with the persistence baseline? Did the log-target help MAE but hurt RMSE? Did PCA / clustering add anything? Where are the residuals largest (hours, spikes)?
""")

md("""
## 6. Save the model and artifacts
Saves the fitted pipelines (preprocessing + model in one object), results, predictions and figures into `artifacts/`. `app.py` reads exactly these files.
""")
code('''
for sn in C.FEATURE_SETS:
    joblib.dump(FINAL[sn], C.ART_DIR / f"model_{sn}.joblib")
    PERM[sn].to_csv(C.ART_DIR / f"perm_importance_{sn}.csv", index=False)
    ridge = FITTED[sn]["Ridge"].named_steps["reg"]
    coef = pd.DataFrame({"feature": C.FEATURE_SETS[sn], "std_coef": ridge.coef_})
    coef.reindex(coef["std_coef"].abs().sort_values(ascending=False).index).to_csv(C.ART_DIR / f"ridge_coef_{sn}.csv", index=False)
pr.to_csv(C.ART_DIR / "test_predictions.csv", index=False)
RESULTS["input_ranges"] = {c: {"min": float(df[c].min()), "max": float(df[c].max()), "median": float(df[c].median())} for c in C.RAW_INPUTS + C.LAG_COLS}
json.dump(RESULTS, open(C.ART_DIR / "results.json", "w"), indent=1)

import eda                                   # writes eda_stats.json + EDA figures used by make_report.py
eda.main(DATA_PATH if not SMOKE_ROWS else DATA_PATH)
print("Saved:", sorted(p.name for p in C.ART_DIR.iterdir() if p.is_file()))
''')
md("### 6.1 Quick deployment check - predict one real test row with the saved model")
code('''
mdl = joblib.load(C.ART_DIR / "model_with_history.joblib")
r = test.iloc[100]
row = C.make_row({c: r[c] for c in C.RAW_INPUTS}, r["date"], {c: r[c] for c in C.LAG_COLS})
print(f"Timestamp {r['date']} | predicted {mdl.predict(row[C.HIST_FEATURES])[0]:.1f} Wh | actual {r[C.TARGET]:.0f} Wh")
''')
md("""
## 7. Next: Streamlit app
Close this notebook's kernel if you like, then in a terminal (inside the project folder):

```
streamlit run app.py
```
The app loads `artifacts/model_*.joblib` and `artifacts/results.json` created above.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = sys.argv[1] if len(sys.argv) > 1 else "Appliance_Energy_Project.ipynb"
json.dump(nb, open(out, "w"), indent=1); print("wrote", out, len(cells), "cells")
