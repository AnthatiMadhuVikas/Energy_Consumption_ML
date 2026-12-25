"""Builds report.pdf from artifacts/results.json + eda_stats.json + figures.
All numbers are read from the files produced by eda.py and train.py."""
import datetime as dt, json, sys
from pathlib import Path
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)
import common as C

# ---------- EDIT THESE ----------
TEAM = {"course": "AIT511 - Machine Learning", "project": "Project II - Household Appliance Energy Consumption Prediction",
        "team": "Team name / number", "members": ["Member 1 (Roll no.)", "Member 2 (Roll no.)", "Member 3 (Roll no.)", "Member 4 (Roll no.)"]}
# --------------------------------

R = json.load(open(C.ART_DIR / "results.json")); E = json.load(open(C.ART_DIR / "eda_stats.json"))
FIG = C.FIG_DIR
ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13, alignment=TA_JUSTIFY, spaceAfter=5)
SM = ParagraphStyle("SM", parent=B, fontSize=7.5, leading=9, alignment=0, spaceAfter=0)
SMB = ParagraphStyle("SMB", parent=SM, fontName="Helvetica-Bold", textColor=colors.white)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8, leading=10, textColor=colors.HexColor("#444444"), alignment=0)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1f3b63"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11, spaceBefore=7, spaceAfter=4, textColor=colors.HexColor("#1f3b63"))
BUL = ParagraphStyle("BUL", parent=B, leftIndent=14, bulletIndent=4, spaceAfter=2)
P = lambda t, s=B: Paragraph(t, s)
bul = lambda items: [Paragraph(t, BUL, bulletText="•") for t in items]
f1 = lambda x: f"{x:,.1f}"; f2 = lambda x: f"{x:,.2f}"; f3 = lambda x: f"{x:.3f}"


def img(name, width=16.5 * cm, cap=None):
    p = FIG / name
    if not p.exists():
        return [P(f"[missing figure {name}]")]
    w, h = ImageReader(str(p)).getSize(); el = [Image(str(p), width=width, height=width * h / w)]
    if cap: el.append(P(cap, CAP))
    return [KeepTogether(el), Spacer(1, 6)]


def table(data, widths, header=True, font=7.5, zebra=True):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), font), ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#bbbbbb")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if header: st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3b63")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    if zebra:
        for i in range(1, len(data)):
            if i % 2 == 0: st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f2f5fa")))
    t.setStyle(TableStyle(st)); return t


def models_df(sn): return pd.DataFrame(R["sets"][sn]["models"])
def get(sn, name): return models_df(sn).set_index("model").loc[name]
SY = "synthetic" in R["data_path"].lower()
env, hist = R["sets"]["env_only"], R["sets"]["with_history"]
T = E["target"]

story = []
# ---------------- cover ----------------
story += [Spacer(1, 3 * cm), P(TEAM["course"], ParagraphStyle("c0", parent=H2, alignment=1)),
          P(TEAM["project"], ParagraphStyle("c1", parent=H1, fontSize=20, leading=24, alignment=1)), Spacer(1, 12),
          P(f"<b>{escape(TEAM['team'])}</b>", ParagraphStyle("c2", parent=B, alignment=1, fontSize=12))]
story += [P(escape(m), ParagraphStyle("c3", parent=B, alignment=1)) for m in TEAM["members"]]
story += [Spacer(1, 12), P(f"Generated on {dt.date.today():%d %B %Y}", ParagraphStyle("c4", parent=B, alignment=1))]
if SY:
    story += [Spacer(1, 20), P("<font color='red'><b>WARNING: this report was generated from SYNTHETIC smoke-test data. "
                               "Do not submit. Re-run the pipeline on the real UCI dataset.</b></font>", ParagraphStyle("w", parent=B, alignment=1))]
story += [Spacer(1, 2 * cm), P("Educational project. Predictions are not intended for billing, safety or operational decisions.", ParagraphStyle("c5", parent=CAP, alignment=1)), PageBreak()]

# ---------------- 1 ----------------
story += [P("1. Problem Statement and Motivation", H1),
          P("Residential electricity use by appliances is a large and highly variable component of household demand. Forecasting it supports "
            "demand-response programmes, home-energy management and the design of low-energy buildings. We formulate a <b>supervised regression</b> "
            "problem: predict the electricity consumed by household appliances (in Wh, over a 10-minute interval) from indoor environmental measurements "
            "(temperature and humidity in nine zones), outdoor weather conditions and time-related variables."),
          P("Because the observations form a time series, validation must respect time order: a model may only learn from the past and be evaluated "
            "on the future. All splitting, feature construction and tuning in this project follow that rule. We also study "
            "<i>temporal dependence</i> explicitly by comparing a model that uses only environmental information with one that additionally uses "
            "<i>past</i> consumption.")]

# ---------------- 2 ----------------
story += [P("2. Dataset", H1), P("2.1 Source and description", H2),
          P("<b>Dataset:</b> UCI Machine Learning Repository - <i>Appliances Energy Prediction</i> (dataset id 374), file <font name='Courier'>energydata_complete.csv</font>. "
            "URL: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction. Original study: L. M. Candanedo, V. Feldheim, D. Deramaix, "
            "'Data driven prediction models of energy use of appliances in a low-energy house', <i>Energy and Buildings</i> 140 (2017) 81-97. "
            "The data are publicly available for academic use (the UCI page lists the licence; we do not redistribute the data and the README explains how to download it)."),
          P(f"The file contains <b>{E['n_rows_raw']:,} observations</b> and <b>{E['n_cols_raw']} columns</b> recorded at 10-minute intervals from "
            f"{E['date_min'][:10]} to {E['date_max'][:10]} in one low-energy house. Indoor temperature/humidity come from a wireless sensor network (T1-T9, RH_1-RH_9; "
            "T6/RH_6 are outdoors on the north wall), outdoor conditions (T_out, Press_mm_hg, RH_out, Windspeed, Visibility, Tdewpoint) from a nearby weather station, and "
            "energy from sub-meters. Two additional columns (rv1, rv2) are random variables added by the authors for benchmarking."),
          P("<b>Target:</b> <font name='Courier'>Appliances</font> - energy use of appliances in Wh per 10 minutes (continuous, non-negative). "
            "<b>Inputs:</b> 24 sensor/weather measurements plus engineered time and history features (Section 4)."),
          P("2.2 Why this dataset is appropriate", H2)]
story += bul(["It has exactly the structure named in the problem statement: indoor environment, outdoor weather and time variables with a continuous appliance-consumption target.",
              f"It is large enough for meaningful experimentation ({E['n_rows_raw']:,} rows; {E['n_dev']:,} development and {E['n_test']:,} test rows after feature construction) and is not a toy dataset.",
              "Regular 10-minute sampling makes chronological validation and lag features well defined (the timestamp-difference check below confirms this).",
              "It is a well-known benchmark, so our findings can be compared with the literature."])
story += [P("2.3 Version record", H2),
          table([["Item", "Value"], ["File used", escape(Path(R["data_path"]).name)], ["Rows x columns", f"{E['n_rows_raw']:,} x {E['n_cols_raw']}"],
                 ["Target column", "Appliances (Wh / 10 min)"], ["Date range", f"{E['date_min']}  to  {E['date_max']}"],
                 ["Most common timestamp gap", escape(", ".join(f"{k}: {v:,}" for k, v in E["interval_counts"].items()))],
                 ["Report generated", f"{dt.date.today():%Y-%m-%d} (record your download date in the README)"]], [4.5 * cm, 11.5 * cm]), Spacer(1, 6)]

# ---------------- 3 EDA ----------------
pearson = pd.Series(E["corr_pearson"]); topc = pearson.drop([c for c in C.EXCLUDED if c in pearson.index]).abs().sort_values(ascending=False).head(5)
topc_s = ", ".join(f"{c} ({pearson[c]:+.2f})" for c in topc.index)
story += [P("3. Exploratory Data Analysis", H1),
          P("All EDA statistics are computed on the <b>development set only</b> (the first 80% of the timeline); the test period is not inspected.")]
story += [P("3.1 Data quality", H2),
          P(f"Missing values in the raw file: <b>{E['missing_total']}</b>; duplicated measurement rows: <b>{E['duplicate_rows']}</b>. "
            "Timestamps are regular (see Section 2.3), so shifting by k rows corresponds to k x 10 minutes.")]
fo = E["feature_outlier_frac_top"]
story += [P("3.2 Target distribution", H2),
          P(f"Mean {f1(T['mean'])} Wh, median {f1(T['median'])} Wh, standard deviation {f1(T['std'])} Wh, maximum {f1(T['max'])} Wh. The skewness is "
            f"<b>{f2(T['skew'])}</b> (kurtosis {f2(T['kurtosis'])}): the distribution has a long right tail. {T['frac_above_fence']*100:.1f}% of observations exceed the IQR fence "
            f"({f1(T['iqr_fence'])} Wh). These are real appliance events (e.g., oven, kettle, washing), not sensor errors, so we <b>keep them</b> instead of deleting outliers; "
            f"instead we use robust evaluation (MAE) and test a log(1+y) transform, which reduces skewness to {f2(T['skew_log1p'])}.")]
story += img("target_distribution.png", cap="Figure 1. Target histogram (raw and log-transformed) and box plot.")
story += [P("3.3 Temporal behaviour", H2),
          P(f"Average consumption follows a daily cycle: weekday peak at hour {E['peak_hour_weekday']}, weekend peak at hour {E['peak_hour_weekend']}, lowest around hour {E['trough_hour']}. "
            f"The autocorrelation at lag 1 (10 min) is {f2(E['acf']['1'])}, at lag 6 (1 h) {f2(E['acf']['6'])}, at lag 36 (6 h) {f2(E['acf']['36'])} and at lag 144 (24 h) {f2(E['acf']['144'])}. "
            "Consumption is therefore strongly dependent on the recent past, which motivates the history-feature experiment and forbids random shuffling in cross-validation.")]
story += img("target_timeseries.png", cap="Figure 2. Daily mean (top) and first week at full resolution (bottom).")
story += img("hourly_profile.png", 10 * cm, "Figure 3. Mean consumption by hour, weekday vs weekend.")
story += img("acf.png", 10 * cm, "Figure 4. Autocorrelation function of the target.")
story += [P("3.4 Relationships between variables", H2),
          P(f"The five measurements most correlated (Pearson) with the target are: {topc_s}. "
            f"The largest |r| among the candidate features is {topc.iloc[0]:.2f}, so {'no single variable is a strong linear predictor' if topc.iloc[0] < 0.4 else 'some variables show moderate linear association'}; "
            f"this suggests that combinations of features, time of day and non-linear effects matter. The random variables rv1 and rv2 have correlations of {pearson.get('rv1', float('nan')):+.3f} and "
            f"{pearson.get('rv2', float('nan')):+.3f} with the target, as expected for noise, and are dropped. "
            f"There are {E['n_pairs_corr_gt_090']} feature pairs with |r| &gt; 0.9 (strongest: {escape(E['top_collinear_pairs'][0][0])} vs {escape(E['top_collinear_pairs'][0][1])}, r = {E['top_collinear_pairs'][0][2]:.2f}); "
            "temperature sensors in different rooms are highly collinear, which affects the stability of unregularised linear models and motivates Ridge/Lasso/PCA.")]
story += img("corr_with_target.png", 9.5 * cm, "Figure 5. Pearson correlation of each candidate input with the target.")
story += img("corr_heatmap.png", 11 * cm, "Figure 6. Correlation matrix of the most informative variables.")
story += img("scatter_top.png", cap="Figure 7. Target against the four most correlated variables (log-density hexbin).")
story += [P("3.5 Dimensionality reduction and unsupervised exploration", H2),
          P(f"<b>PCA</b> on the standardised {E['pca']['n_features']} environmental features: the first component explains {E['pca']['first5'][0]*100:.1f}% of variance; "
            f"{E['pca']['n90']} components retain 90%, {E['pca']['n95']} retain 95% and {E['pca']['n99']} retain 99%. The strong redundancy (collinear temperature/humidity sensors) makes PCA a relevant tool, "
            f"but PCA is unsupervised and can discard directions that predict the target, so we test it rather than assume it helps (Section 5). "
            f"<b>K-Means</b> (silhouette-best k = {E['kmeans']['k_best_silhouette']}) and <b>GMM</b> (BIC-best k = {E['gmm']['k_best_bic']}) were fitted on the same space. "
            f"Mean target differs by {f1(E['kmeans_target_spread'])} Wh between the extreme K-Means clusters, i.e. the clusters {'carry some' if E['kmeans_target_spread'] > 0.2 * T['mean'] else 'carry little'} information about consumption. "
            "Cluster distances / posteriors are used as additional features in Section 5.")]
story += img("pca.png", cap="Figure 8. PCA cumulative variance and first two principal components.")
story += img("cluster_selection.png", cap="Figure 9. K-Means elbow, silhouette and GMM BIC versus number of clusters.")

# ---------------- 4 preprocessing ----------------
story += [PageBreak(), P("4. Preprocessing and Feature Engineering", H1),
          P("4.1 Leakage-safe design", H2)]
story += bul(["<b>Chronological hold-out.</b> The last 20% of the timeline is a test set used once, for the final models only. The first 80% (development set) is used for all tuning and model selection.",
              f"<b>Expanding-window cross-validation</b> on the development set: TimeSeriesSplit with {C.CV_SPLITS} folds and a gap of {C.CV_GAP} rows (6 h) between training and validation so that rolling-window features cannot straddle the boundary (Figure 10).",
              "<b>Scaling, PCA and clustering are inside scikit-learn Pipelines</b>, so they are re-fitted on each training fold only.",
              "<b>History features use only past values</b> (shift &gt;= 1; the rolling means use shift(1)); the first 36 rows are dropped for both feature sets so that they are evaluated on identical rows."])
story += img("split_scheme.png", cap="Figure 10. Validation scheme.")
story += [P("4.2 Feature construction", H2),
          table([["Group", "Features", "Justification"],
                 ["Indoor/outdoor sensors (18)", "T1-T9, RH_1-RH_9", "Direct environmental measurements, available at prediction time."],
                 ["Weather (6)", "T_out, Press_mm_hg, RH_out, Windspeed, Visibility, Tdewpoint", "Outdoor drivers of heating/appliance use."],
                 ["Time (4)", "hour_sin, hour_cos, dow, is_weekend", "Cyclic encoding of time of day avoids the 23:50 -> 00:00 discontinuity; weekday behaviour differs."],
                 ["Engineered (3)", "T_in_mean, RH_in_mean, T_diff_in_out", "Compact summaries of the house state; indoor-outdoor gradient relates to heating."],
                 ["History (6) - second set only", "app_lag1/2/3/6, app_roll6, app_roll36", "Capture temporal dependence (past consumption 10 min ... 6 h ago)."]],
                [3.6 * cm, 6.2 * cm, 6.2 * cm]), Spacer(1, 6),
          P("4.3 Excluded variables", H2)]
story += bul(["<b>rv1, rv2</b> - random noise columns (no information; confirmed by near-zero correlation).",
              "<b>lights</b> - the sub-metered lighting energy of the same house. It is another energy measurement taken at the same time as the target and would not be available in a realistic "
              "forecasting setting; using it would make the task partly a decomposition of total appliance energy rather than a prediction from environment/time.",
              "No sample was removed: there are no missing values or duplicates and the extreme values are genuine consumption events."])
story += [P("4.4 Two feature sets", H2),
          P(f"<b>env_only</b> ({len(env['features'])} features): environment + time; usable when past consumption is unknown. "
            f"<b>with_history</b> ({len(hist['features'])} features): env_only + past-consumption features, usable by a live system that has the previous readings. "
            "Every model is trained and cross-validated on both, which isolates the value of temporal dependence.")]

# ---------------- 5 models ----------------
story += [PageBreak(), P("5. Models Experimented With", H1),
          P(f"All models are tuned by grid search with the expanding-window CV above; the criterion is <b>mean CV MAE</b> ({'fast mode - reduced grids' if R['fast_mode'] else 'full grids'}). "
            "The tables list, for every model, the selected configuration, the best CV score (mean ± std across folds) and a key observation. Observations marked 'rank' are computed from the table.")]
notes = {
 "Mean baseline (Dummy)": "Predicts the training mean; the floor any useful model must beat (R2 ~ 0).",
 "OLS Linear Regression": "Unregularised linear model; sensitive to the strongly collinear temperature/humidity inputs.",
 "Polynomial (deg 2) + Ridge": "Adds squares and interactions (e.g., hour x temperature); regularisation (alpha) is essential with ~500+ terms.",
 "Ridge": "L2 shrinkage stabilises coefficients of correlated sensors.",
 "Lasso": "L1 shrinkage performs feature selection by zeroing weak sensors.",
 "Bayesian Ridge": "Learns the regularisation strength from the data; no manual tuning.",
 "Decision Tree": "Captures non-linearity and interactions but a single tree has high variance; depth/leaf size control over-fitting.",
 "Bagging (trees)": "Averaging bootstrapped trees reduces variance relative to one tree.",
 "Random Forest": "Bagging with random feature subsets decorrelates trees; strong default for tabular data.",
 "Gradient Boosting": "Sequentially fits residuals; tuned depth/learning rate/trees trade bias and variance.",
 "Ridge (log-target)": "Fits log(1+y) then back-transforms; reduces influence of spikes but targets the median, which can raise RMSE.",
 "Random Forest (log-target)": "Same idea with a forest.",
 "Gradient Boosting (log-target)": "Same idea with boosting.",
 "PCA(95%) + Ridge": "Decorrelates and compresses inputs, but unsupervised components may drop predictive variance.",
 "PCA(95%) + Random Forest": "Forest on principal components (rotated, decorrelated space).",
 "K-Means features + Random Forest": "Appends distances to K-Means centroids (fitted per training fold) to the inputs.",
 "GMM features + Random Forest": "Appends GMM component posteriors to the inputs.",
 "Persistence (y[t] = y[t-1])": "Naive forecast 'same as 10 minutes ago'; the key baseline for history-aware models."}


def model_table(sn):
    d = models_df(sn).reset_index(drop=True); d["rank"] = d["cv_mae"].rank(method="min").astype(int)
    ols = d.set_index("model").loc["OLS Linear Regression", "cv_mae"]
    rows = [[P(h, SMB) for h in ["Model", "Configuration (best)", "CV MAE", "CV RMSE", "CV R2", "Key observation"]]]
    for _, r in d.sort_values("cv_mae").iterrows():
        delta = (r["cv_mae"] / ols - 1) * 100
        obs = f"{notes.get(r['model'], '')} <i>Rank {r['rank']}/{len(d)}; {delta:+.1f}% MAE vs OLS.</i>"
        rows.append([P(escape(r["model"]), SM), P(escape(r["config"]), SM), P(f"{r['cv_mae']:.2f} ± {r['cv_mae_std']:.2f}", SM),
                     P(f"{r['cv_rmse']:.2f} ± {r['cv_rmse_std']:.2f}", SM), P(f"{r['cv_r2']:.3f}", SM), P(obs, SM)])
    t = table(rows, [3.0 * cm, 3.1 * cm, 1.8 * cm, 1.9 * cm, 1.3 * cm, 5.2 * cm], zebra=True)
    return t


story += [P("5.1 Feature set 1 - environment and time only (env_only)", H2), model_table("env_only"), Spacer(1, 8),
          P("5.2 Feature set 2 - environment, time and past consumption (with_history)", H2), model_table("with_history"), Spacer(1, 6)]
story += img("model_comparison.png", cap="Figure 11. Consolidated comparison of CV MAE (lower is better) for both feature sets. Grey = baselines.")

# ---------------- 6 evaluation ----------------
def best_of(sn, grp=None, contains=None):
    d = models_df(sn); d = d[d["group"] != "Baseline"]
    if grp: d = d[d["group"] == grp]
    if contains: d = d[d["model"].str.contains(contains, regex=False)]
    r = d.sort_values("cv_mae").iloc[0]; return r


story += [PageBreak(), P("6. Model Evaluation and Discussion", H1), P("6.1 Choice of metrics", H2),
          P("<b>MAE</b> is the primary metric: it is expressed in Wh, is robust to the heavy right tail and corresponds to the typical size of the error. "
            "<b>RMSE</b> penalises large errors (missed spikes) and is reported because spikes matter for peak-demand applications. "
            "<b>R2</b> gives a scale-free comparison to the mean baseline. Residuals are inspected for bias, heteroscedasticity and temporal pattern.")]
story += [P("6.2 What the experiments show", H2)]
pts = []
for sn, S in R["sets"].items():
    m = models_df(sn).set_index("model"); fin = S["final_model"]
    gain = (1 - m.loc[fin, "cv_mae"] / m.loc["Mean baseline (Dummy)", "cv_mae"]) * 100
    pts.append(f"<b>{sn}</b>: the best model by CV is <b>{escape(fin)}</b> (CV MAE {m.loc[fin,'cv_mae']:.2f} Wh, R2 {m.loc[fin,'cv_r2']:.3f}), {gain:.1f}% lower MAE than the mean baseline.")
bl = best_of("env_only", "Linear"); bn = best_of("env_only", "Ensemble"); bt = best_of("env_only", "Tree")
pts.append(f"<b>Linear vs non-linear (env_only):</b> best linear model {escape(bl['model'])} has CV MAE {bl['cv_mae']:.2f}; best tree ensemble {escape(bn['model'])} has {bn['cv_mae']:.2f} "
           f"({'ensembles are better, indicating non-linear effects and interactions' if bn['cv_mae'] < bl['cv_mae'] else 'linear models are competitive, indicating that interactions add little beyond regularised linear structure'}). The single decision tree ({bt['cv_mae']:.2f}) "
           f"{'is worse than the ensembles, showing the variance-reduction benefit of bagging/boosting' if bt['cv_mae'] > bn['cv_mae'] else 'is competitive with the ensembles'}.")
for sn in ("env_only", "with_history"):
    m = models_df(sn).set_index("model")
    ch = [(n, m.loc[n, "cv_mae"], m.loc[n.replace(" (log-target)", ""), "cv_mae"]) for n in ["Ridge (log-target)", "Random Forest (log-target)", "Gradient Boosting (log-target)"]]
    better = sum(a < b for _, a, b in ch)
    pts.append(f"<b>Log-target ({sn}):</b> the log transform lowered CV MAE in {better} of 3 comparisons "
               f"({'; '.join(f'{n.split(' (')[0]}: {b:.2f} -> {a:.2f}' for n, a, b in ch)}). Back-transformed predictions estimate the conditional median, so MAE tends to improve while RMSE may worsen.")
for sn in ("env_only",):
    m = models_df(sn).set_index("model")
    pts.append(f"<b>Dimensionality reduction / clustering:</b> PCA + Ridge {m.loc['PCA(95%) + Ridge','cv_mae']:.2f} vs Ridge {m.loc['Ridge','cv_mae']:.2f}; PCA + RF {m.loc['PCA(95%) + Random Forest','cv_mae']:.2f} vs RF {m.loc['Random Forest','cv_mae']:.2f}; "
               f"K-Means features + RF {m.loc['K-Means features + Random Forest','cv_mae']:.2f}; GMM features + RF {m.loc['GMM features + Random Forest','cv_mae']:.2f}. "
               "These unsupervised steps support, but do not replace, the supervised models; where they do not beat their plain counterparts, the unsupervised structure adds no information the supervised learner could not already extract.")
ge, gh = env["test"]["mae"], hist["test"]["mae"]
me, mh = models_df("env_only")["cv_mae"].min(), models_df("with_history")["cv_mae"].min()
pts.append(f"<b>Value of past consumption:</b> best CV MAE falls from {models_df('env_only')[models_df('env_only').group!='Baseline']['cv_mae'].min():.2f} (env_only) to "
           f"{models_df('with_history')[models_df('with_history').group!='Baseline']['cv_mae'].min():.2f} (with_history). "
           f"The naive persistence forecast achieves CV MAE {get('with_history','Persistence (y[t] = y[t-1])')['cv_mae']:.2f}, which is the bar a history-based model should clear to justify its complexity.")
story += bul(pts)
story += [P("6.3 Final held-out test results (evaluated once)", H2)]
rows = [["Feature set", "Final model", "MAE (Wh)", "MSE", "RMSE (Wh)", "R2", "Mean-baseline MAE / R2"]]
for sn, S in R["sets"].items():
    t = S["test"]; b = S["test_mean_baseline"]
    rows.append([sn, P(escape(S["final_model"]), SM), f2(t["mae"]), f1(t["mse"]), f2(t["rmse"]), f3(t["r2"]), f"{b['mae']:.2f} / {b['r2']:.3f}"])
    if S["test_persistence"]:
        rows.append(["", "Persistence baseline", f2(S["test_persistence"]["mae"]), f1(S["test_persistence"]["mse"]), f2(S["test_persistence"]["rmse"]), f3(S["test_persistence"]["r2"]), ""])
story += [table(rows, [2.4 * cm, 4.2 * cm, 1.8 * cm, 1.8 * cm, 1.9 * cm, 1.5 * cm, 3.2 * cm], zebra=False), Spacer(1, 4),
          P(f"The test period ({E['test_range'][0][:10]} to {E['test_range'][1][:10]}) is later in the year than most training data, so the gap between CV and test scores also reflects seasonal drift, not only sampling noise.", CAP)]
story += img("residuals_scatter.png", cap="Figure 12. Actual vs. predicted (top) and residuals vs. predicted (bottom) on the test set.")
story += img("residual_diagnostics.png", cap="Figure 13. Residual distribution, residual drift over time, and MAE by hour of day.")
story += img("test_timeline.png", cap="Figure 14. Predictions against observations for the last three test days.")
story += [P("6.4 Residual analysis", H2),
          P("Because the target is spiky, residuals are right-skewed: models under-predict short high-consumption events, which are driven by human activity not captured by temperature/humidity. "
            "A funnel shape in the residual-vs-predicted plot indicates heteroscedasticity (larger errors when predicted consumption is higher). "
            "The rolling residual mean over time reveals whether the model drifts out of calibration across the test period.")]

# ---------------- 7 final model ----------------
story += [P("7. Final Model Selection", H1),
          P("Selection rule: lowest mean cross-validation MAE on the development set, excluding baselines; the test set played no role in selection. "
            "We keep two deployable models because they serve different use-cases:")]
story += bul([f"<b>Environment-only model</b>: {escape(env['final_model'])} ({escape(env['final_config'])}); test MAE {env['test']['mae']:.2f} Wh, R2 {env['test']['r2']:.3f}.",
              f"<b>History-aware model</b>: {escape(hist['final_model'])} ({escape(hist['final_config'])}); test MAE {hist['test']['mae']:.2f} Wh, R2 {hist['test']['r2']:.3f}."])
pi_e = pd.read_csv(C.ART_DIR / "perm_importance_env_only.csv").head(5); pi_h = pd.read_csv(C.ART_DIR / "perm_importance_with_history.csv").head(5)
story += [P(f"<b>Most informative features</b> (permutation importance on the test set; increase in MAE when the feature is shuffled). "
            f"env_only: {', '.join(f'{r.feature} (+{r.importance:.2f})' for r in pi_e.itertuples())}. "
            f"with_history: {', '.join(f'{r.feature} (+{r.importance:.2f})' for r in pi_h.itertuples())}. "
            "Importance reflects predictive association, not causation.")]
story += img("permutation_importance.png", cap="Figure 15. Permutation importance of the 12 most important features.")
story += [P(f"For the app we report an empirical 80% prediction interval from test residuals: prediction + [{env['resid_q10_q90'][0]:.0f}, {env['resid_q10_q90'][1]:.0f}] Wh (env_only) and "
            f"+ [{hist['resid_q10_q90'][0]:.0f}, {hist['resid_q10_q90'][1]:.0f}] Wh (with_history).")]

# ---------------- 8 app ----------------
story += [PageBreak(), P("8. Streamlit Application", H1),
          P("The app (<font name='Courier'>app.py</font>) loads the saved scikit-learn pipelines (preprocessing + model in a single object) and offers: "
            "(1) <b>Predict</b> - choose the model variant, date/time, indoor and outdoor measurements (optionally past-consumption values), or load a real test-set sample; "
            "output is the predicted Wh per 10 minutes, the equivalent average power in watts and an empirical 80% interval; "
            "(2) <b>Model comparison</b> - the consolidated CV table and chart; (3) <b>Feature importance</b> - permutation importance and Ridge standardised coefficients; "
            "(4) <b>Diagnostics</b> - actual-vs-predicted, residual plots and the test timeline; (5) <b>About</b> - problem, intended use and limitations. "
            "Run with: <font name='Courier'>streamlit run app.py</font>.")]
shots = sorted((C.ROOT / "screenshots").glob("*.png"))
if shots:
    for s in shots:
        w, h = ImageReader(str(s)).getSize(); story += [Image(str(s), width=15 * cm, height=15 * cm * h / w), P(f"Screenshot: {s.stem}", CAP), Spacer(1, 6)]
else:
    story += [P("<i>[Insert screenshots of the running app here: put PNG files in the <font name='Courier'>screenshots/</font> folder and re-run make_report.py.]</i>")]

# ---------------- 9 limits ----------------
story += [P("9. Limitations, Ethical Considerations and Improvements", H1)]
story += bul(["<b>One house, ~4.5 months.</b> The model has seen a single household in one season; it will not transfer to other homes, occupants or seasons without retraining. Seasonal drift is visible in the later test period.",
              "<b>Unobserved drivers.</b> Occupant behaviour (cooking, laundry, guests) dominates spikes and is not measured; this bounds achievable accuracy, particularly R2 and RMSE.",
              "<b>Concurrent sensing.</b> env_only uses same-timestamp sensor readings; this is valid for nowcasting/disaggregation-style use but not for multi-step-ahead forecasting, which would need forecasted weather and lagged sensors.",
              "<b>Test-set size and single split.</b> One chronological hold-out gives one estimate; confidence intervals via repeated rolling-origin evaluation would be more informative.",
              "<b>Privacy.</b> Fine-grained household energy and occupancy-related sensor data can reveal daily routines; real deployments require consent, minimisation and secure handling.",
              "<b>Intended use.</b> Educational prediction only - not for billing, safety or grid-control decisions.",
              "<b>Possible improvements.</b> Sequence models (LSTM/TCN), quantile or Huber/Tweedie objectives for the spiky target, multi-step horizons, calendar/holiday features, occupancy proxies, and data from more homes/seasons."])
story += [P("Appendix - Reproducibility", H1), P("Run <font name='Courier'>python run_all.py</font> (download, EDA, training, report). Random seeds are fixed (42). Software versions are in <font name='Courier'>requirements.txt</font>.")]


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.grey)
    c.drawString(2 * cm, 1.2 * cm, "AIT511 Project II - Appliance Energy Prediction"); c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}"); c.restoreState()


out = C.ROOT / "report.pdf"
SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                  title="AIT511 Project II - Appliance Energy Prediction").build(story, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("Wrote", out)
