"""Model experimentation, time-aware CV, final evaluation, artifact export.

Usage:  python train.py [--data PATH] [--fast]
Test set (last 20 % in time) is touched only once, for the model chosen by CV.
"""
import argparse, json, time, warnings
import joblib, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import BayesianRidge, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor
import common as C

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": .3, "font.size": 9})
SEED = 42
SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}


def scaled(reg):
    return Pipeline([("scale", StandardScaler()), ("reg", reg)])


def log_target(est):
    return TransformedTargetRegressor(regressor=est, func=np.log1p, inverse_func=np.expm1)


def zoo(fast):
    """name -> (group, estimator, param_grid)."""
    nrf = 100 if fast else 300
    ngb = [150] if fast else [200, 400]
    rf = lambda **k: RandomForestRegressor(n_estimators=nrf, random_state=SEED, n_jobs=1, **k)
    gb = lambda **k: GradientBoostingRegressor(random_state=SEED, subsample=.8, **k)
    pre = lambda reg, *mid: Pipeline([("scale", StandardScaler()), *mid, ("reg", reg)])
    Z = {}
    Z["Mean baseline (Dummy)"] = ("Baseline", DummyRegressor(strategy="mean"), {})
    Z["OLS Linear Regression"] = ("Linear", scaled(LinearRegression()), {})
    Z["Polynomial (deg 2) + Ridge"] = ("Linear", Pipeline([("poly", PolynomialFeatures(2, include_bias=False)),
                                      ("scale", StandardScaler()), ("reg", Ridge())]),
                                      {"reg__alpha": [100, 1000, 10000] if not fast else [1000]})
    Z["Ridge"] = ("Linear", scaled(Ridge()), {"reg__alpha": [0.1, 1, 10, 100, 1000]})
    Z["Lasso"] = ("Linear", scaled(Lasso(max_iter=20000)), {"reg__alpha": [0.01, 0.1, 1, 10]})
    Z["Bayesian Ridge"] = ("Linear", scaled(BayesianRidge()), {})
    Z["Decision Tree"] = ("Tree", DecisionTreeRegressor(random_state=SEED),
                          {"max_depth": [3, 5, 8, 12], "min_samples_leaf": [5, 20]})
    Z["Bagging (trees)"] = ("Ensemble", BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=5, random_state=SEED),
                            n_estimators=50 if fast else 100, random_state=SEED, n_jobs=1),
                            {"max_samples": [0.5, 0.8]})
    Z["Random Forest"] = ("Ensemble", rf(), {"min_samples_leaf": [1, 5], "max_features": [0.33, 0.6]})
    Z["Gradient Boosting"] = ("Ensemble", gb(), {"n_estimators": ngb, "learning_rate": [0.05, 0.1], "max_depth": [3, 5]})
    # target transformation (skewed target)
    Z["Ridge (log-target)"] = ("Log-target", log_target(scaled(Ridge())), {"regressor__reg__alpha": [1, 10, 100]})
    Z["Random Forest (log-target)"] = ("Log-target", log_target(rf()), {"regressor__min_samples_leaf": [1, 5]})
    Z["Gradient Boosting (log-target)"] = ("Log-target", log_target(gb(n_estimators=ngb[0], max_depth=4)),
                                           {"regressor__learning_rate": [0.05, 0.1]})
    # dimensionality reduction / unsupervised
    Z["PCA(95%) + Ridge"] = ("PCA / clustering", pre(Ridge(), ("pca", PCA(0.95, random_state=SEED))),
                             {"reg__alpha": [1, 10, 100, 1000]})
    Z["PCA(95%) + Random Forest"] = ("PCA / clustering", pre(rf(min_samples_leaf=5), ("pca", PCA(0.95, random_state=SEED))), {})
    Z["K-Means features + Random Forest"] = ("PCA / clustering", pre(rf(min_samples_leaf=5), ("cl", C.ClusterFeatures("kmeans", 6, SEED))),
                                             {"cl__n_clusters": [4, 8]})
    Z["GMM features + Random Forest"] = ("PCA / clustering", pre(rf(min_samples_leaf=5), ("cl", C.ClusterFeatures("gmm", 6, SEED))),
                                         {"cl__n_clusters": [4, 8]})
    return Z


def metrics(y, p):
    return {"mae": float(mean_absolute_error(y, p)), "mse": float(mean_squared_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))), "r2": float(r2_score(y, p))}


def fmt_params(p):
    if not p:
        return "default"
    return ", ".join(f"{k.split('__')[-1]}={v}" for k, v in p.items())


def persistence_cv(X, y, cv):
    r = []
    for _, va in cv.split(X):
        r.append(metrics(y.iloc[va], X["app_lag1"].iloc[va]))
    return {k: float(np.mean([m[k] for m in r])) for k in r[0]}, {k: float(np.std([m[k] for m in r])) for k in r[0]}


def main(data_path, fast, max_rows=None, budget=None):
    T_START = time.time()
    cache_dir = C.ART_DIR / ('cache_fast' if fast else 'cache'); cache_dir.mkdir(parents=True, exist_ok=True)
    C.ART_DIR.mkdir(exist_ok=True); C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    raw = C.load_raw(data_path)
    if max_rows:
        raw = raw.iloc[:max_rows]   # smoke-test only
    df = C.prepare(raw)
    dev, test = C.split_dev_test(df)
    cv = TimeSeriesSplit(C.CV_SPLITS, gap=C.CV_GAP)
    out = {"data_path": str(data_path), "fast_mode": fast, "n_dev": len(dev), "n_test": len(test),
           "cv": f"TimeSeriesSplit(n_splits={C.CV_SPLITS}, gap={C.CV_GAP}) on the development set",
           "primary_metric": "MAE (CV)", "sets": {}}
    final_models, preds = {}, {"date": test["date"].values, "actual": test[C.TARGET].values}
    perm_tables, ridge_coefs = {}, {}
    ytest_all = test[C.TARGET]

    for set_name, feats in C.FEATURE_SETS.items():
        print(f"\n===== Feature set: {set_name} ({len(feats)} features) =====")
        Xd, yd, Xt, yt = dev[feats], dev[C.TARGET], test[feats], test[C.TARGET]
        rows, fitted = [], {}
        for name, (group, est, grid) in zoo(fast).items():
            cf = cache_dir / f"{set_name}__{name.replace(' ', '_').replace('/', '_')}.joblib"
            if cf.exists():
                row, est_best = joblib.load(cf); rows.append(row); fitted[name] = est_best
                print(f"  [cached] {name}"); continue
            if budget and time.time() - T_START > budget:
                print("Time budget reached - re-run the same command to resume."); raise SystemExit(2)
            t0 = time.time()
            gs = GridSearchCV(est, grid, cv=cv, scoring=SCORING, refit="mae", n_jobs=-1)
            gs.fit(Xd, yd)
            i = gs.best_index_; r = gs.cv_results_
            row = {"model": name, "group": group, "config": fmt_params({k: v for k, v in gs.best_params_.items()}),
                   "n_candidates": int(len(r["params"])),
                   "cv_mae": -float(r["mean_test_mae"][i]), "cv_mae_std": float(r["std_test_mae"][i]),
                   "cv_rmse": -float(r["mean_test_rmse"][i]), "cv_rmse_std": float(r["std_test_rmse"][i]),
                   "cv_r2": float(r["mean_test_r2"][i]), "cv_r2_std": float(r["std_test_r2"][i]),
                   "fit_seconds": round(time.time() - t0, 1)}
            rows.append(row); fitted[name] = gs.best_estimator_; joblib.dump((row, gs.best_estimator_), cf)
            print(f"  {name:36s} CV-MAE {row['cv_mae']:7.2f}  RMSE {row['cv_rmse']:7.2f}  R2 {row['cv_r2']:6.3f}  ({row['fit_seconds']}s)")
        if set_name == "with_history":
            m, s = persistence_cv(Xd, yd, cv)
            rows.append({"model": "Persistence (y[t] = y[t-1])", "group": "Baseline", "config": "no training", "n_candidates": 0,
                         "cv_mae": m["mae"], "cv_mae_std": s["mae"], "cv_rmse": m["rmse"], "cv_rmse_std": s["rmse"],
                         "cv_r2": m["r2"], "cv_r2_std": s["r2"], "fit_seconds": 0.0})
        cand = [r for r in rows if r["group"] != "Baseline"]
        best = min(cand, key=lambda r: r["cv_mae"])
        mdl = fitted[best["model"]]
        p = np.clip(mdl.predict(Xt), 0, None)
        test_m = metrics(yt, p)
        base_p = np.full(len(yt), yd.mean()); base_m = metrics(yt, base_p)
        pers_m = metrics(yt, Xt["app_lag1"]) if set_name == "with_history" else None
        resid = yt.values - p
        qs = np.quantile(resid, [0.1, 0.9]).tolist()
        print(f"  >> FINAL ({set_name}): {best['model']}  | TEST MAE {test_m['mae']:.2f} RMSE {test_m['rmse']:.2f} R2 {test_m['r2']:.3f}")
        out["sets"][set_name] = {"features": feats, "models": rows, "final_model": best["model"], "final_config": best["config"],
                                 "test": test_m, "test_mean_baseline": base_m, "test_persistence": pers_m,
                                 "resid_q10_q90": qs}
        joblib.dump(mdl, C.ART_DIR / f"model_{set_name}.joblib")
        final_models[set_name] = mdl; preds[f"pred_{set_name}"] = p
        # permutation importance on the test set (post-selection interpretation only)
        pi = permutation_importance(mdl, Xt, yt, scoring="neg_mean_absolute_error", n_repeats=5 if not fast else 2,
                                    random_state=SEED, n_jobs=-1)
        perm = pd.DataFrame({"feature": feats, "importance": pi.importances_mean, "std": pi.importances_std}).sort_values("importance", ascending=False)
        perm.to_csv(C.ART_DIR / f"perm_importance_{set_name}.csv", index=False); perm_tables[set_name] = perm
        if "Ridge" in fitted:
            coef = pd.DataFrame({"feature": feats, "std_coef": fitted["Ridge"].named_steps["reg"].coef_})
            coef.reindex(coef["std_coef"].abs().sort_values(ascending=False).index).to_csv(C.ART_DIR / f"ridge_coef_{set_name}.csv", index=False)

    pd.DataFrame(preds).to_csv(C.ART_DIR / "test_predictions.csv", index=False)

    # input ranges for the app
    full = df
    ranges = {c: {"min": float(full[c].min()), "max": float(full[c].max()), "median": float(full[c].median())}
              for c in C.RAW_INPUTS + C.LAG_COLS}
    out["input_ranges"] = ranges
    json.dump(out, open(C.ART_DIR / "results.json", "w"), indent=1)

    # ---- figures ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.5), sharex=False)
    for a, (sn, S) in zip(ax, out["sets"].items()):
        d = pd.DataFrame(S["models"]).sort_values("cv_mae", ascending=False)
        col = ["#999999" if g == "Baseline" else "#3b6ea5" for g in d["group"]]
        a.barh(d["model"], d["cv_mae"], xerr=d["cv_mae_std"], color=col, error_kw=dict(lw=.8))
        a.set(title=f"CV MAE - {sn}", xlabel="MAE (Wh), mean ± sd over time-ordered folds")
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "model_comparison.png"); plt.close()

    pr = pd.read_csv(C.ART_DIR / "test_predictions.csv", parse_dates=["date"])
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for j, sn in enumerate(C.FEATURE_SETS):
        a, p_ = pr["actual"], pr[f"pred_{sn}"]
        ax[0, j].hexbin(a, p_, gridsize=40, cmap="viridis", mincnt=1, bins="log")
        lim = [0, max(a.max(), p_.max())]; ax[0, j].plot(lim, lim, "r--", lw=1)
        ax[0, j].set(title=f"Actual vs predicted - {sn}", xlabel="Actual (Wh)", ylabel="Predicted (Wh)")
        ax[1, j].hexbin(p_, a - p_, gridsize=40, cmap="viridis", mincnt=1, bins="log"); ax[1, j].axhline(0, color="r", lw=1)
        ax[1, j].set(title=f"Residuals vs predicted - {sn}", xlabel="Predicted (Wh)", ylabel="Residual (Wh)")
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "residuals_scatter.png"); plt.close()

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    for sn, c in zip(C.FEATURE_SETS, ["#c0504d", "#3b6ea5"]):
        r_ = pr["actual"] - pr[f"pred_{sn}"]
        ax[0].hist(r_, bins=80, alpha=.55, color=c, label=sn, range=(-400, 400))
        ax[1].plot(pr["date"], r_.rolling(36).mean(), color=c, lw=.8, label=sn)
        h = pd.DataFrame({"h": pr["date"].dt.hour, "e": r_.abs()}).groupby("h")["e"].mean(); ax[2].plot(h.index, h.values, marker="o", ms=3, color=c, label=sn)
    ax[0].set(title="Residual distribution", xlabel="Residual (Wh)"); ax[0].legend()
    ax[1].set(title="Residual over time (6-h rolling mean)", xlabel="Date"); ax[1].tick_params(axis="x", rotation=30)
    ax[2].set(title="MAE by hour of day (test)", xlabel="Hour", ylabel="MAE (Wh)")
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "residual_diagnostics.png"); plt.close()

    last = pr[pr["date"] >= pr["date"].max() - pd.Timedelta(days=3)]
    plt.figure(figsize=(11, 3.4)); plt.plot(last["date"], last["actual"], color="k", lw=1, label="Actual")
    for sn, c in zip(C.FEATURE_SETS, ["#c0504d", "#3b6ea5"]):
        plt.plot(last["date"], last[f"pred_{sn}"], color=c, lw=.9, label=sn)
    plt.legend(); plt.title("Last 3 days of the test period"); plt.ylabel("Wh / 10 min"); plt.tight_layout()
    plt.savefig(C.FIG_DIR / "test_timeline.png"); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    for a, (sn, perm) in zip(ax, perm_tables.items()):
        t = perm.head(12)[::-1]; a.barh(t["feature"], t["importance"], xerr=t["std"], color="#3b6ea5")
        a.set(title=f"Permutation importance - {sn}", xlabel="Increase in MAE (Wh) when shuffled")
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "permutation_importance.png"); plt.close()
    print("\nSaved models, results.json, figures to", C.ART_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DEFAULT_DATA)); ap.add_argument("--fast", action="store_true")
    ap.add_argument("--max-rows", type=int, default=None, help="smoke tests only")
    ap.add_argument("--budget", type=float, default=None, help="seconds before pausing; re-run to resume")
    a = ap.parse_args(); main(a.data, a.fast, a.max_rows, a.budget)
