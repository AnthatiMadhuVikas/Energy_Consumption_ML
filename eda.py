"""Exploratory data analysis. Uses the development set only (first 80 % in time)."""
import argparse, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import common as C

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": .3, "font.size": 9})


def save(name):
    plt.tight_layout(); plt.savefig(C.FIG_DIR / name); plt.close()


def main(data_path):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    raw = C.load_raw(data_path)
    df = C.prepare(raw)
    dev, test = C.split_dev_test(df)
    raw_dev = raw[raw["date"] <= dev["date"].max()]
    y = dev[C.TARGET]
    S = {"data_path": str(data_path)}

    # ---- structure & quality (raw file) ----
    diffs = raw["date"].diff().dropna().value_counts()
    S["n_rows_raw"], S["n_cols_raw"] = int(raw.shape[0]), int(raw.shape[1])
    S["date_min"], S["date_max"] = str(raw["date"].min()), str(raw["date"].max())
    S["interval_counts"] = {str(k): int(v) for k, v in diffs.head(3).items()}
    S["missing_total"] = int(raw.isna().sum().sum())
    S["duplicate_rows"] = int(raw.drop(columns="date").duplicated().sum())
    S["n_model_rows"], S["n_dev"], S["n_test"] = len(df), len(dev), len(test)
    S["dev_range"] = [str(dev["date"].min()), str(dev["date"].max())]
    S["test_range"] = [str(test["date"].min()), str(test["date"].max())]

    # ---- target ----
    q = y.quantile([.5, .75, .9, .95, .99]).to_dict()
    q1, q3 = y.quantile([.25, .75])
    fence = q3 + 1.5 * (q3 - q1)
    S["target"] = {"mean": y.mean(), "median": y.median(), "std": y.std(), "min": y.min(), "max": y.max(),
                   "skew": y.skew(), "kurtosis": y.kurt(), "q": {str(k): v for k, v in q.items()},
                   "iqr_fence": fence, "frac_above_fence": float((y > fence).mean()),
                   "skew_log1p": float(np.log1p(y).skew())}
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    ax[0].hist(y, bins=60, color="#3b6ea5"); ax[0].set(title="Appliances (Wh / 10 min)", xlabel="Wh")
    ax[0].axvline(fence, color="r", ls="--", lw=1, label="IQR fence"); ax[0].legend()
    ax[1].hist(np.log1p(y), bins=60, color="#5aa469"); ax[1].set(title="log(1 + Appliances)", xlabel="log Wh")
    ax[2].boxplot(y, flierprops=dict(markersize=2)); ax[2].set(title="Box plot", ylabel="Wh")
    save("target_distribution.png")

    # ---- temporal structure ----
    daily = dev.set_index("date")[C.TARGET].resample("D").mean()
    fig, ax = plt.subplots(2, 1, figsize=(11, 5))
    ax[0].plot(daily.index, daily.values, color="#3b6ea5"); ax[0].set(title="Daily mean consumption", ylabel="Wh / 10 min")
    w = dev[dev["date"] < dev["date"].min() + pd.Timedelta(days=7)]
    ax[1].plot(w["date"], w[C.TARGET], lw=.8, color="#c0504d"); ax[1].set(title="First week at 10-minute resolution", ylabel="Wh")
    save("target_timeseries.png")

    hourly = dev.assign(h=dev["date"].dt.hour, we=dev["is_weekend"]).groupby(["we", "h"])[C.TARGET].mean().unstack(0)
    hourly.columns = ["Weekday", "Weekend"]
    S["hourly_profile"] = {k: hourly[k].round(2).tolist() for k in hourly}
    S["peak_hour_weekday"] = int(hourly["Weekday"].idxmax()); S["peak_hour_weekend"] = int(hourly["Weekend"].idxmax())
    S["trough_hour"] = int(hourly["Weekday"].idxmin())
    hourly.plot(figsize=(6, 3.2), marker="o", ms=3); plt.title("Mean consumption by hour of day"); plt.xlabel("Hour"); plt.ylabel("Wh")
    save("hourly_profile.png")

    acf = {k: float(y.autocorr(k)) for k in (1, 2, 3, 6, 12, 36, 72, 144)}
    S["acf"] = acf
    plt.figure(figsize=(6, 3)); lags = np.arange(1, 150)
    plt.bar(lags, [y.autocorr(int(k)) for k in lags], color="#3b6ea5"); plt.title("Autocorrelation of the target (lag in 10-min steps)")
    plt.xlabel("Lag"); plt.ylabel("ACF"); save("acf.png")

    # ---- relationships ----
    cand = raw_dev[[C.TARGET] + C.EXCLUDED + C.RAW_INPUTS].corr()
    sp = raw_dev[[C.TARGET] + C.EXCLUDED + C.RAW_INPUTS].corr(method="spearman")
    pr = cand[C.TARGET].drop(C.TARGET)
    S["corr_pearson"] = pr.round(4).to_dict(); S["corr_spearman"] = sp[C.TARGET].drop(C.TARGET).round(4).to_dict()
    top = pr.reindex(pr.abs().sort_values(ascending=False).index)
    plt.figure(figsize=(6, 6.5)); top.head(20)[::-1].plot.barh(color=["#c0504d" if v < 0 else "#3b6ea5" for v in top.head(20)[::-1]])
    plt.title("Pearson correlation with target (top 20 by |r|)"); save("corr_with_target.png")

    feats = list(top.abs().head(14).index) + [C.TARGET]
    cm = raw_dev[feats].corr().values
    plt.figure(figsize=(7, 6)); plt.imshow(cm, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(feats)), feats, rotation=90); plt.yticks(range(len(feats)), feats); plt.colorbar(shrink=.8)
    plt.grid(False); plt.title("Correlation heat-map (most target-correlated variables)")
    for i in range(len(feats)):
        for j in range(len(feats)):
            plt.text(j, i, f"{cm[i, j]:.1f}", ha="center", va="center", fontsize=5)
    save("corr_heatmap.png")

    Xc = dev[C.ENV_FEATURES].corr().abs().to_numpy(copy=True); np.fill_diagonal(Xc, 0)
    iu = np.triu_indices_from(Xc, 1)
    S["n_pairs_corr_gt_090"] = int((Xc[iu] > .9).sum())
    order = np.argsort(-Xc[iu])[:6]
    S["top_collinear_pairs"] = [(C.ENV_FEATURES[iu[0][k]], C.ENV_FEATURES[iu[1][k]], float(Xc[iu][k])) for k in order]

    fr = {}
    for c in C.RAW_INPUTS:
        a, b = dev[c].quantile([.25, .75]); f = b - a
        fr[c] = float(((dev[c] < a - 1.5 * f) | (dev[c] > b + 1.5 * f)).mean())
    S["feature_outlier_frac_top"] = dict(sorted(fr.items(), key=lambda kv: -kv[1])[:6])

    top4 = list(top.drop([c for c in C.EXCLUDED if c in top.index]).abs().sort_values(ascending=False).head(4).index)
    fig, ax = plt.subplots(1, 4, figsize=(12, 3))
    for a, c in zip(ax, top4):
        a.hexbin(dev[c], y, gridsize=35, cmap="viridis", mincnt=1, bins="log"); a.set(xlabel=c, ylabel="Appliances")
    plt.suptitle("Target vs. the four most correlated measurements (log-density)"); save("scatter_top.png")

    # ---- unsupervised exploration (scaled ENV features, dev only) ----
    Z = StandardScaler().fit_transform(dev[C.ENV_FEATURES])
    pca = PCA().fit(Z); cum = np.cumsum(pca.explained_variance_ratio_)
    S["pca"] = {"first5": pca.explained_variance_ratio_[:5].round(4).tolist(),
                "n90": int(np.searchsorted(cum, .90) + 1), "n95": int(np.searchsorted(cum, .95) + 1),
                "n99": int(np.searchsorted(cum, .99) + 1), "n_features": Z.shape[1]}
    sc = PCA(n_components=2).fit_transform(Z)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(range(1, len(cum) + 1), cum, marker="o", ms=3); ax[0].axhline(.95, color="r", ls="--", lw=1)
    ax[0].set(title="PCA cumulative explained variance", xlabel="Components", ylabel="Cumulative ratio")
    sp_ = ax[1].scatter(sc[:, 0], sc[:, 1], c=np.log1p(y), s=2, cmap="viridis"); plt.colorbar(sp_, ax=ax[1], label="log(1+Appliances)")
    ax[1].set(title="First two principal components", xlabel="PC1", ylabel="PC2")
    save("pca.png")

    ks = range(2, 11); rng = np.random.RandomState(0)
    idx = rng.choice(len(Z), min(4000, len(Z)), replace=False)
    inertia, sil, bic = [], [], []
    for k in ks:
        km = KMeans(k, n_init=5, random_state=0).fit(Z)
        inertia.append(km.inertia_); sil.append(silhouette_score(Z[idx], km.labels_[idx]))
        bic.append(GaussianMixture(k, covariance_type="diag", random_state=0).fit(Z).bic(Z))
    kbest = list(ks)[int(np.argmax(sil))]
    S["kmeans"] = {"ks": list(ks), "inertia": inertia, "silhouette": sil, "k_best_silhouette": kbest}
    S["gmm"] = {"bic": bic, "k_best_bic": list(ks)[int(np.argmin(bic))]}
    km = KMeans(kbest, n_init=10, random_state=0).fit(Z)
    prof = dev.assign(cl=km.labels_).groupby("cl")[C.TARGET].agg(["mean", "median", "count"]).round(1)
    S["kmeans_profile"] = prof.reset_index().to_dict("records")
    S["kmeans_target_spread"] = float(prof["mean"].max() - prof["mean"].min())
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    ax[0].plot(list(ks), inertia, marker="o"); ax[0].set(title="K-Means elbow", xlabel="k", ylabel="Inertia")
    ax[1].plot(list(ks), sil, marker="o", color="g"); ax[1].set(title="Silhouette score", xlabel="k")
    ax[2].plot(list(ks), bic, marker="o", color="m"); ax[2].set(title="GMM BIC (diag cov.)", xlabel="components")
    save("cluster_selection.png")

    # ---- split diagram ----
    n = len(df); tscv = TimeSeriesSplit(C.CV_SPLITS, gap=C.CV_GAP)
    fig, ax = plt.subplots(figsize=(10, 2.8))
    for i, (tr, va) in enumerate(tscv.split(dev)):
        ax.barh(i, len(tr), left=0, color="#3b6ea5"); ax.barh(i, len(va), left=va[0], color="#e0a030")
    ax.barh(C.CV_SPLITS, len(dev), color="#3b6ea5", alpha=.5); ax.barh(C.CV_SPLITS, len(test), left=len(dev), color="#5aa469")
    ax.set_yticks(range(C.CV_SPLITS + 1)); ax.set_yticklabels([f"CV fold {i+1}" for i in range(C.CV_SPLITS)] + ["Final"])
    ax.set(xlabel="Chronological row index", title="Expanding-window CV (blue=train, orange=validation, green=held-out test)")
    ax.grid(False); ax.invert_yaxis(); save("split_scheme.png")

    json.dump(S, open(C.ART_DIR / "eda_stats.json", "w"), indent=1, default=float)
    print("EDA done. Figures in", C.FIG_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=str(C.DEFAULT_DATA))
    main(ap.parse_args().data)
