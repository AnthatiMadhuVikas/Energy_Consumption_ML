"""Shared utilities: data loading, feature engineering, custom transformers.

Everything that the saved pipelines depend on lives here so that
train.py and app.py unpickle the same classes.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"
FIG_DIR = ART_DIR / "figures"
DEFAULT_DATA = DATA_DIR / "energydata_complete.csv"

TARGET = "Appliances"                       # Wh per 10-minute interval
SENSOR_COLS = [f"T{i}" for i in range(1, 10)] + [f"RH_{i}" for i in range(1, 10)]
WEATHER_COLS = ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]
RAW_INPUTS = SENSOR_COLS + WEATHER_COLS
EXCLUDED = ["rv1", "rv2", "lights"]         # see report, Section 4
INDOOR_T = ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"]       # T6 is outdoors
INDOOR_RH = ["RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_7", "RH_8", "RH_9"]
TIME_COLS = ["hour_sin", "hour_cos", "dow", "is_weekend"]
ENG_COLS = ["T_in_mean", "RH_in_mean", "T_diff_in_out"]
LAG_COLS = ["app_lag1", "app_lag2", "app_lag3", "app_lag6", "app_roll6", "app_roll36"]
ENV_FEATURES = RAW_INPUTS + TIME_COLS + ENG_COLS            # no target history
HIST_FEATURES = ENV_FEATURES + LAG_COLS                     # + past consumption
FEATURE_SETS = {"env_only": ENV_FEATURES, "with_history": HIST_FEATURES}
MAX_LAG_WINDOW = 36
TEST_FRACTION = 0.20
CV_SPLITS = 5
CV_GAP = 36                                                 # 6 h purge gap between folds


def load_raw(path=DEFAULT_DATA):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def add_time_features(df):
    out = df.copy()
    d = pd.to_datetime(out["date"])
    hf = d.dt.hour + d.dt.minute / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * hf / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hf / 24)
    out["dow"] = d.dt.dayofweek
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["T_in_mean"] = out[INDOOR_T].mean(axis=1)
    out["RH_in_mean"] = out[INDOOR_RH].mean(axis=1)
    out["T_diff_in_out"] = out["T_in_mean"] - out["T_out"]
    return out


def add_history(df):
    """Past-only target features. shift(>=1) guarantees no look-ahead."""
    out = df.copy()
    s = out[TARGET]
    for k in (1, 2, 3, 6):
        out[f"app_lag{k}"] = s.shift(k)
    out["app_roll6"] = s.shift(1).rolling(6).mean()
    out["app_roll36"] = s.shift(1).rolling(36).mean()
    return out


def prepare(raw):
    """Raw CSV -> modelling frame (sorted, features built, warm-up rows dropped)."""
    df = add_history(add_time_features(raw.sort_values("date").reset_index(drop=True)))
    return df.iloc[MAX_LAG_WINDOW:].reset_index(drop=True)


def split_dev_test(df, test_fraction=TEST_FRACTION):
    """Chronological split: the last 20 % is the untouched test set."""
    n_test = int(round(len(df) * test_fraction))
    return df.iloc[:-n_test].reset_index(drop=True), df.iloc[-n_test:].reset_index(drop=True)


def make_row(inputs: dict, when, history: dict | None = None):
    """Build one model-ready row from raw user inputs (used by the app)."""
    row = {c: float(inputs[c]) for c in RAW_INPUTS}
    row["date"] = pd.Timestamp(when)
    df = add_time_features(pd.DataFrame([row]))
    if history is not None:
        for c in LAG_COLS:
            df[c] = float(history[c])
    return df


class ClusterFeatures(BaseEstimator, TransformerMixin):
    """Appends unsupervised features (K-Means distances or GMM posteriors).

    Fitted on the training fold only when used inside a Pipeline.
    """

    def __init__(self, method="kmeans", n_clusters=6, random_state=42):
        self.method = method
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        if self.method == "kmeans":
            self.model_ = KMeans(self.n_clusters, n_init=10, random_state=self.random_state).fit(X)
        else:
            self.model_ = GaussianMixture(self.n_clusters, covariance_type="diag",
                                          random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        extra = self.model_.transform(X) if self.method == "kmeans" else self.model_.predict_proba(X)
        return np.hstack([np.asarray(X), extra])
