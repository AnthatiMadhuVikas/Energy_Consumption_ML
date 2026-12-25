"""Creates a SYNTHETIC file with the same schema as energydata_complete.csv.
ONLY for smoke-testing the code without internet. Never use for the submission."""
import numpy as np, pandas as pd, sys
rng = np.random.default_rng(0)
n = 19735
t = pd.date_range("2016-01-11 17:00", periods=n, freq="10min")
h = t.hour + t.minute / 60
day = np.sin(2 * np.pi * (h - 9) / 24)
tout = 5 + 4 * day + np.cumsum(rng.normal(0, .05, n)) + np.linspace(0, 8, n)
df = pd.DataFrame({"date": t})
act = np.clip(60 + 40 * (np.sin(2*np.pi*(h-17)/24) > .3) + 25*np.exp(-((h-7.5)/1.5)**2)*60/25, 0, None)
act = act * np.exp(rng.normal(0, .5, n))
act += rng.binomial(1, .02, n) * rng.uniform(200, 800, n)
for i in range(1, 10):
    df[f"T{i}"] = 19 + 0.25 * tout + 0.8 * day + rng.normal(0, .5, n) + .004 * act + (i % 3 - 1) * .5
    df[f"RH_{i}"] = np.clip(40 + rng.normal(0, 4, n) - .5 * tout + (i % 4) * 2, 20, 90)
df["T6"] = tout + rng.normal(0, .5, n)
df["T_out"] = tout + rng.normal(0, .3, n)
df["Press_mm_hg"] = 755 + np.cumsum(rng.normal(0, .15, n)) % 20
df["RH_out"] = np.clip(80 - 2 * day * 10 + rng.normal(0, 8, n), 20, 100)
df["Windspeed"] = np.abs(rng.normal(4, 2.5, n))
df["Visibility"] = np.clip(rng.normal(38, 12, n), 1, 66)
df["Tdewpoint"] = df["T_out"] - 3 - rng.uniform(0, 3, n)
df["lights"] = rng.choice([0, 10, 20, 30], n, p=[.8, .1, .07, .03])
df["Appliances"] = (np.round(act / 10) * 10).astype(int)
df["rv1"] = rng.uniform(0, 50, n); df["rv2"] = df["rv1"]
cols = ["date", "Appliances", "lights"] + [c for i in range(1, 10) for c in (f"T{i}", f"RH_{i}")] + \
       ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint", "rv1", "rv2"]
out = sys.argv[1] if len(sys.argv) > 1 else "data/SYNTHETIC_smoke_test.csv"
df[cols].to_csv(out, index=False); print("wrote", out, df.shape)
