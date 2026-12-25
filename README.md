# Household Appliance Energy Consumption Prediction (AIT511 Project II)

## Workflow (VS Code)
```
Appliance_Energy_Project.ipynb :  EDA -> Preprocessing -> Model training -> Evaluation -> Save model
app.py (Streamlit)             :  user inputs -> energy prediction (loads the saved model)
```

### Run it
1. Install Python 3.10+ and VS Code (with the *Python* and *Jupyter* extensions).
2. VS Code: **File > Open Folder** -> `appliance_energy`.
3. Terminal (**Terminal > New Terminal**):
   ```
   python -m venv .venv
   .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
4. Copy `energydata_complete.csv` into the `data/` folder.
5. Open `Appliance_Energy_Project.ipynb`, click **Select Kernel** (top right) -> the `.venv` Python, then **Run All**.
   * First code cell has `FAST = True` (about 20-40 min). Set `FAST = False` for the full grids (1-3 h).
   * If it is interrupted, just run the training cell again: finished models are cached.
6. Streamlit app (terminal, same folder): `streamlit run app.py`
7. Optional PDF report: edit the team names at the top of `make_report.py`, then `python make_report.py`.
   (Put app screenshots in `screenshots/` first.)

Alternative without the notebook: `python run_all.py` does the same thing from the command line.

---

Regression on the UCI *Appliances Energy Prediction* dataset (id 374). Target: `Appliances` (Wh per 10 min).
Chronological validation, 17 models x 2 feature sets, Streamlit app, auto-generated PDF report.

## 1. Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Run everything (needs internet once, for the dataset)
```bash
python run_all.py            # download -> EDA -> train -> report.pdf   (full grids; roughly 30-90 min)
python run_all.py --fast     # reduced grids, ~10 min, for a quick check
```
Or step by step: `python data.py`, `python eda.py`, `python train.py [--fast]`, `python make_report.py`.

If the automatic download fails, get `energydata_complete.csv` from
https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction and put it in `data/`.
Record your download date here: ______ (the dataset is not redistributed in this submission).

## 3. Launch the app
```bash
streamlit run app.py
```
Take 3-4 screenshots (Predict, Model comparison, Feature importance, Diagnostics), save them as PNG in `screenshots/`,
then re-run `python make_report.py` so they appear in Section 8 of the report.

## 4. Before submitting
* Edit the team name and member names at the top of `make_report.py`, then re-run it.
* Read Sections 3, 5, 6 of `report.pdf` and make sure you can explain each statement (viva). Sentences that depend on results are generated from your numbers; add your own interpretation where useful.
* Submit: `report.pdf`, all `.py` files, `artifacts/` (models + results), `requirements.txt`, this README.

## Files
| File | Purpose |
|---|---|
| `Appliance_Energy_Project.ipynb` | main notebook (EDA, preprocessing, training, evaluation, save) |
| `common.py` | features, splits, custom transformer (shared by training and app) |
| `data.py` | dataset download |
| `eda.py` | EDA, PCA, K-Means, GMM exploration -> `artifacts/figures`, `eda_stats.json` |
| `train.py` | time-series CV for all models, final test evaluation, saves `model_*.joblib`, `results.json` |
| `make_report.py` | builds `report.pdf` from results |
| `app.py` | Streamlit app |
| `tools/make_synthetic.py` | fake data generator for smoke tests only (never submit results from it) |

## Design decisions (short)
* Last 20 % of time = test set, used once. Tuning: expanding-window CV (5 folds, 36-row gap).
* Dropped `rv1`, `rv2` (random noise) and `lights` (another concurrent energy measurement).
* Two feature sets: environment+time, and environment+time+past consumption (lags use only the past).
* Primary metric MAE (heavy-tailed target); RMSE and R2 also reported.
