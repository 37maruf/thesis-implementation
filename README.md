# Bangladesh Vegetable Crop Yield Prediction — Deployment App

Streamlit **inference-only** app for the trained ST-GNN + Temporal
Transformer hybrid model (61 districts × 8 crops × 11 years, 2014–2024).

This app does **not** retrain, does **not** modify the architecture, and
does **not** fit a new scaler on user input — it loads the exact trained
weights, scalers, and graph exported from the training notebook and runs
`model.eval()` + `torch.no_grad()` inference.

---

## Artifact status: complete (5/5 folds)

All 5 folds now have a complete artifact set — `scaler_fold1.pkl` (the
one previously missing) has been added alongside `scaler_fold2.pkl` …
`scaler_fold5.pkl` and all 10 model weight files. `src/config.py`
auto-detects this at startup (`AVAILABLE_FOLDS = [1, 2, 3, 4, 5]`), so the
app now runs the **full 5-fold ensemble** with no code changes required.
The fold-availability check in `config.py` is left in place — if any
fold's scaler or weights are ever removed again, the app will
automatically fall back to whichever folds are complete and show a
sidebar warning, rather than failing or guessing.

---

## Project structure

```
project/
├── app.py                     # Streamlit UI
├── requirements.txt
├── README.md
│
├── data/
│   └── historical_data.csv    # raw (Crop, District, Year, features, Yield)
│                               # — used to build temporal & spatial lag
│                               #   features for any prediction
│
├── models/
│   ├── stgnn_fold1.pt … stgnn_fold5.pt
│   ├── transformer_fold1.pt … transformer_fold5.pt
│   ├── scaler_fold1.pkl … scaler_fold5.pkl
│   ├── graph.pkl               # district adjacency + edge_index arrays
│   └── deployment_config.json  # feature order, encodings, y_mean/y_std,
│                                # architecture hyperparams, deployment alpha
│
└── src/
    ├── config.py               # loads deployment_config.json + graph.pkl
    ├── graph.py                # district adjacency graph tensors
    ├── feature_engineering.py  # reproduces training's Cell 4 formulas
    ├── preprocessing.py        # scaler + model loading (no fitting/training)
    ├── stgnn_model.py          # STGNNv9 architecture (exact copy of Cell 7)
    ├── transformer_model.py    # TemporalYieldTransformer (exact copy of Cell 10)
    └── inference.py            # orchestrates the full hybrid pipeline
```

## Setup

```bash
pip install -r requirements.txt
```

`torch` and `torch-geometric` wheels are platform/Python-version specific.
`requirements.txt` pins the CPU-only build (`torch==2.2.2+cpu` via
`--extra-index-url https://download.pytorch.org/whl/cpu`), and
`runtime.txt` pins **Python 3.11** — that build only ships wheels for
Python ≤3.11, so if the deploy environment uses a newer Python, `pip`
silently fails to install `torch` and the app crashes at `import torch`.

**If deploying on Streamlit Community Cloud:** in addition to
`runtime.txt`, open your app's **Settings → General → Python version**
(or the "Advanced settings" shown at first deploy) and set it to **3.11**
explicitly — the dropdown setting can override `runtime.txt`. Then reboot
the app from "Manage app" so it rebuilds with a clean environment (a
partially-failed install can get cached).

If you'd rather not pin Python 3.11, tell me which Python version your
host actually uses and I'll repin `torch`/`torch-geometric` to a build
that has wheels for it.

## Run

```bash
streamlit run app.py
```

## Where files go

| Artifact | Location |
|---|---|
| `data1 (1).csv` (raw dataset) | not needed by the app — `historical_data.csv` already contains everything required |
| `historical_data.csv` | `data/historical_data.csv` |
| `stgnn_fold*.pt` | `models/` |
| `transformer_fold*.pt` | `models/` |
| `scaler_fold*.pkl` | `models/` |
| `graph.pkl` | `models/` |
| `deployment_config.json` | `models/` |

## Inference pipeline (exactly as specified)

```
user input (Crop, District, Year, 10 raw environmental values)
    ↓
raw feature construction
    ↓
historical data retrieval (historical_data.csv — same crop, all districts,
    trailing window of years ending at the selected year)
    ↓
exact feature engineering (temporal lags/rolling, spatial lags via
    ADJACENCY, all Cell 4 engineered indices — same formulas as training)
    ↓
exact feature ordering (ALL_FEATURES from deployment_config.json)
    ↓
same per-fold StandardScaler (loaded from disk, never refit)
    ↓
ST-GNN inference (full 61-district graph, per-timestep GAT + GRU)
    +
Temporal Transformer inference (full sequence + attention pooling)
    ↓  (both averaged across available CV folds — an "Ensemble Avg", as in training)
alpha-weighted hybrid fusion (fixed deployment_alpha = 0.53, never
    re-optimized on the fly)
    ↓
inverse target normalization (pred * y_std_all + y_mean_all)
    ↓
Streamlit result
```

### A note on "Year"

The ST-GNN and Transformer were trained on a fixed 11-year window
(2014–2024), always predicting the yield of the **last** year in that
window. Selecting **Year = 2024** reproduces training's exact input shape
and is the most directly comparable to the reported R²/MAE/RMSE metrics.
Selecting an earlier year uses a shorter trailing window (there's no data
before 2014) — the architecture handles this fine (GRU/attention pooling
both support variable-length sequences), but predictions for years far
from 2024 are less well-supported by what the model saw in training. The
app shows a caption noting the window length used for each prediction.

### Reported metrics (from training, never recomputed live)

| Model | OOF R² | OOF MAE | OOF RMSE |
|---|---|---|---|
| ST-GNN | 0.872 | 0.670 | 0.917 |
| Transformer | 0.867 | 0.660 | 0.933 |
| Hybrid (nested LOFO) | 0.891 | 0.599 | 0.846 |

`Yield` is defined as `Production (M.Ton) / Area (Acres)`, so predictions
are reported in **M.Ton / Acre**.
