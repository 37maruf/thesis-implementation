"""
Deployment configuration loader.

Loads deployment_config.json (produced by CELL 12 of the training script)
and exposes every constant the rest of the app needs: exact feature order,
crop/district encodings, target de-normalization constants, model
architecture hyperparameters, and the deployment hybrid alpha. Nothing
here is recomputed or guessed — every value is read straight from the
artifact exported at training time.
"""
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')

CONFIG_PATH = os.path.join(MODEL_DIR, 'deployment_config.json')
GRAPH_PATH = os.path.join(MODEL_DIR, 'graph.pkl')
HISTORICAL_DATA_PATH = os.path.join(DATA_DIR, 'historical_data.csv')


def load_config():
    with open(CONFIG_PATH, 'r') as f:
        return json.load(f)


CFG = load_config()

CROPS = CFG['crops']
DISTRICTS = CFG['districts']
YEARS = CFG['years']
CROP_ENC = CFG['crop_enc']
DIST_ENC = CFG['dist_enc']
YEAR_MIN = CFG['year_min']
YEAR_MAX = CFG['year_max']
DIVISIONS = CFG['divisions']

FEATURE_COLS = CFG['feature_cols']
SPATIAL_LAG_COLS = CFG['spatial_lag_cols']
TEMP_COLS = CFG['temp_cols']
ENCODE_COLS = CFG['encode_cols']
EXTRA_COLS = CFG['extra_cols']
ALL_FEATURES = CFG['all_features']

N_FEATURES = CFG['n_features']
N_CROPS = CFG['n_crops']
N_DIST = CFG['n_dist']
N_YEARS = CFG['n_years']

Y_MEAN_ALL = CFG['y_mean_all']
Y_STD_ALL = CFG['y_std_all']

STGNN_ARCH = CFG['stgnn_arch']
TRANSFORMER_ARCH = CFG['transformer_arch']

N_FOLDS = CFG['n_folds']
DEPLOYMENT_ALPHA = CFG['deployment_alpha']
PER_FOLD_LOFO_ALPHAS = CFG['per_fold_lofo_alphas']

METRICS = CFG['metrics']


# -----------------------------------------------------------------------
# MISSING DEPLOYMENT ARTIFACT
# -----------------------------------------------------------------------
# scaler_fold1.pkl was not included in the artifact set you uploaded —
# only scaler_fold2.pkl .. scaler_fold5.pkl are present, even though all
# 5 stgnn_fold*.pt / transformer_fold*.pt weight files are there. A
# StandardScaler can't be reconstructed after the fact: its fit depends
# on exactly which ~49 districts were in fold 1's training split, and
# that split (fold_splits) wasn't exported either. Re-fitting a new
# scaler on deployment input would violate the "use the exact training
# scaler, never fit a new one" requirement, so this app does not do that
# — it simply excludes fold 1 from the ensemble.
#
# TO FIX: re-run the CELL 12 export cell in the training notebook and
# copy the resulting models/scaler_fold1.pkl into this project's
# models/ folder. Nothing else needs to change — AVAILABLE_FOLDS below
# will pick it up automatically.
def available_folds():
    folds = []
    for i in range(1, N_FOLDS + 1):
        scaler_path = os.path.join(MODEL_DIR, f'scaler_fold{i}.pkl')
        stgnn_path = os.path.join(MODEL_DIR, f'stgnn_fold{i}.pt')
        tf_path = os.path.join(MODEL_DIR, f'transformer_fold{i}.pt')
        if os.path.exists(scaler_path) and os.path.exists(stgnn_path) and os.path.exists(tf_path):
            folds.append(i)
    return folds


AVAILABLE_FOLDS = available_folds()
MISSING_FOLDS = [i for i in range(1, N_FOLDS + 1) if i not in AVAILABLE_FOLDS]
