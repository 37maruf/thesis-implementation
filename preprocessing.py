"""
Model loading, scaler loading, and raw-tensor -> scaled-tensor conversion.

Mirrors CELL 8's get_fold_scaler_tensor exactly, except the StandardScaler
is loaded from disk (already fit during training) instead of being fit
here — this module never calls StandardScaler().fit(...) on anything.
Model weights are loaded with load_state_dict + eval(); nothing is
trained or randomly initialized for use.
"""
import os
import pickle

import torch

from . import config as cfg
from .stgnn_model import build_stgnn
from .transformer_model import build_transformer


def load_scaler(fold: int):
    path = os.path.join(cfg.MODEL_DIR, f'scaler_fold{fold}.pkl')
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_stgnn(fold: int, device):
    model = build_stgnn(device)
    state = torch.load(os.path.join(cfg.MODEL_DIR, f'stgnn_fold{fold}.pt'), map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def load_transformer(fold: int, device):
    model = build_transformer(device)
    state = torch.load(os.path.join(cfg.MODEL_DIR, f'transformer_fold{fold}.pt'), map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def load_all_folds(device):
    """Loads every fold that has a complete (scaler + ST-GNN + Transformer)
    artifact set (see config.AVAILABLE_FOLDS / config.MISSING_FOLDS)."""
    folds = {}
    for fold in cfg.AVAILABLE_FOLDS:
        folds[fold] = {
            'scaler': load_scaler(fold),
            'stgnn': load_stgnn(fold, device),
            'transformer': load_transformer(fold, device),
        }
    return folds


def scale_tensor(X_raw, scaler):
    """X_raw: (N_DIST, seq_years, N_FEATURES) -> same shape, scaled with
    the fold's already-fitted StandardScaler (flatten to rows x features,
    transform, reshape back — same as training's get_fold_scaler_tensor).
    No fitting happens here."""
    n_dist, seq_years, n_feat = X_raw.shape
    flat = X_raw.reshape(-1, n_feat)
    flat_scaled = scaler.transform(flat)
    return flat_scaled.reshape(n_dist, seq_years, n_feat).astype('float32')
