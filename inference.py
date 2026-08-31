"""
Full hybrid inference pipeline:

  user input
    -> raw feature construction
    -> historical data retrieval
    -> exact feature engineering (temporal + spatial lags)
    -> exact feature ordering
    -> same per-fold scaler (loaded, never refit)
    -> ST-GNN inference  +  Transformer inference   (averaged across the
       available CV folds, exactly like CELL 9/10's "Ensemble Avg")
    -> alpha-weighted hybrid fusion (fixed deployment alpha, never
       re-optimized on the fly)
    -> inverse target normalization (y_mean_all / y_std_all)
"""
import numpy as np
import torch
from torch_geometric.data import Data

from . import config as cfg
from .feature_engineering import build_engineered_tensor
from .preprocessing import scale_tensor


def run_hybrid_inference(historical_df, crop: str, district: str, year: int,
                          user_raw_features: dict, folds: dict,
                          edge_index, edge_index_ext, device):
    """
    folds: dict returned by preprocessing.load_all_folds(device), i.e.
           {fold_id: {'scaler':.., 'stgnn':.., 'transformer':..}, ...}
    """
    X_raw, years_window = build_engineered_tensor(
        historical_df, crop, district, year, user_raw_features)
    seq_years = X_raw.shape[1]
    ci = cfg.CROP_ENC[crop]
    di = cfg.DISTRICTS.index(district)

    stgnn_fold_preds = []
    tf_fold_preds = []

    for fold_id, artifacts in folds.items():
        X_sc = scale_tensor(X_raw, artifacts['scaler'])

        # --- ST-GNN: message passing over the full district graph, one
        # timestep at a time, then GRU over the sequence — exactly like
        # CELL 8's make_seq / predict_raw. ---
        seq = [Data(x=torch.tensor(X_sc[:, t, :], dtype=torch.float).to(device),
                     edge_index=edge_index)
               for t in range(seq_years)]
        stgnn = artifacts['stgnn']
        with torch.no_grad():
            pred, _, _ = stgnn(seq, edge_index, edge_index_ext, ci=ci)
        stgnn_fold_preds.append(float(pred[di].cpu().numpy()) * cfg.Y_STD_ALL + cfg.Y_MEAN_ALL)

        # --- Transformer: whole sequence at once — exactly like CELL 10's
        # predict_raw_transformer. ---
        Xt = torch.tensor(X_sc, dtype=torch.float).to(device)  # (N_DIST, seq_years, N_FEATURES)
        tf_model = artifacts['transformer']
        with torch.no_grad():
            pred_tf, _ = tf_model(Xt, crop_id=ci)
        tf_fold_preds.append(float(pred_tf[di].cpu().numpy()) * cfg.Y_STD_ALL + cfg.Y_MEAN_ALL)

    stgnn_pred = float(np.mean(stgnn_fold_preds))
    tf_pred = float(np.mean(tf_fold_preds))
    alpha = cfg.DEPLOYMENT_ALPHA
    hybrid_pred = alpha * stgnn_pred + (1 - alpha) * tf_pred

    return {
        'stgnn_prediction': stgnn_pred,
        'transformer_prediction': tf_pred,
        'hybrid_prediction': hybrid_pred,
        'alpha': alpha,
        'folds_used': list(folds.keys()),
        'years_window': years_window,
        'stgnn_fold_preds': stgnn_fold_preds,
        'transformer_fold_preds': tf_fold_preds,
    }
