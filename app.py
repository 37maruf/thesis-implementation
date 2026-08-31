"""
Bangladesh Vegetable Crop Yield Prediction — Streamlit deployment app.

DEPLOYMENT / INFERENCE ONLY. This app loads the already-trained ST-GNN +
Temporal Transformer hybrid model (5-fold ensemble, alpha-weighted fusion)
and runs inference. It does not retrain, does not modify the architecture,
and does not fit a new scaler on user input.
"""
import sys
import os

import numpy as np
import pandas as pd
import streamlit as st
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config as cfg
from src import graph as g
from src import preprocessing
from src import feature_engineering as fe
from src.inference import run_hybrid_inference

st.set_page_config(page_title="BD Crop Yield Prediction", page_icon="🌾", layout="wide")


# ----------------------------------------------------------------------
# Cached resources — loaded once per session
# ----------------------------------------------------------------------
@st.cache_resource
def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@st.cache_resource
def get_edges(_device):
    return g.get_edge_tensors(_device)


@st.cache_resource
def get_models(_device):
    return preprocessing.load_all_folds(_device)


@st.cache_data
def get_historical_data():
    return pd.read_csv(cfg.HISTORICAL_DATA_PATH)


device = get_device()
edge_index, edge_index_ext = get_edges(device)
folds = get_models(device)
historical_df = get_historical_data()

# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("About this model")
    st.markdown(
        "A **Spatio-Temporal Hybrid** deep learning model for vegetable "
        "crop yield prediction across Bangladesh, combining:\n\n"
        "- **ST-GNN**: 3-layer FiLM-conditioned GAT (2-hop district graph, "
        "DropEdge, adversarial district discriminator) + 2-layer GRU\n"
        "- **Temporal Transformer**: learned positional encoding, "
        "crop scale/bias embeddings, stochastic-depth encoder, "
        "attention pooling\n"
        "- **Hybrid fusion**: `alpha * ST-GNN + (1-alpha) * Transformer`, "
        f"with alpha = **{cfg.DEPLOYMENT_ALPHA:.2f}** selected via nested "
        "leave-one-fold-out validation during training"
    )

    st.header("Dataset")
    st.markdown(
        f"- **{cfg.N_DIST} districts** × **{cfg.N_CROPS} crops** × "
        f"**{cfg.N_YEARS} years** ({cfg.YEAR_MIN}–{cfg.YEAR_MAX})\n"
        f"- Crops: {', '.join(cfg.CROPS)}"
    )

    st.header("Performance (out-of-fold, spatial CV)")
    m = cfg.METRICS
    st.markdown(
        f"- ST-GNN: **R² = {m['stgnn_oof_r2']:.3f}**, "
        f"MAE = {m['stgnn_oof_mae']:.3f}\n"
        f"- Transformer: **R² = {m['transformer_oof_r2']:.3f}**, "
        f"MAE = {m['transformer_oof_mae']:.3f}\n"
        f"- Hybrid (nested LOFO): **R² = {m['hybrid_lofo_r2']:.3f}**, "
        f"MAE = {m['hybrid_lofo_mae']:.3f}"
    )
    st.caption(
        "This is a regression model — R² is a goodness-of-fit measure, "
        "not classification accuracy."
    )

    if cfg.MISSING_FOLDS:
        st.warning(
            f"⚠️ Fold(s) {cfg.MISSING_FOLDS} excluded from the ensemble — "
            f"scaler artifact missing for those folds. Running on "
            f"{len(cfg.AVAILABLE_FOLDS)} of {cfg.N_FOLDS} trained folds."
        )

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.title("🌾 Bangladesh Vegetable Crop Yield Prediction")
st.caption("Spatio-Temporal Hybrid Deep Learning Model")
st.divider()

# ----------------------------------------------------------------------
# Input section
# ----------------------------------------------------------------------
st.subheader("1. Select crop, district, and year")
c1, c2, c3 = st.columns(3)
with c1:
    crop = st.selectbox("Crop", cfg.CROPS)
with c2:
    district = st.selectbox("District", cfg.DISTRICTS)
with c3:
    year = st.selectbox("Year", sorted(cfg.YEARS, reverse=True))

years_window_preview = fe.build_window_years(year)
if len(years_window_preview) < cfg.N_YEARS:
    st.caption(
        f"ℹ️ Using a {len(years_window_preview)}-year historical window "
        f"({years_window_preview[0]}–{years_window_preview[-1]}) — the "
        f"model was trained on a full {cfg.N_YEARS}-year window ending in "
        f"{cfg.YEAR_MAX}, so predictions for {cfg.YEAR_MAX} are the most "
        f"directly comparable to the reported performance metrics."
    )

st.subheader("2. Current environmental conditions")
st.caption(
    "Enter the raw, real-world conditions for the selected district/year. "
    "Every engineered feature (spatial lags, temporal lags, indices) is "
    "generated automatically from these values plus historical data."
)

defaults = fe.default_raw_inputs(historical_df, crop, district)

col1, col2 = st.columns(2)
with col1:
    area = st.number_input("Area (Acres)", min_value=0.01, value=max(defaults.get('Area (Acres)', 100.0), 0.01), step=1.0)
    temp = st.number_input("Temperature at 2 Meters Range (°C)", value=defaults.get('Temperature at 2 Meters Range (C)', 25.0))
    soil_temp = st.number_input("Soil Temperature 0–7cm (°C)", value=defaults.get('soil_temperature_0_to_7cm(C)', 25.0))
    root_zone = st.number_input("Root Zone Soil Wetness (0–100cm)", min_value=0.0, max_value=1.0,
                                 value=float(np.clip(defaults.get('Root Zone Soil Wetness (surface to 100 cm below)', 0.5), 0.0, 1.0)))
    surface_wet = st.number_input("Surface Soil Wetness (0–5cm)", min_value=0.0, max_value=1.0,
                                   value=float(np.clip(defaults.get('Surface Soil Wetness (surface to 5 cm below)', 0.5), 0.0, 1.0)))
with col2:
    sm7 = st.number_input("Soil Moisture 0–7cm (m³/m³)", min_value=0.0, max_value=1.0,
                           value=float(np.clip(defaults.get('soil_moisture_0_to_7cm(m\u00b3/m\u00b3)', 0.3), 0.0, 1.0)))
    sm28 = st.number_input("Soil Moisture 7–28cm (m³/m³)", min_value=0.0, max_value=1.0,
                            value=float(np.clip(defaults.get('soil_moiture_7_to_28cm(m\u00b3/m\u00b3)', 0.3), 0.0, 1.0)))
    rain = st.number_input("Total Rainfall (mm)", min_value=0.0, value=max(defaults.get('total_rain_mm', 100.0), 0.0))
    humidity = st.number_input("Relative Humidity 2m (%)", min_value=0.0, max_value=100.0,
                                value=float(np.clip(defaults.get('relative_humidity_2m(%)', 70.0), 0.0, 100.0)))
    precip = st.number_input("Precipitation Corrected (mm)", min_value=0.0, value=max(defaults.get('Precipitation Corrected (mm)', 50.0), 0.0))

user_raw_features = {
    'Area (Acres)': area,
    'Temperature at 2 Meters Range (C)': temp,
    'soil_temperature_0_to_7cm(C)': soil_temp,
    'Root Zone Soil Wetness (surface to 100 cm below)': root_zone,
    'Surface Soil Wetness (surface to 5 cm below)': surface_wet,
    'soil_moisture_0_to_7cm(m\u00b3/m\u00b3)': sm7,
    'soil_moiture_7_to_28cm(m\u00b3/m\u00b3)': sm28,
    'total_rain_mm': rain,
    'relative_humidity_2m(%)': humidity,
    'Precipitation Corrected (mm)': precip,
}

# ----------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------
errors = []
if area <= 0:
    errors.append("Area (Acres) must be greater than 0.")
if rain < 0:
    errors.append("Total Rainfall cannot be negative.")
if precip < 0:
    errors.append("Precipitation Corrected cannot be negative.")
if not (0.0 <= humidity <= 100.0):
    errors.append("Relative Humidity must be between 0 and 100%.")
if not (0.0 <= sm7 <= 1.0) or not (0.0 <= sm28 <= 1.0):
    errors.append("Soil moisture values must be between 0 and 1 (m³/m³).")
if not (0.0 <= root_zone <= 1.0) or not (0.0 <= surface_wet <= 1.0):
    errors.append("Soil wetness values must be between 0 and 1.")
if not (-10 <= temp <= 55) or not (-10 <= soil_temp <= 55):
    errors.append("Temperature values look out of a physically valid range (-10 to 55°C).")

for e in errors:
    st.error(e)

st.divider()

# ----------------------------------------------------------------------
# Predict
# ----------------------------------------------------------------------
st.subheader("3. Predict")
predict_clicked = st.button("🔮 Predict Yield", type="primary", disabled=bool(errors))

if predict_clicked:
    with st.spinner("Running ST-GNN + Transformer hybrid inference..."):
        result = run_hybrid_inference(
            historical_df, crop, district, year, user_raw_features,
            folds, edge_index, edge_index_ext, device,
        )

    st.subheader("4. Prediction result")
    st.metric("Predicted Yield (Hybrid)", f"{result['hybrid_prediction']:.3f} M.Ton / Acre")

    b1, b2, b3 = st.columns(3)
    b1.metric("ST-GNN prediction", f"{result['stgnn_prediction']:.3f} M.Ton/Acre")
    b2.metric("Transformer prediction", f"{result['transformer_prediction']:.3f} M.Ton/Acre")
    b3.metric("Hybrid alpha (ST-GNN weight)", f"{result['alpha']:.2f}")

    st.caption(
        f"Ensemble averaged across fold(s) {result['folds_used']} · "
        f"historical window used: {result['years_window'][0]}–{result['years_window'][-1]} "
        f"({len(result['years_window'])} years)"
    )

    st.subheader("5. Model contribution")
    contrib_df = pd.DataFrame({
        "Model": ["ST-GNN", "Transformer"],
        "Weight in hybrid": [result['alpha'], 1 - result['alpha']],
    })
    st.bar_chart(contrib_df.set_index("Model"))

    st.subheader("6. Input summary")
    summary_df = pd.DataFrame({
        "Field": ["Crop", "District", "Year"] + list(user_raw_features.keys()),
        "Value": [crop, district, year] + [round(v, 4) for v in user_raw_features.values()],
    })
    st.dataframe(summary_df, hide_index=True, use_container_width=True)

    st.subheader("7. Historical yield trend")
    hist_series = (historical_df[(historical_df['Crop'] == crop) &
                                  (historical_df['District'] == district)]
                   .sort_values('Year')[['Year', 'Yield']])
    if len(hist_series):
        trend_df = hist_series.set_index('Year').rename(columns={'Yield': 'Historical Yield'})
        pred_row = pd.DataFrame({'Predicted (Hybrid)': [result['hybrid_prediction']]}, index=[year])
        combined = trend_df.join(pred_row, how='outer')
        st.line_chart(combined)
    else:
        st.info(f"No historical Yield records for {crop} in {district} to plot a trend.")
