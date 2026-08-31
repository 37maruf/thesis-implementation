"""
Feature engineering for inference.

Reproduces, feature-for-feature, the logic in CELL 4 (engineer_features)
and the spatial-lag block of CELL 3/4 of the training script. No new
formulas are introduced here — every calculation mirrors training
exactly. What's different is scope: instead of engineering the whole
11-year x 61-district x 8-crop dataset at once, this module engineers a
single crop's district graph across a trailing window of years ending at
the year being predicted, with the target district's target-year raw
environmental values replaced by the user's form inputs. Every other
cell — every other district, every other year — comes straight from
historical_data.csv, exactly as CELL 4 would have produced it.
"""
import numpy as np
import pandas as pd

from . import config as cfg
from . import graph as g

# Unpack the 10 raw feature names once, in the exact training order, so
# the formulas below never risk a typo in a long unicode column name.
(F_AREA, F_TEMP, F_SOILTEMP, F_ROOTZONE, F_SURFACE,
 F_SM7, F_SM28, F_RAIN, F_HUM, F_PRECIP) = cfg.FEATURE_COLS


def _crop_yield_stats(historical_df: pd.DataFrame):
    """crop_m / crop_s exactly as training:
    groupby('Crop')['Yield'].mean() / .std().clip(lower=0.01)."""
    m = historical_df.groupby('Crop')['Yield'].mean()
    s = historical_df.groupby('Crop')['Yield'].std().clip(lower=0.01)
    return m, s


def _yield_lag_features(historical_df: pd.DataFrame, crop: str, district: str, target_year: int):
    """Yield_lag1/2/3, Yield_rolling3/5, Yield_crop_norm_lag1,
    yield_momentum, yield_accel for one (crop, district) at target_year —
    identical formulas to training's groupby(['Crop','District'])['Yield']
    .shift(k) / .shift(1).rolling(w, min_periods=1).mean(), using the
    district's real recorded Yield history strictly before target_year."""
    series = (historical_df[(historical_df['Crop'] == crop) &
                             (historical_df['District'] == district)]
              .sort_values('Year'))
    prior = series[series['Year'] < target_year].sort_values('Year')

    crop_m, crop_s = _crop_yield_stats(historical_df)
    cm = crop_m.get(crop, historical_df['Yield'].mean())
    cs = crop_s.get(crop, max(historical_df['Yield'].std(), 0.01))

    def yield_at_offset(k):
        yrs = prior[prior['Year'] == target_year - k]
        return float(yrs['Yield'].iloc[0]) if len(yrs) else None

    lag1, lag2, lag3 = yield_at_offset(1), yield_at_offset(2), yield_at_offset(3)

    # training's fillna(...) target for Yield_lag*/rolling* is the
    # (Crop, District) mean Yield over that district's full series
    dist_mean = float(series['Yield'].mean()) if len(series) else float(historical_df['Yield'].mean())

    lag1_f = lag1 if lag1 is not None else dist_mean
    lag2_f = lag2 if lag2 is not None else dist_mean
    lag3_f = lag3 if lag3 is not None else dist_mean

    last3 = prior.tail(3)['Yield'].tolist()
    rolling3 = float(np.mean(last3)) if last3 else dist_mean
    last5 = prior.tail(5)['Yield'].tolist()
    rolling5 = float(np.mean(last5)) if last5 else dist_mean

    # Yield_crop_norm_lag1: crop-normalized value of the actual previous
    # year's yield, or 0 with no previous year — matches training's
    # .shift(1).fillna(0) applied to the (un-filled) Yield_crop_norm column
    crop_norm_lag1 = (lag1 - cm) / cs if lag1 is not None else 0.0

    yield_momentum = lag1_f - lag2_f
    yield_accel = (lag1_f - lag2_f) - (lag2_f - lag3_f)

    return {
        'Yield_lag1': lag1_f, 'Yield_lag2': lag2_f, 'Yield_lag3': lag3_f,
        'Yield_rolling3': rolling3, 'Yield_rolling5': rolling5,
        'Yield_crop_norm_lag1': crop_norm_lag1,
        'yield_momentum': yield_momentum, 'yield_accel': yield_accel,
    }


def _raw_row_for(historical_df, crop, district, year, crop_year_fallback=None):
    """Looks up a district's raw FEATURE_COLS values for (crop, year).
    Falls back to the crop-year mean across available districts if the
    exact (crop, district, year) row is absent — a small number of
    combinations were dropped during training (zero-area / NaN-yield
    rows), and this keeps the graph fully populated the way it needed to
    be for the GAT layers to run over all N_DIST nodes every year."""
    row = historical_df[(historical_df['Crop'] == crop) &
                         (historical_df['District'] == district) &
                         (historical_df['Year'] == year)]
    if len(row):
        return row.iloc[0][cfg.FEATURE_COLS].astype(float).to_dict()
    if crop_year_fallback is not None and len(crop_year_fallback):
        return crop_year_fallback[cfg.FEATURE_COLS].astype(float).mean().to_dict()
    return {c: 0.0 for c in cfg.FEATURE_COLS}


def _spatial_lag_for_year(raw_by_district: dict, districts: list):
    """CELL 3/4 spatial lag: neighbour-mean of each raw FEATURE_COLS value
    using ADJACENCY, falling back to the district's own value if it has no
    in-graph neighbours with data that year — identical fallback to
    training's engineer_features (never invents a value beyond that)."""
    out = {}
    for dist in districts:
        nbs = g.ADJACENCY.get(dist, [])
        valid = [n for n in nbs if n in raw_by_district]
        if valid:
            vals = {c: float(np.mean([raw_by_district[n][c] for n in valid])) for c in cfg.FEATURE_COLS}
        elif dist in raw_by_district:
            vals = dict(raw_by_district[dist])
        else:
            vals = {c: np.nan for c in cfg.FEATURE_COLS}
        out[dist] = vals
    return out


def build_window_years(target_year: int, n_years: int = None):
    """Trailing window of up to n_years (default N_YEARS=11, matching
    training) ending at target_year, clipped to the years actually
    present in the training data (YEAR_MIN..YEAR_MAX). Only
    target_year == YEAR_MAX reproduces training's exact 11-year window;
    earlier target years necessarily use a shorter window since there is
    no data before YEAR_MIN."""
    n_years = n_years or cfg.N_YEARS
    start = max(cfg.YEAR_MIN, target_year - n_years + 1)
    return list(range(start, target_year + 1))


def build_engineered_tensor(historical_df: pd.DataFrame, crop: str, target_district: str,
                             target_year: int, user_raw_features: dict):
    """
    Builds the (N_DIST, seq_years, N_FEATURES) tensor for one crop, ready
    to be scaled and fed to the ST-GNN / Transformer — reproducing CELL
    4's feature formulas and CELL 5's tensor layout, restricted to the
    requested crop and a trailing year window, with the target district's
    target-year raw environmental values replaced by the user's inputs.

    Returns (X_raw, years_window) where X_raw has shape
    (N_DIST, len(years_window), N_FEATURES), districts ordered exactly as
    config.DISTRICTS (== the graph's DIST_IDX order).
    """
    districts = cfg.DISTRICTS
    years_window = build_window_years(target_year)
    crop_rows = historical_df[historical_df['Crop'] == crop]

    seq = []  # (seq_years, N_DIST, N_FEATURES)
    for year in years_window:
        year_rows = crop_rows[crop_rows['Year'] == year]

        raw_by_district = {}
        for dist in districts:
            if dist == target_district and year == target_year:
                raw_by_district[dist] = dict(user_raw_features)
            else:
                raw_by_district[dist] = _raw_row_for(historical_df, crop, dist, year, year_rows)

        sp_lag_by_district = _spatial_lag_for_year(raw_by_district, districts)

        year_norm = (year - cfg.YEAR_MIN) / (cfg.YEAR_MAX - cfg.YEAR_MIN)
        crop_enc_val = cfg.CROP_ENC[crop]

        year_vecs = []
        for dist in districts:
            raw = raw_by_district[dist]
            sp = sp_lag_by_district[dist]
            temp = _yield_lag_features(historical_df, crop, dist, year)

            moisture_comp = (raw[F_ROOTZONE] + raw[F_SURFACE]) / 2
            temp_rain_idx = raw[F_TEMP] * raw[F_RAIN] / 1000
            soil_water_idx = (raw[F_SM7] + raw[F_SM28]) / 2
            humidity_rain = raw[F_HUM] * raw[F_RAIN] / 10000
            area_log = np.log1p(raw[F_AREA])
            temp_sq = raw[F_TEMP] ** 2
            rain_log = np.log1p(raw[F_RAIN])

            feat = {}
            feat.update({c: raw[c] for c in cfg.FEATURE_COLS})
            feat.update({f'{c}_sp_lag': sp[c] for c in cfg.FEATURE_COLS})
            feat.update(temp)
            feat['crop_enc'] = crop_enc_val
            feat['year_norm'] = year_norm
            feat['moisture_comp'] = moisture_comp
            feat['temp_rain_idx'] = temp_rain_idx
            feat['soil_water_idx'] = soil_water_idx
            feat['humidity_rain'] = humidity_rain
            feat['area_log'] = area_log
            feat['temp_sq'] = temp_sq
            feat['rain_log'] = rain_log

            year_vecs.append([feat[name] for name in cfg.ALL_FEATURES])

        seq.append(year_vecs)

    X = np.array(seq, dtype=np.float32).transpose(1, 0, 2)  # -> (N_DIST, seq_years, N_FEATURES)
    return X, years_window


def default_raw_inputs(historical_df: pd.DataFrame, crop: str, district: str):
    """Sensible starting values for the environmental-input form: the
    (crop, district) historical mean for each raw feature, falling back
    to the crop-wide mean if that district has no history for this crop.
    Purely a UI convenience — never used silently in place of what the
    user actually enters."""
    sub = historical_df[(historical_df['Crop'] == crop) & (historical_df['District'] == district)]
    if len(sub) == 0:
        sub = historical_df[historical_df['Crop'] == crop]
    means = sub[cfg.FEATURE_COLS].astype(float).mean()
    return {c: float(means[c]) for c in cfg.FEATURE_COLS}
