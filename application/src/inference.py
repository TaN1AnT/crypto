# src/inference.py

import numpy as np, pandas as pd
from joblib import load
from .feature_pipeline import assemble_training_frame, make_wide_symbol
from .lstm_model import predict_lstm
from .lgbm_model import predict_lgbm
from .config import load_config

CFG = load_config()
H_DEFAULT = list(CFG["data"]["horizons"].keys())   # ["1m","10m","1h","4h"]

def prepare_symbol_latest(df_hist: pd.DataFrame, symbol: str):
    feat_all = assemble_training_frame(df_hist)
    Xsym = make_wide_symbol(feat_all, symbol)

    state = load(f"models/fe_{symbol}.joblib")
    cols, T, scaler = state["columns"], state["lookback"], state["scaler"]

    X2d = Xsym[cols].fillna(method="ffill").tail(T+1).values
    Xs = scaler.transform(X2d)
    X3d = np.expand_dims(Xs[-T:], 0)
    last_row = X2d[-1:].copy()
    return X3d, last_row

def predict_symbol(df_hist: pd.DataFrame, symbol: str, horizons=None):
    if horizons is None:
        horizons = H_DEFAULT
    X3d, last_row = prepare_symbol_latest(df_hist, symbol)
    out = {}

    # LSTM
    P_lstm = predict_lstm(f"models/lstm_{symbol}.pt", X3d)[0]
    for i, h in enumerate(horizons):
        out[f"lstm_{h}"] = float(P_lstm[i])

    # LGBM
    for h in horizons:
        pred = predict_lgbm(f"models/lgbm_{symbol}_{h}.joblib", last_row)
        out[f"lgbm_{h}"] = float(pred[0])

    # Blend
    for h in horizons:
        out[f"blend_{h}"] = 0.5*out[f"lstm_{h}"] + 0.5*out[f"lgbm_{h}"]

    return out
