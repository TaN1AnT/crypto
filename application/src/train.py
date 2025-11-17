import os, numpy as np, pandas as pd, mlflow
from joblib import dump
from sklearn.preprocessing import StandardScaler, RobustScaler
from .config import load_config
from .data_loader import load_from_sqlite, load_from_csv
from .feature_pipeline import assemble_training_frame, make_wide_symbol
from .labeler import make_symbol_targets
from .splitter import time_slices
from .lgbm_model import train_lgbm
from .lstm_model import train_lstm, predict_lstm
from .metrics import rmse, mae
from .logging_utils import get_logger

log = get_logger("train")


def to_sequences(X2d: np.ndarray, T: int) -> np.ndarray:
    out = []
    for i in range(T, len(X2d)):
        out.append(X2d[i - T : i, :])
    return np.stack(out) if out else np.empty((0, T, X2d.shape[1]))


# src/train.py (фрагмент)

def main(cfg_path: str = "config.yaml"):
    cfg = load_config(cfg_path)
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    syms = cfg["data"]["symbols"]
    horizons_cfg: dict = cfg["data"]["horizons"]
    h_names = list(horizons_cfg.keys())        # ["1m","10m","1h","4h"]

    # --- load data ---
    if cfg["data"]["source"] == "sqlite":
        db_path = os.getenv("SQLITE_PATH", cfg["data"].get("sqlite_path", "data/crypto.db"))
        raw = load_from_sqlite(db_path, cfg["data"]["table_candles"], syms)
    else:
        raw = load_from_csv(cfg["data"]["csv_folder"], syms)
    log.info(f"Loaded rows: {len(raw):,}")

    # --- features ---
    feat_all = assemble_training_frame(raw)

    os.makedirs("models", exist_ok=True)
    T = cfg["data"]["lookback_minutes"]

    for sym in syms:
        with mlflow.start_run(run_name=f"{sym}"):
            Xsym = make_wide_symbol(feat_all, sym)
            close = raw[raw["symbol"]==sym].set_index("ts").sort_index()["close"]
            Ysym = make_symbol_targets(close, horizons_cfg).reindex(Xsym.index)

            data = pd.concat([Xsym, Ysym], axis=1).dropna()
            if len(data) < (T + 1000):
                log.warning(f"{sym}: insufficient data after FE; skipping")
                continue

            X = data[Xsym.columns]
            Y = data[[c for c in data.columns if c.startswith("tgt_")]]

            idx = X.index
            tr, va, te = time_slices(idx, cfg["train"]["val_ratio"], cfg["train"]["test_ratio"])
            X_tr, X_va, X_te = X.iloc[tr], X.iloc[va], X.iloc[te]
            Y_tr, Y_va, Y_te = Y.iloc[tr], Y.iloc[va], Y.iloc[te]

            # --- LGBM per horizon ---
            for h in h_names:
                ytr_h = Y_tr[f"tgt_{h}"].values
                yva_h = Y_va[f"tgt_{h}"].values
                yte_h = Y_te[f"tgt_{h}"].values

                path = f"models/lgbm_{sym}_{h}.joblib"
                _ = train_lgbm(
                    X_tr.values,
                    y_tr=ytr_h,
                    X_val=X_va.values,
                    y_val=yva_h,
                    params=cfg["lgbm"],
                    scaler=cfg["train"]["scaler"],
                    out_path=path
                )
                from .lgbm_model import predict_lgbm
                pred = predict_lgbm(path, X_te.values)
                mlflow.log_metric(f"rmse_lgbm_{h}", rmse(yte_h, pred))
                mlflow.log_metric(f"mae_lgbm_{h}", mae(yte_h, pred))
                mlflow.log_artifact(path)

            # --- LSTM multi-horizon ---
            scaler = StandardScaler() if cfg["train"]["scaler"]=="standard" else RobustScaler()
            X_tr_s = scaler.fit_transform(X_tr.values)
            X_va_s = scaler.transform(X_va.values)
            X_te_s = scaler.transform(X_te.values)

            Xtr3 = to_sequences(X_tr_s, T)
            Xva3 = to_sequences(X_va_s, T)
            Xte3 = to_sequences(X_te_s, T)

            Ytr = Y_tr.values[T:, :]
            Yva = Y_va.values[T:, :]
            Yte = Y_te.values[T:, :]

            lstm_path = f"models/lstm_{sym}.pt"
            _ = train_lstm(Xtr3, Ytr, Xva3, Yva, cfg["lstm"], lstm_path)
            P = predict_lstm(lstm_path, Xte3)

            for i, h in enumerate(h_names):
                mlflow.log_metric(f"rmse_lstm_{h}", rmse(Yte[:, i], P[:, i]))
            mlflow.log_artifact(lstm_path)

            # контракт фіч
            dump({"columns": list(X.columns), "lookback": T, "scaler": scaler}, f"models/fe_{sym}.joblib")
            mlflow.log_artifact(f"models/fe_{sym}.joblib")

    log.info("Training completed.")


if __name__ == "__main__":
    main()
