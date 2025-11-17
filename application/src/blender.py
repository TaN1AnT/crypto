import numpy as np
from sklearn.linear_model import RidgeCV
from joblib import dump, load

def fit_blender(P_lgbm, P_lstm, y_true, out_path):
    X = np.hstack([P_lgbm, P_lstm])
    model = RidgeCV(alphas=[0.1,1.0,10.0]).fit(X, y_true)
    dump({"model": model, "H": y_true.shape[1]}, out_path)
    return model

def predict_blender(bundle_path, P_lgbm, P_lstm):
    b = load(bundle_path)
    X = np.hstack([P_lgbm, P_lstm])
    return b["model"].predict(X)
