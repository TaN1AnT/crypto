import shap
from joblib import load

def shap_top_features(model_path: str, X_row, feature_names, k=10):
    b = load(model_path)
    pipe = b["pipe"]
    model = pipe.named_steps["model"]
    X_row_tr = pipe.named_steps["prep"].transform(X_row)
    sv = shap.TreeExplainer(model).shap_values(X_row_tr)
    import numpy as np
    imp = list(zip(feature_names, np.abs(sv).mean(0)))
    imp.sort(key=lambda x: x[1], reverse=True)
    return imp[:k]
