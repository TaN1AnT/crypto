import numpy as np

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))

def mape(y_true, y_pred):
    eps = 1e-8
    denom = np.where(np.abs(y_true)<eps, eps, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom))) * 100.0
