import lightgbm as lgb
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from joblib import dump, load


def make_preprocessor(scaler: str = "standard"):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scaler == "standard":
        steps.append(("scaler", StandardScaler()))
    elif scaler == "robust":
        steps.append(("scaler", RobustScaler()))
    return Pipeline(steps)


def make_lgbm_pipeline(params: dict, scaler: str):
    pre = make_preprocessor(scaler)
    model = lgb.LGBMRegressor(**params)
    pipe = Pipeline([("prep", pre), ("model", model)])
    return pipe


def train_lgbm(X_tr, y_tr, X_val, y_val, params: dict, scaler: str, out_path: str):
    pipe = make_lgbm_pipeline(params, scaler)
    pipe.fit(X_tr, y_tr, model__eval_set=[(X_val, y_val)], model__eval_metric="rmse",
             model__callbacks=[lgb.early_stopping(params.get("early_stopping_rounds", 100))])
    dump({"pipe": pipe}, out_path)
    return pipe


def predict_lgbm(bundle_path: str, X):
    b = load(bundle_path)
    return b["pipe"].predict(X)
