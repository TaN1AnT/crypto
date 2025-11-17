import pandas as pd, numpy as np

def make_symbol_targets(close_series: pd.Series, horizons: dict[str,int]) -> pd.DataFrame:
    out = {}
    logp = np.log(close_series)
    for name, H in horizons.items():
        out[f"tgt_{name}"] = logp.shift(-H) - logp
    return pd.DataFrame(out, index=close_series.index)
