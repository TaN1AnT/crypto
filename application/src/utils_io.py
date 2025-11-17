import pandas as pd, os

def ensure_datetime(df, col="ts", tz="UTC"):
    df[col] = pd.to_datetime(df[col], utc=True)
    if tz and tz != "UTC":
        df[col] = df[col].dt.tz_convert(tz)
    return df

def save_parquet(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path, index=False)

def load_parquet(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)
