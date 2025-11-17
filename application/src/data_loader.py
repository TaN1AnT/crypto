import os, pandas as pd, sqlite3

def load_from_sqlite(db_path: str, table: str, symbols: list[str]) -> pd.DataFrame:
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"SQLite database not found at {db_path}")
    conn = sqlite3.connect(db_path)
    placeholders = ",".join(["?"] * len(symbols))
    q = f"SELECT * FROM {table} WHERE symbol IN ({placeholders}) ORDER BY symbol, ts"
    df = pd.read_sql_query(q, conn, params=symbols)
    conn.close()
    df['ts'] = pd.to_datetime(df['ts'], utc=True)
    return df

# CSV fallback (optional)
def load_from_csv(folder: str, symbols: list[str]) -> pd.DataFrame:
    import os
    dfs = []
    for s in symbols:
        path = os.path.join(folder, f"{s}.parquet")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        dfs.append(pd.read_parquet(path))
    df = pd.concat(dfs, ignore_index=True).sort_values(["symbol","ts"])
    df['ts'] = pd.to_datetime(df['ts'], utc=True)
    return df
