import pandas as pd, numpy as np
import pandas_ta as ta

CURATED_FEATURES_PER_SYMBOL = [
    # returns & momentum
    "logret_1","logret_5","logret_15","RSI14","EMA10","EMA30","EMA120",
    "MACD_line","MACD_signal","MACD_hist","BB_percent_b",
    # volatility
    "realized_vol_15","realized_vol_60","ATR14",
    # liquidity/flow
    "volume_z60","OBV","VWAP_basis",
    # derivatives (optional)
    "open_interest","d_open_interest","funding_rate","d_funding_rate","long_short_ratio","d_long_short_ratio",
]
GLOBAL_FEATURES = ["btc_logret_1","btc_logret_15","mkt_breadth_up_15","btc_dominance","fear_index"]


def compute_symbol_features(sym_df: pd.DataFrame) -> pd.DataFrame:
    s = sym_df.sort_values("ts").copy()
    # log returns
    s["logret_1"]  = np.log(s["close"]).diff(1)
    s["logret_5"]  = np.log(s["close"]).diff(5)
    s["logret_15"] = np.log(s["close"]).diff(15)
    # EMAs & RSI
    s["EMA10"]  = ta.ema(s["close"], length=10)
    s["EMA30"]  = ta.ema(s["close"], length=30)
    s["EMA120"] = ta.ema(s["close"], length=120)
    s["RSI14"]  = ta.rsi(s["close"], length=14)
    # MACD
    macd = ta.macd(s["close"])  # MACD_12_26_9, MACDs_12_26_9, MACDh_12_26_9
    s["MACD_line"], s["MACD_signal"], s["MACD_hist"] = macd.iloc[:,0], macd.iloc[:,1], macd.iloc[:,2]
    # Bollinger percent b with safe denom
    bb = ta.bbands(s["close"], length=20, std=2)
    denom = (bb["BBU_20_2.0"] - bb["BBL_20_2.0"]).replace(0, np.nan)
    s["BB_percent_b"] = (s["close"] - bb["BBL_20_2.0"]) / denom
    # Volatility
    s["realized_vol_15"] = s["logret_1"].rolling(15).std()
    s["realized_vol_60"] = s["logret_1"].rolling(60).std()
    s["ATR14"] = ta.atr(s["high"], s["low"], s["close"], length=14)
    # Liquidity/flow
    s["volume_z60"] = (s["volume"] - s["volume"].rolling(60).mean()) / s["volume"].rolling(60).std()
    s["OBV"] = ta.obv(s["close"], s["volume"])  # cumulative
    vwap = ta.vwap(s["high"], s["low"], s["close"], s["volume"])
    s["VWAP_basis"] = (s["close"] - vwap) / vwap.replace(0, np.nan)
    # Derivatives if present
    if "open_interest" in s:
        s["d_open_interest"] = s["open_interest"].diff(60)
    if "funding_rate" in s:
        s["d_funding_rate"] = s["funding_rate"].diff(60)
    if "long_short_ratio" in s:
        s["d_long_short_ratio"] = s["long_short_ratio"].diff(60)
    s = s.replace([np.inf, -np.inf], np.nan)
    return s


def add_features_all(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("symbol", group_keys=False).apply(compute_symbol_features)


def build_global_context(df_all: pd.DataFrame) -> pd.DataFrame:
    g = df_all.sort_values(["ts","symbol"]).copy()
    # BTC features broadcast to all symbols by ts
    btc = (
        g[g["symbol"]=="BTCUSDT"][["ts","logret_1","logret_15"]]
        .rename(columns={"logret_1":"btc_logret_1","logret_15":"btc_logret_15"})
    )
    # Market breadth per ts
    breadth = g.pivot(index="ts", columns="symbol", values="logret_15").gt(0).mean(axis=1).rename("mkt_breadth_up_15").reset_index()
    ctx = g[["ts","symbol"]].merge(btc, on="ts", how="left").merge(breadth, on="ts", how="left")
    # Optional market columns: average per ts to avoid duplication across symbols before merge
    for col in ["btc_dominance","fear_index"]:
        if col in g.columns:
            m = g.groupby("ts")[col].mean().reset_index()
            ctx = ctx.merge(m, on="ts", how="left")
    return ctx


def assemble_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = add_features_all(df)
    ctx = build_global_context(df)
    feat_cols = CURATED_FEATURES_PER_SYMBOL + [c for c in GLOBAL_FEATURES if c in ctx.columns]
    merged = df.merge(ctx, on=["ts","symbol"], how="left")
    cols = ["ts","symbol"] + [c for c in feat_cols if c in merged.columns]
    return merged[cols]


def make_wide_symbol(df_feat: pd.DataFrame, symbol: str) -> pd.DataFrame:
    s = df_feat[df_feat["symbol"]==symbol].drop(columns=["symbol"]).set_index("ts").sort_index()
    return s
