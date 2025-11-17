# src/serve.py
from fastapi import FastAPI, Query
import pandas as pd
from typing import Optional, List
from .inference import predict_symbol, H_DEFAULT
from .validation import CandleIn

app = FastAPI(title="Forecast-Agent (Curated+SQLite)", version="0.3.0")

@app.post("/predict")
def predict(
    candles: list[CandleIn],
    symbol: str = Query(..., min_length=3),
    horizons: Optional[List[str]] = Query(default=None)
):
    df = pd.DataFrame([c.model_dump() for c in candles])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)

    hz = horizons if horizons is not None and len(horizons) > 0 else H_DEFAULT
    result = predict_symbol(df, symbol, hz)
    return {"ok": True, "symbol": symbol, "horizons": hz, "pred": result}

@app.get("/health")
def health():
    return {"ok": True}
