from pydantic import BaseModel, Field

class CandleIn(BaseModel):
    ts: str
    symbol: str = Field(..., min_length=3, max_length=20)
    open: float
    high: float
    low: float
    close: float
    volume: float
    open_interest: float | None = None
    funding_rate: float | None = None
    long_short_ratio: float | None = None
    fear_index: float | None = None
    btc_dominance: float | None = None
