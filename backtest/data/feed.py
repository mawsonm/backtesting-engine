"""
backtest/data/feed.py
---------------------
Data feed: loads OHLCV data and emits bars one at a time, preventing lookahead bias.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterator, Optional

import pandas as pd
import yfinance as yf


@dataclass
class Bar:
    """A single OHLCV bar."""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    symbol: str

    @property
    def typical_price(self) -> float:
        return (self.high + self.low + self.close) / 3


@dataclass
class DataFeed:
    """
    Wraps a DataFrame and emits bars sequentially.
    Never exposes future data — the engine sees only the current bar
    and everything before it.
    """
    symbol: str
    df: pd.DataFrame = field(repr=False)
    _index: int = field(default=0, init=False, repr=False)

    @classmethod
    def from_yahoo(
        cls,
        symbol: str,
        start: str,
        end: Optional[str] = None,
        interval: str = "1d",
    ) -> "DataFeed":
        print(f"  Downloading {symbol} from Yahoo Finance...")
        df = yf.download(symbol, start=start, end=end, interval=interval, progress=False, auto_adjust=True)
        if df.empty:
            raise ValueError(f"No data returned for {symbol!r}. Check the ticker and date range.")
        df.index = pd.to_datetime(df.index)
        # Flatten MultiIndex columns if present (yfinance v0.2+)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        return cls(symbol=symbol, df=df)

    @classmethod
    def from_csv(cls, symbol: str, path: str) -> "DataFeed":
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.columns = [c.lower() for c in df.columns]
        return cls(symbol=symbol, df=df)

    def __iter__(self) -> Iterator[Bar]:
        self._index = 0
        return self

    def __next__(self) -> Bar:
        if self._index >= len(self.df):
            raise StopIteration
        row = self.df.iloc[self._index]
        bar = Bar(
            timestamp=self.df.index[self._index].to_pydatetime(),
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=float(row.get("volume", 0)),
            symbol=self.symbol,
        )
        self._index += 1
        return bar

    def __len__(self) -> int:
        return len(self.df)

    def history(self, n: Optional[int] = None) -> pd.DataFrame:
        """Return all bars seen so far (up to but not including current index)."""
        end = self._index
        if n is not None:
            start = max(0, end - n)
        else:
            start = 0
        return self.df.iloc[start:end]
