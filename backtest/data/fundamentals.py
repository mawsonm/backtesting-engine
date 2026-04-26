"""
backtest/data/fundamentals.py
------------------------------
Loads fundamental data from Financial Modeling Prep (FMP) free tier.
Sign up for a free API key at: https://financialmodelingprep.com/developer/docs

Free tier: 250 calls/day, ~5 years of history, 150+ endpoints.
All data is cached locally to avoid burning rate limits on repeated runs.

Usage:
    loader = FMPLoader(api_key="YOUR_KEY")
    fundamentals = loader.load(symbol="AAPL", start="2018-01-01")
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import requests


FMP_BASE = "https://financialmodelingprep.com/api/v3"
CACHE_DIR = Path(".fmp_cache")


class FMPLoader:
    """
    Fetches and caches fundamental data from FMP for a single symbol.
    Combines income statement, key metrics, and earnings history into
    a single DataFrame indexed by report date — ready to join with price bars.
    """

    def __init__(self, api_key: str, cache_days: int = 1):
        self.api_key = api_key
        self.cache_days = cache_days
        CACHE_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def load(self, symbol: str, start: Optional[str] = None) -> "FundamentalData":
        """
        Return a FundamentalData object for the given symbol.
        Data is fetched from FMP (or from cache) and aligned to quarterly periods.
        """
        symbol = symbol.upper()
        income    = self._fetch("income-statement",  symbol, period="quarter")
        metrics   = self._fetch("key-metrics",       symbol, period="quarter")
        earnings  = self._fetch("earnings-surprises", symbol)

        df = self._merge(income, metrics, earnings)

        if start:
            df = df[df.index >= pd.Timestamp(start)]

        return FundamentalData(symbol=symbol, df=df)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _fetch(self, endpoint: str, symbol: str, **params) -> list:
        cache_key = f"{symbol}_{endpoint}_{'_'.join(f'{k}{v}' for k,v in params.items())}"
        cache_file = CACHE_DIR / f"{cache_key}.json"

        # Return cached data if fresh
        if cache_file.exists():
            age = datetime.now() - datetime.fromtimestamp(cache_file.stat().st_mtime)
            if age < timedelta(days=self.cache_days):
                with open(cache_file) as f:
                    return json.load(f)

        url = f"{FMP_BASE}/{endpoint}/{symbol}"
        params["apikey"] = self.api_key
        params["limit"] = 40  # ~10 years of quarters

        try:
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "Error Message" in data:
                print(f"  [FMP] Warning: {data['Error Message']}")
                return []
        except requests.RequestException as e:
            print(f"  [FMP] Request failed for {endpoint}/{symbol}: {e}")
            return []

        # Cache result
        with open(cache_file, "w") as f:
            json.dump(data, f)

        time.sleep(0.3)  # be polite with free tier rate limits
        return data if isinstance(data, list) else []

    def _merge(self, income: list, metrics: list, earnings: list) -> pd.DataFrame:
        """Merge all three data sources into a single quarterly DataFrame."""
        frames = []

        if income:
            inc_df = pd.DataFrame(income)[["date", "eps", "revenue", "netIncome",
                                           "grossProfit", "epsdiluted"]].copy()
            inc_df["date"] = pd.to_datetime(inc_df["date"])
            inc_df = inc_df.set_index("date").sort_index()
            inc_df.columns = ["eps_basic", "revenue", "net_income", "gross_profit", "eps"]
            frames.append(inc_df)

        if metrics:
            met_df = pd.DataFrame(metrics)[["date", "roe", "debtToEquity",
                                             "revenuePerShare", "netIncomePerShare"]].copy()
            met_df["date"] = pd.to_datetime(met_df["date"])
            met_df = met_df.set_index("date").sort_index()
            frames.append(met_df)

        if earnings:
            ear_df = pd.DataFrame(earnings)[["date", "actualEarningResult",
                                              "estimatedEarning"]].copy()
            ear_df["date"] = pd.to_datetime(ear_df["date"])
            ear_df = ear_df.set_index("date").sort_index()
            ear_df.columns = ["eps_actual", "eps_estimate"]
            frames.append(ear_df)

        if not frames:
            return pd.DataFrame()

        result = frames[0]
        for frame in frames[1:]:
            result = result.join(frame, how="outer", rsuffix="_dup")

        # Drop any accidental duplicate columns
        result = result[[c for c in result.columns if not c.endswith("_dup")]]
        return result.sort_index()


class FundamentalData:
    """
    Holds quarterly fundamental data for one symbol.
    Use .as_of(date) to safely retrieve the most recent report
    available *before* a given date — preventing lookahead bias.
    """

    def __init__(self, symbol: str, df: pd.DataFrame):
        self.symbol = symbol
        self.df = df

    def as_of(self, date) -> Optional[pd.Series]:
        """
        Return the latest quarterly report available strictly before `date`.
        Returns None if no data is available yet.
        """
        if self.df.empty:
            return None
        past = self.df[self.df.index < pd.Timestamp(date)]
        if past.empty:
            return None
        return past.iloc[-1]

    def eps_growth_yoy(self, date) -> Optional[float]:
        """EPS growth vs same quarter 1 year ago (YoY)."""
        if self.df.empty or "eps" not in self.df.columns:
            return None
        past = self.df[self.df.index < pd.Timestamp(date)].dropna(subset=["eps"])
        if len(past) < 5:
            return None
        current_eps = past["eps"].iloc[-1]
        year_ago_eps = past["eps"].iloc[-5]
        if year_ago_eps == 0:
            return None
        return (current_eps - year_ago_eps) / abs(year_ago_eps)

    def revenue_growth_yoy(self, date) -> Optional[float]:
        """Revenue growth vs same quarter 1 year ago (YoY)."""
        if self.df.empty or "revenue" not in self.df.columns:
            return None
        past = self.df[self.df.index < pd.Timestamp(date)].dropna(subset=["revenue"])
        if len(past) < 5:
            return None
        current = past["revenue"].iloc[-1]
        year_ago = past["revenue"].iloc[-5]
        if year_ago == 0:
            return None
        return (current - year_ago) / abs(year_ago)

    def eps_acceleration(self, date) -> Optional[float]:
        """
        Change in YoY EPS growth rate between the last two quarters.
        Positive = accelerating, negative = decelerating (a red flag per CAN SLIM).
        """
        if self.df.empty or "eps" not in self.df.columns:
            return None
        past = self.df[self.df.index < pd.Timestamp(date)].dropna(subset=["eps"])
        if len(past) < 6:
            return None

        def _yoy(i):
            curr = past["eps"].iloc[i]
            prev = past["eps"].iloc[i - 4]
            if prev == 0:
                return None
            return (curr - prev) / abs(prev)

        g_now  = _yoy(-1)
        g_prev = _yoy(-2)
        if g_now is None or g_prev is None:
            return None
        return g_now - g_prev

    def roe(self, date) -> Optional[float]:
        """Most recent ROE before date."""
        row = self.as_of(date)
        if row is None or "roe" not in row or pd.isna(row["roe"]):
            return None
        return float(row["roe"])

    def debt_to_equity(self, date) -> Optional[float]:
        """Most recent D/E ratio before date."""
        row = self.as_of(date)
        if row is None or "debtToEquity" not in row or pd.isna(row["debtToEquity"]):
            return None
        return float(row["debtToEquity"])

    def __repr__(self):
        return f"FundamentalData({self.symbol}, {len(self.df)} quarters)"
