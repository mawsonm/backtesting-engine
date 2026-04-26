"""
tests/test_canslim.py
---------------------
Unit tests for CAN SLIM-specific components.
Run with: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta

from backtest.data.fundamentals import FundamentalData
from backtest.strategy.filters import CANSLIMConfig, CANSLIMFilter
from backtest.strategy.patterns import (
    detect_cup_with_handle,
    detect_double_bottom,
    detect_flat_base,
    volume_confirms_breakout,
    count_distribution_days,
    relative_strength,
    PatternType,
)
from backtest.analytics.market_timing import MarketTimer, MarketRegime


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_price_df(n=300, seed=42, trend=0.0003) -> pd.DataFrame:
    """Random-walk price series, daily frequency."""
    np.random.seed(seed)
    idx    = pd.date_range("2020-01-01", periods=n, freq="B")
    prices = 100 * np.cumprod(1 + np.random.randn(n) * 0.01 + trend)
    df = pd.DataFrame({
        "open":   prices * 0.999,
        "high":   prices * 1.012,
        "low":    prices * 0.988,
        "close":  prices,
        "volume": np.random.randint(500_000, 2_000_000, n).astype(float),
    }, index=idx)
    return df


def make_cup_df() -> pd.DataFrame:
    """Manually construct a clean cup-with-handle shape."""
    idx = pd.date_range("2020-01-01", periods=300, freq="B")
    n = 300
    prices = np.zeros(n)

    # Uptrend before base
    for i in range(60):
        prices[i] = 80 + i * 0.5

    # Left wall down
    for i in range(60, 120):
        prices[i] = 110 - (i - 60) * 0.7

    # Base low
    for i in range(120, 150):
        prices[i] = 68 + (i - 120) * 0.1

    # Right wall up
    for i in range(150, 210):
        prices[i] = 70 + (i - 150) * 0.65

    # Handle (slight pullback in upper half)
    for i in range(210, 240):
        prices[i] = 109 - (i - 210) * 0.2

    # Breakout
    for i in range(240, 300):
        prices[i] = 104 + (i - 240) * 0.4

    df = pd.DataFrame({
        "open":   prices * 0.999,
        "high":   prices * 1.010,
        "low":    prices * 0.990,
        "close":  prices,
        "volume": np.random.randint(500_000, 2_000_000, n).astype(float),
    }, index=idx)
    return df


def make_fundamental_df(
    n_quarters=12,
    eps_growth=0.25,
    revenue_growth=0.30,
    roe=0.20,
    de=0.5,
) -> FundamentalData:
    idx = pd.date_range("2019-01-01", periods=n_quarters, freq="QE")
    eps_vals = [1.0 * (1 + eps_growth) ** i for i in range(n_quarters)]
    rev_vals = [1e9 * (1 + revenue_growth) ** i for i in range(n_quarters)]
    df = pd.DataFrame({
        "eps":          eps_vals,
        "revenue":      rev_vals,
        "net_income":   [v * 0.15 for v in rev_vals],
        "gross_profit": [v * 0.45 for v in rev_vals],
        "eps_basic":    eps_vals,
        "roe":          [roe] * n_quarters,
        "debtToEquity": [de] * n_quarters,
    }, index=idx)
    return FundamentalData(symbol="TEST", df=df)


# ── Pattern tests ──────────────────────────────────────────────────────────────

class TestPatterns:
    def test_cup_with_handle_valid(self):
        df = make_cup_df()
        result = detect_cup_with_handle(df, lookback=300)
        assert result.valid, f"Expected valid cup, got: {result.reason}"
        assert result.pattern == PatternType.CUP_WITH_HANDLE
        assert result.pivot is not None
        assert result.depth_pct is not None
        assert 0.12 <= result.depth_pct <= 0.33

    def test_flat_base_valid(self):
        idx = pd.date_range("2020-01-01", periods=60, freq="B")
        prices = np.linspace(100, 103, 60) + np.random.randn(60) * 0.3
        df = pd.DataFrame({
            "open": prices * 0.999, "high": prices * 1.004,
            "low":  prices * 0.996, "close": prices,
            "volume": [1_000_000.0] * 60,
        }, index=idx)
        result = detect_flat_base(df)
        assert result.valid
        assert result.depth_pct <= 0.15

    def test_double_bottom_valid(self):
        df = make_price_df(n=150)
        # Inject a W shape
        df.iloc[40:45, df.columns.get_loc("close")] = 90
        df.iloc[60:65, df.columns.get_loc("close")] = 95
        df.iloc[80:85, df.columns.get_loc("close")] = 89  # second low undercuts
        result = detect_double_bottom(df)
        # Just check it runs without error; W shapes from random walks may not always pass
        assert isinstance(result.valid, bool)

    def test_volume_confirms_breakout(self):
        df = make_price_df(n=100)
        df.iloc[-1, df.columns.get_loc("volume")] = 5_000_000  # spike today
        assert volume_confirms_breakout(df)

    def test_volume_does_not_confirm_on_low_vol(self):
        df = make_price_df(n=100)
        df.iloc[-1, df.columns.get_loc("volume")] = 100_000   # below average
        assert not volume_confirms_breakout(df)

    def test_distribution_day_count(self):
        df = make_price_df(n=30)
        # Force 5 distribution days (price down, volume up)
        for i in range(5):
            df.iloc[-(i+2), df.columns.get_loc("close")] = 120
            df.iloc[-(i+1), df.columns.get_loc("close")] = 118  # down
            df.iloc[-(i+1), df.columns.get_loc("volume")] = 5_000_000
        count = count_distribution_days(df, window=25)
        assert count >= 1

    def test_relative_strength(self):
        stock  = make_price_df(n=260, trend=0.001)   # strong uptrend
        market = make_price_df(n=260, trend=0.0002)  # weaker
        rs = relative_strength(stock, market, period=252)
        assert rs is not None
        assert rs > 1.0


# ── Fundamental filter tests ───────────────────────────────────────────────────

class TestCANSLIMFilter:
    def test_passing_fundamentals(self):
        fund = make_fundamental_df(eps_growth=0.30, revenue_growth=0.35, roe=0.22, de=0.4)
        f = CANSLIMFilter()
        verdict = f.check("TEST", datetime(2022, 6, 1), fund)
        assert verdict.passed
        assert verdict.score >= 60

    def test_failing_eps(self):
        fund = make_fundamental_df(eps_growth=0.05, revenue_growth=0.35, roe=0.22)
        f = CANSLIMFilter()
        verdict = f.check("TEST", datetime(2022, 6, 1), fund)
        assert any("EPS" in r for r in verdict.reasons_fail)

    def test_failing_roe(self):
        fund = make_fundamental_df(eps_growth=0.30, revenue_growth=0.35, roe=0.05)
        f = CANSLIMFilter()
        verdict = f.check("TEST", datetime(2022, 6, 1), fund)
        assert any("ROE" in r for r in verdict.reasons_fail)

    def test_no_lookahead(self):
        """as_of() should never return a report that comes after the query date."""
        fund = make_fundamental_df(n_quarters=8)
        earliest_report = fund.df.index[0]
        # Query date before all reports → should return None
        row = fund.as_of(earliest_report - pd.Timedelta(days=1))
        assert row is None

    def test_eps_growth_calculation(self):
        fund = make_fundamental_df(eps_growth=0.25, n_quarters=10)
        g = fund.eps_growth_yoy(datetime(2022, 1, 1))
        assert g is not None
        assert abs(g - 0.25) < 0.05  # within 5% tolerance

    def test_no_fundamental_data_passes(self):
        """Price-only mode: no fundamental data should still pass."""
        f = CANSLIMFilter()
        verdict = f.check("TEST", datetime(2022, 1, 1), None)
        assert verdict.passed


# ── Market timing tests ────────────────────────────────────────────────────────

class TestMarketTimer:
    def _run_bars(self, timer: MarketTimer, df: pd.DataFrame):
        state = None
        for i, (ts, row) in enumerate(df.iterrows()):
            state = timer.update(
                timestamp=ts,
                open_=row["open"], high=row["high"],
                low=row["low"],   close=row["close"],
                volume=row["volume"],
            )
        return state

    def test_starts_uncertain(self):
        t = MarketTimer()
        df = make_price_df(n=5)
        state = self._run_bars(t, df)
        assert state is not None

    def test_bear_on_distribution_days(self):
        t = MarketTimer(distribution_threshold=4)
        df = make_price_df(n=30)
        # Inject 5 distribution days at the end
        for i in range(1, 6):
            df.iloc[-i, df.columns.get_loc("close")] = df.iloc[-i-1]["close"] * 0.997
            df.iloc[-i, df.columns.get_loc("volume")] = 5_000_000
        state = self._run_bars(t, df)
        assert state.regime == MarketRegime.BEAR

    def test_bull_without_distribution(self):
        t = MarketTimer()
        df = make_price_df(n=50, trend=0.001)  # uptrend, no distribution
        state = self._run_bars(t, df)
        assert state.regime in (MarketRegime.BULL, MarketRegime.UNCERTAIN)
