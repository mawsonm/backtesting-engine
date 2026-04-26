"""
tests/test_core.py
------------------
Unit tests for core engine components.
Run with: pytest tests/ -v
"""

import pandas as pd
import pytest
from datetime import datetime, timedelta

from backtest.data.feed import Bar, DataFeed
from backtest.execution.broker import BrokerConfig, SimulatedBroker
from backtest.portfolio.manager import Portfolio, PortfolioConfig
from backtest.strategy.base import Direction, Signal


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_bar(close=100.0, open_=100.0, high=105.0, low=95.0, volume=1_000_000, symbol="TEST", day=0):
    return Bar(
        timestamp=datetime(2020, 1, 1) + timedelta(days=day),
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        symbol=symbol,
    )


def make_feed(n=100, symbol="TEST") -> DataFeed:
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    import numpy as np
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(n) * 0.5)
    df = pd.DataFrame({
        "open":   prices * 0.999,
        "high":   prices * 1.01,
        "low":    prices * 0.99,
        "close":  prices,
        "volume": [1_000_000] * n,
    }, index=idx)
    return DataFeed(symbol=symbol, df=df)


# ── DataFeed tests ─────────────────────────────────────────────────────────────

class TestDataFeed:
    def test_iteration(self):
        feed = make_feed(10)
        bars = list(feed)
        assert len(bars) == 10
        assert all(isinstance(b, Bar) for b in bars)

    def test_no_lookahead(self):
        feed = make_feed(20)
        for i, bar in enumerate(feed):
            hist = feed.history()
            assert len(hist) == i  # history never includes current bar

    def test_history_n(self):
        feed = make_feed(50)
        bars = list(feed)
        hist = feed.history(n=10)
        assert len(hist) == 10


# ── Broker tests ───────────────────────────────────────────────────────────────

class TestBroker:
    def test_long_fill(self):
        broker = SimulatedBroker(BrokerConfig(slippage_pct=0.001, commission_pct=0.001))
        signal = Signal(symbol="TEST", direction=Direction.LONG, size=0.5)
        bar = make_bar(open_=100.0, volume=10_000_000)
        fill = broker.execute(signal, bar, cash=10_000)
        assert fill is not None
        assert fill.direction == Direction.LONG
        assert fill.fill_price > 100.0  # slippage applied
        assert fill.commission > 0

    def test_no_fill_insufficient_cash(self):
        broker = SimulatedBroker(BrokerConfig())
        signal = Signal(symbol="TEST", direction=Direction.LONG, size=1.0)
        bar = make_bar(open_=100.0, volume=100_000_000)
        fill = broker.execute(signal, bar, cash=0.50)  # not enough for 1 share + commission
        assert fill is None

    def test_volume_cap(self):
        broker = SimulatedBroker(BrokerConfig(max_volume_pct=0.01))
        signal = Signal(symbol="TEST", direction=Direction.LONG, size=1.0)
        bar = make_bar(open_=1.0, volume=1000)  # tiny volume
        fill = broker.execute(signal, bar, cash=1_000_000)
        assert fill.shares <= 1000 * 0.01 + 1e-9  # capped at 1% of volume


# ── Portfolio tests ────────────────────────────────────────────────────────────

class TestPortfolio:
    def test_initial_state(self):
        cfg = PortfolioConfig(initial_cash=50_000)
        p = Portfolio(cfg)
        assert p.cash == 50_000
        assert len(p.positions) == 0

    def test_apply_fill_long(self):
        from backtest.execution.broker import Fill
        p = Portfolio(PortfolioConfig(initial_cash=10_000))
        fill = Fill(symbol="TEST", direction=Direction.LONG, shares=10,
                    fill_price=100, commission=1.0, timestamp=datetime(2020, 1, 1))
        p.apply_fill(fill)
        assert p.positions["TEST"].shares == 10
        assert p.cash == pytest.approx(10_000 - 10 * 100 - 1.0)

    def test_apply_fill_round_trip(self):
        from backtest.execution.broker import Fill
        p = Portfolio(PortfolioConfig(initial_cash=10_000))
        buy = Fill(symbol="X", direction=Direction.LONG, shares=10,
                   fill_price=100, commission=1.0, timestamp=datetime(2020, 1, 1))
        sell = Fill(symbol="X", direction=Direction.SHORT, shares=10,
                    fill_price=120, commission=1.0, timestamp=datetime(2020, 2, 1))
        p.apply_fill(buy)
        p.apply_fill(sell)
        assert p.positions["X"].shares == pytest.approx(0, abs=1e-6)
        assert len(p.trades) == 1
        assert p.trades[0]["pnl"] == pytest.approx(10 * (120 - 100) - 1.0)

    def test_drawdown_halt(self):
        p = Portfolio(PortfolioConfig(initial_cash=10_000, max_drawdown_pct=0.20))
        p._peak_equity = 10_000
        p.equity_curve.append({"timestamp": datetime(2020, 1, 1), "equity": 7_900})  # 21% dd
        assert p.is_halted()

    def test_stop_loss_trigger(self):
        p = Portfolio(PortfolioConfig(initial_cash=10_000))
        from backtest.execution.broker import Fill
        buy = Fill(symbol="TEST", direction=Direction.LONG, shares=10,
                   fill_price=100, commission=0, timestamp=datetime(2020, 1, 1))
        p.apply_fill(buy)
        p.positions["TEST"].stop_loss = 90.0
        bar = make_bar(low=85.0, symbol="TEST")  # low dips below stop
        sig = p.check_stops(bar)
        assert sig is not None
        assert sig.direction == Direction.SHORT
