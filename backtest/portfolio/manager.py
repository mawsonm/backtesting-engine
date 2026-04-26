"""
backtest/portfolio/manager.py
------------------------------
Tracks positions, cash, P&L, and enforces risk limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from backtest.data.feed import Bar
from backtest.execution.broker import Fill
from backtest.strategy.base import Direction, Signal


@dataclass
class Position:
    symbol: str
    shares: float = 0.0
    avg_cost: float = 0.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None

    @property
    def is_open(self) -> bool:
        return abs(self.shares) > 1e-9

    def market_value(self, price: float) -> float:
        return self.shares * price

    def unrealized_pnl(self, price: float) -> float:
        return self.shares * (price - self.avg_cost)


@dataclass
class PortfolioConfig:
    initial_cash: float = 100_000.0
    max_position_pct: float = 1.0        # 100% of cash in one position
    max_drawdown_pct: float = 0.25       # halt trading if drawdown > 25%
    risk_per_trade_pct: float = 1.0      # unused; reserved for position sizing


class Portfolio:
    def __init__(self, config: Optional[PortfolioConfig] = None):
        self.config = config or PortfolioConfig()
        self.cash: float = self.config.initial_cash
        self.positions: Dict[str, Position] = {}
        self.equity_curve: List[dict] = []
        self.trades: List[dict] = []
        self._peak_equity: float = self.config.initial_cash
        self._halted: bool = False

    # ------------------------------------------------------------------ #
    # Core operations
    # ------------------------------------------------------------------ #

    def apply_fill(self, fill: Fill) -> None:
        pos = self.positions.setdefault(fill.symbol, Position(symbol=fill.symbol))

        if fill.direction == Direction.LONG:
            cost = fill.shares * fill.fill_price + fill.commission
            self.cash -= cost
            # Update average cost
            total_shares = pos.shares + fill.shares
            if total_shares > 0:
                pos.avg_cost = (pos.shares * pos.avg_cost + fill.shares * fill.fill_price) / total_shares
            pos.shares = total_shares

        elif fill.direction == Direction.SHORT:
            # Full exit for now (long-only model)
            proceeds = fill.shares * fill.fill_price - fill.commission
            self.cash += proceeds
            realized_pnl = fill.shares * (fill.fill_price - pos.avg_cost) - fill.commission
            self.trades.append({
                "timestamp": fill.timestamp,
                "symbol": fill.symbol,
                "shares": fill.shares,
                "entry_price": pos.avg_cost,
                "exit_price": fill.fill_price,
                "pnl": realized_pnl,
                "commission": fill.commission,
            })
            pos.shares = max(0.0, pos.shares - fill.shares)
            if not pos.is_open:
                pos.avg_cost = 0.0

    def apply_exit(self, symbol: str, price: float, timestamp, commission: float = 0.0) -> None:
        """Force-close a position at a given price (stop/take-profit hit)."""
        pos = self.positions.get(symbol)
        if pos is None or not pos.is_open:
            return
        proceeds = pos.shares * price - commission
        realized_pnl = pos.shares * (price - pos.avg_cost) - commission
        self.cash += proceeds
        self.trades.append({
            "timestamp": timestamp,
            "symbol": symbol,
            "shares": pos.shares,
            "entry_price": pos.avg_cost,
            "exit_price": price,
            "pnl": realized_pnl,
            "commission": commission,
        })
        pos.shares = 0.0
        pos.avg_cost = 0.0

    # ------------------------------------------------------------------ #
    # Snapshot / risk
    # ------------------------------------------------------------------ #

    def snapshot(self, bar: Bar) -> float:
        """Record equity at end of bar. Returns current total equity."""
        pos = self.positions.get(bar.symbol)
        mv = pos.market_value(bar.close) if pos and pos.is_open else 0.0
        equity = self.cash + mv
        self.equity_curve.append({"timestamp": bar.timestamp, "equity": equity})
        self._peak_equity = max(self._peak_equity, equity)
        return equity

    def check_stops(self, bar: Bar) -> Optional[Signal]:
        """Return an exit signal if stop-loss or take-profit is triggered."""
        from backtest.strategy.base import Signal
        pos = self.positions.get(bar.symbol)
        if pos is None or not pos.is_open:
            return None
        if pos.stop_loss and bar.low <= pos.stop_loss:
            return Signal(symbol=bar.symbol, direction=Direction.SHORT, size=1.0, reason="stop_loss")
        if pos.take_profit and bar.high >= pos.take_profit:
            return Signal(symbol=bar.symbol, direction=Direction.SHORT, size=1.0, reason="take_profit")
        return None

    def is_halted(self) -> bool:
        if self._halted:
            return True
        if not self.equity_curve:
            return False
        equity = self.equity_curve[-1]["equity"]
        drawdown = (self._peak_equity - equity) / self._peak_equity
        if drawdown >= self.config.max_drawdown_pct:
            self._halted = True
            print(f"  [Portfolio] Trading halted — drawdown {drawdown:.1%} exceeded limit.")
        return self._halted

    # ------------------------------------------------------------------ #
    # Reporting helpers
    # ------------------------------------------------------------------ #

    def equity_series(self) -> pd.Series:
        if not self.equity_curve:
            return pd.Series(dtype=float)
        df = pd.DataFrame(self.equity_curve).set_index("timestamp")
        return df["equity"]

    def trades_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.trades) if self.trades else pd.DataFrame()
