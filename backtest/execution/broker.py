"""
backtest/execution/broker.py
----------------------------
Simulated broker: fills orders at next-bar open with slippage and commission.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from backtest.data.feed import Bar
from backtest.strategy.base import Direction, Signal


@dataclass
class Fill:
    """Record of an executed trade."""
    symbol: str
    direction: Direction
    shares: float
    fill_price: float
    commission: float
    timestamp: object  # datetime


@dataclass
class BrokerConfig:
    commission_pct: float = 0.001        # 0.1% per trade
    slippage_pct: float = 0.0005         # 0.05% market impact
    min_commission: float = 1.0          # $1 minimum
    max_volume_pct: float = 0.05         # can fill at most 5% of bar volume


class SimulatedBroker:
    def __init__(self, config: Optional[BrokerConfig] = None):
        self.config = config or BrokerConfig()

    def execute(self, signal: Signal, bar: Bar, cash: float) -> Optional[Fill]:
        """
        Execute a signal against the next bar's open price.
        Returns a Fill or None if the order cannot be filled.
        """
        cfg = self.config

        # Fill price = open with slippage
        if signal.direction == Direction.LONG:
            fill_price = bar.open * (1 + cfg.slippage_pct)
        elif signal.direction == Direction.SHORT:
            fill_price = bar.open * (1 - cfg.slippage_pct)
        else:
            return None  # FLAT / exit handled by portfolio

        # Calculate shares
        if signal.use_shares:
            shares = signal.size
        else:
            capital_to_use = cash * signal.size
            shares = capital_to_use / fill_price

        # Volume check
        if bar.volume > 0:
            max_shares = bar.volume * cfg.max_volume_pct
            shares = min(shares, max_shares)

        if shares <= 0:
            return None

        commission = max(shares * fill_price * cfg.commission_pct, cfg.min_commission)

        # Check we have enough cash
        total_cost = shares * fill_price + commission
        if signal.direction == Direction.LONG and total_cost > cash:
            shares = (cash - commission) / fill_price
            if shares <= 0:
                return None
            commission = max(shares * fill_price * cfg.commission_pct, cfg.min_commission)

        return Fill(
            symbol=signal.symbol,
            direction=signal.direction,
            shares=round(shares, 6),
            fill_price=round(fill_price, 4),
            commission=round(commission, 4),
            timestamp=bar.timestamp,
        )
