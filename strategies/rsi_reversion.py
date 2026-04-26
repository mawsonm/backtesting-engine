"""
strategies/rsi_reversion.py
----------------------------
RSI mean-reversion strategy.
Buy when RSI < oversold threshold; sell when RSI > overbought threshold.
Optionally requires price to be above its long-term MA to avoid catching falling knives.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from backtest.data.feed import Bar
from backtest.strategy.base import Direction, Signal, Strategy


def _compute_rsi(closes, period: int = 14) -> float:
    """Compute RSI from a pandas Series of close prices."""
    if len(closes) < period + 1:
        return 50.0
    delta = closes.diff().dropna()
    gains = delta.clip(lower=0).iloc[-period:]
    losses = (-delta.clip(upper=0)).iloc[-period:]
    avg_gain = gains.mean()
    avg_loss = losses.mean()
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


class RSIReversion(Strategy):
    """
    Enter long when RSI drops below `oversold`.
    Exit when RSI rises above `overbought`.
    Optional trend filter: only enter if close > SMA(trend_filter).

    Parameters
    ----------
    period : int   RSI lookback (default 14).
    oversold : float   Buy threshold (default 30).
    overbought : float  Sell threshold (default 65).
    trend_filter : int  SMA period for trend filter. 0 = disabled.
    size : float   Fraction of capital per trade.
    """

    def __init__(
        self,
        period: int = 14,
        oversold: float = 30,
        overbought: float = 65,
        trend_filter: int = 200,
        size: float = 0.95,
    ):
        super().__init__(name=f"RSI({period},{oversold}/{overbought})")
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
        self.trend_filter = trend_filter
        self.size = size
        self._in_position = False

    def on_bar(self, bar: Bar, history) -> Optional[Signal]:
        min_bars = max(self.period + 1, self.trend_filter if self.trend_filter else 0)
        if len(history) < min_bars:
            return None

        close = history["close"]
        rsi = _compute_rsi(close, self.period)

        # Trend filter
        if self.trend_filter and len(close) >= self.trend_filter:
            trend_ma = close.iloc[-self.trend_filter:].mean()
            trend_ok = bar.close > trend_ma
        else:
            trend_ok = True

        if rsi < self.oversold and not self._in_position and trend_ok:
            self._in_position = True
            return Signal(
                symbol=bar.symbol,
                direction=Direction.LONG,
                size=self.size,
                reason=f"rsi_oversold({rsi:.1f})",
            )

        if rsi > self.overbought and self._in_position:
            self._in_position = False
            return Signal(
                symbol=bar.symbol,
                direction=Direction.SHORT,
                size=1.0,
                reason=f"rsi_overbought({rsi:.1f})",
            )

        return None
