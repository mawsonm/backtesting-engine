"""
strategies/sma_crossover.py
----------------------------
Simple Moving Average crossover strategy.
Long when fast SMA > slow SMA, exit when it crosses back.
"""

from __future__ import annotations

from typing import Optional

from backtest.data.feed import Bar
from backtest.strategy.base import Direction, Signal, Strategy


class SMACrossover(Strategy):
    """
    Enter long when the fast SMA crosses above the slow SMA.
    Exit when the fast SMA crosses back below.

    Parameters
    ----------
    fast : int
        Period of the fast moving average (default 20).
    slow : int
        Period of the slow moving average (default 50).
    size : float
        Fraction of available capital to deploy per trade (default 0.95).
    """

    def __init__(self, fast: int = 20, slow: int = 50, size: float = 0.95):
        super().__init__(name=f"SMA({fast},{slow})")
        self.fast = fast
        self.slow = slow
        self.size = size
        self._prev_fast: Optional[float] = None
        self._prev_slow: Optional[float] = None
        self._in_position: bool = False

    def on_bar(self, bar: Bar, history) -> Optional[Signal]:
        if len(history) < self.slow:
            return None

        close = history["close"]
        fast_ma = close.iloc[-self.fast:].mean()
        slow_ma = close.iloc[-self.slow:].mean()

        signal = None

        if self._prev_fast is not None and self._prev_slow is not None:
            crossed_above = self._prev_fast <= self._prev_slow and fast_ma > slow_ma
            crossed_below = self._prev_fast >= self._prev_slow and fast_ma < slow_ma

            if crossed_above and not self._in_position:
                signal = Signal(
                    symbol=bar.symbol,
                    direction=Direction.LONG,
                    size=self.size,
                    reason="sma_crossover_up",
                )
                self._in_position = True

            elif crossed_below and self._in_position:
                signal = Signal(
                    symbol=bar.symbol,
                    direction=Direction.SHORT,
                    size=1.0,
                    reason="sma_crossover_down",
                )
                self._in_position = False

        self._prev_fast = fast_ma
        self._prev_slow = slow_ma
        return signal
