"""
strategies/bollinger_band.py
-----------------------------
Bollinger Band mean-reversion strategy.
Buy when price touches/crosses the lower band; sell at the middle band (or upper).
"""

from __future__ import annotations

from typing import Optional

from backtest.data.feed import Bar
from backtest.strategy.base import Direction, Signal, Strategy


class BollingerBand(Strategy):
    """
    Enter long when close < lower band (mean - k*std).
    Exit when close > middle band (mean) or upper band depending on exit_at_upper.

    Parameters
    ----------
    period : int    Lookback for mean and std (default 20).
    k : float       Number of standard deviations for bands (default 2.0).
    exit_at_upper : bool  If True, exit only at upper band; False = exit at mean.
    size : float    Fraction of capital.
    """

    def __init__(
        self,
        period: int = 20,
        k: float = 2.0,
        exit_at_upper: bool = False,
        size: float = 0.95,
    ):
        super().__init__(name=f"BB({period},{k}σ)")
        self.period = period
        self.k = k
        self.exit_at_upper = exit_at_upper
        self.size = size
        self._in_position = False

    def on_bar(self, bar: Bar, history) -> Optional[Signal]:
        if len(history) < self.period:
            return None

        close = history["close"].iloc[-self.period:]
        mean = close.mean()
        std = close.std()
        lower = mean - self.k * std
        upper = mean + self.k * std
        exit_level = upper if self.exit_at_upper else mean

        if bar.close < lower and not self._in_position:
            self._in_position = True
            return Signal(
                symbol=bar.symbol,
                direction=Direction.LONG,
                size=self.size,
                take_profit=exit_level,
                reason=f"bb_lower_touch({bar.close:.2f}<{lower:.2f})",
            )

        if bar.close > exit_level and self._in_position:
            self._in_position = False
            return Signal(
                symbol=bar.symbol,
                direction=Direction.SHORT,
                size=1.0,
                reason=f"bb_mean_revert({bar.close:.2f}>{exit_level:.2f})",
            )

        return None
