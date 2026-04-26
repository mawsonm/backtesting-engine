"""
strategies/momentum.py
-----------------------
Time-series momentum strategy.
Enter long when trailing return (lookback months) is positive and above a threshold.
Exit when momentum flips negative or a trailing stop is hit.
"""

from __future__ import annotations

from typing import Optional

from backtest.data.feed import Bar
from backtest.strategy.base import Direction, Signal, Strategy


class Momentum(Strategy):
    """
    Buy when the N-month trailing return > entry_threshold.
    Sell when trailing return < exit_threshold.
    Uses an ATR-based trailing stop for risk management.

    Parameters
    ----------
    lookback : int   Trading days to measure return (default 252 = ~12 months).
    skip : int       Recent days to skip (avoid short-term reversal, default 21).
    entry_threshold : float  Min return to enter (default 0.05 = 5%).
    exit_threshold : float   Return below which to exit (default 0.0).
    atr_period : int  ATR period for trailing stop (default 20). 0 = disabled.
    atr_mult : float  Multiplier for ATR stop (default 3.0).
    size : float      Fraction of capital.
    """

    def __init__(
        self,
        lookback: int = 252,
        skip: int = 21,
        entry_threshold: float = 0.05,
        exit_threshold: float = 0.0,
        atr_period: int = 20,
        atr_mult: float = 3.0,
        size: float = 0.95,
    ):
        super().__init__(name=f"Momentum({lookback}d)")
        self.lookback = lookback
        self.skip = skip
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.atr_period = atr_period
        self.atr_mult = atr_mult
        self.size = size
        self._in_position = False
        self._trailing_stop: Optional[float] = None

    def _atr(self, history) -> float:
        if self.atr_period == 0 or len(history) < self.atr_period:
            return 0.0
        h = history["high"].iloc[-self.atr_period:]
        l = history["low"].iloc[-self.atr_period:]
        c = history["close"].iloc[-self.atr_period - 1:-1]
        tr = (h - l).combine(abs(h - c.values), max).combine(abs(l - c.values), max)
        return tr.mean()

    def on_bar(self, bar: Bar, history) -> Optional[Signal]:
        total_needed = self.lookback + self.skip + 1
        if len(history) < total_needed:
            return None

        close = history["close"]
        # Return from `lookback` days ago to `skip` days ago
        past_close = close.iloc[-(self.lookback + self.skip)]
        recent_close = close.iloc[-self.skip]
        momentum_return = (recent_close / past_close) - 1

        # Update trailing stop
        if self._in_position:
            atr = self._atr(history)
            if atr > 0:
                new_stop = bar.close - self.atr_mult * atr
                self._trailing_stop = max(self._trailing_stop or 0, new_stop)

            # Check trailing stop or exit signal
            stop_hit = self._trailing_stop and bar.low < self._trailing_stop
            momentum_exit = momentum_return < self.exit_threshold

            if stop_hit or momentum_exit:
                self._in_position = False
                self._trailing_stop = None
                return Signal(
                    symbol=bar.symbol,
                    direction=Direction.SHORT,
                    size=1.0,
                    reason="momentum_exit" if momentum_exit else "trailing_stop",
                )
        else:
            if momentum_return > self.entry_threshold:
                self._in_position = True
                atr = self._atr(history)
                stop = (bar.close - self.atr_mult * atr) if atr > 0 else None
                self._trailing_stop = stop
                return Signal(
                    symbol=bar.symbol,
                    direction=Direction.LONG,
                    size=self.size,
                    stop_loss=stop,
                    reason=f"momentum({momentum_return:.1%})",
                )

        return None
