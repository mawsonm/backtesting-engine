"""
backtest/strategy/base.py
-------------------------
Base strategy class and Signal / Order dataclasses.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from backtest.data.feed import Bar


class Direction(Enum):
    LONG = auto()
    SHORT = auto()
    FLAT = auto()


@dataclass
class Signal:
    """
    Emitted by a strategy after processing a bar.
    size: fraction of available capital (0.0 – 1.0), or number of shares if use_shares=True.
    """
    symbol: str
    direction: Direction
    size: float = 1.0          # fraction of capital or number of shares
    use_shares: bool = False   # if True, size is treated as number of shares
    stop_loss: Optional[float] = None    # absolute price level
    take_profit: Optional[float] = None  # absolute price level
    reason: str = ""


class Strategy(ABC):
    """
    Override on_bar() to emit signals.
    History of prices is passed in as a pandas DataFrame (everything up to the current bar).
    """

    def __init__(self, name: str = ""):
        self.name = name or self.__class__.__name__

    @abstractmethod
    def on_bar(self, bar: Bar, history) -> Optional[Signal]:
        """
        Called once per bar. Return a Signal or None.
        history: pd.DataFrame of all bars seen so far (current bar NOT included).
        """
        ...

    def on_start(self) -> None:
        """Called once before the first bar."""
        pass

    def on_end(self) -> None:
        """Called once after the last bar."""
        pass
