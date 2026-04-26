"""
strategies/canslim.py
---------------------
Full CAN SLIM strategy implementation combining:
  - Chart pattern detection (cup w/ handle, double bottom, flat base)
  - Volume confirmation at breakout
  - Relative strength filter (RS ≥ threshold)
  - Distribution day market filter (no buying in a bear market)
  - Fundamental filter (EPS growth, revenue growth, ROE, D/E)
  - Hard 7–8% stop loss (no exceptions)
  - 20% profit target (with 8-week hold rule for rockets)
  - Pyramiding: buy more no more than 5% above initial entry

Usage:
    from backtest.data.feed import DataFeed
    from backtest.data.fundamentals import FMPLoader
    from backtest.analytics.market_timing import MarketTimer
    from strategies.canslim import CANSLIMStrategy

    loader = FMPLoader(api_key="YOUR_FMP_KEY")
    fundamentals = loader.load("AAPL", start="2018-01-01")

    market_feed = DataFeed.from_yahoo("SPY", start="2018-01-01")
    market_history = market_feed.df.copy()

    strategy = CANSLIMStrategy(
        fundamentals=fundamentals,
        market_history=market_history,
    )
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from backtest.analytics.market_timing import MarketTimer, MarketRegime
from backtest.data.feed import Bar
from backtest.data.fundamentals import FundamentalData
from backtest.strategy.base import Direction, Signal, Strategy
from backtest.strategy.filters import CANSLIMConfig, CANSLIMFilter
from backtest.strategy.patterns import (
    PatternType,
    detect_cup_with_handle,
    detect_double_bottom,
    detect_flat_base,
    relative_strength,
    volume_confirms_breakout,
)


class CANSLIMStrategy(Strategy):
    """
    CAN SLIM strategy for a single equity.

    Parameters
    ----------
    fundamentals : FundamentalData | None
        Loaded from FMPLoader. Pass None to run in price-only mode (no fundamental filter).
    market_df : pd.DataFrame | None
        Full OHLCV history of a market index (e.g. SPY). Used to pre-warm the MarketTimer
        and for relative strength calculations. Column names must be lowercase.
    stop_loss_pct : float
        Hard stop loss. CAN SLIM mandates 7–8%. Default 0.08.
    profit_target_pct : float
        Sell at this gain. CAN SLIM target is 20%. Default 0.20.
    rocket_hold_days : int
        If stock gains 20% in < this many days, hold for 8 weeks instead. Default 15.
    rs_min : float
        Minimum relative strength ratio vs market (>1.0 = outperforming). Default 1.0.
    size : float
        Fraction of available capital per initial entry. Default 0.95.
    verbose : bool
        Print pattern/filter decisions to console. Default False.
    """

    def __init__(
        self,
        fundamentals: Optional[FundamentalData] = None,
        market_history: Optional[pd.DataFrame] = None,  # kept for backwards compat
        market_df: Optional[pd.DataFrame] = None,
        stop_loss_pct: float = 0.08,
        profit_target_pct: float = 0.20,
        rocket_hold_days: int = 15,
        rs_min: float = 1.0,
        max_dist_days: int = 4,  # kept for backwards compat (now inside MarketTimer)
        canslim_config: Optional[CANSLIMConfig] = None,
        size: float = 0.95,
        verbose: bool = False,
    ):
        super().__init__(name="CAN SLIM")
        self.fundamentals      = fundamentals
        # Accept market_df or legacy market_history kwarg
        self._market_df        = market_df if market_df is not None else market_history
        self.stop_loss_pct     = stop_loss_pct
        self.profit_target_pct = profit_target_pct
        self.rocket_hold_days  = rocket_hold_days
        self.rs_min            = rs_min
        self.size              = size
        self.verbose           = verbose

        self._filter           = CANSLIMFilter(canslim_config)
        self._timer            = MarketTimer()
        self._in_position      = False
        self._entry_price: Optional[float] = None
        self._entry_bar: int   = 0
        self._bar_count: int   = 0
        self._hold_until_bar: Optional[int] = None
        self._last_market_ts: Optional[pd.Timestamp] = None  # high-water mark for timer feeds

        # NOTE: we deliberately do NOT pre-warm the timer with the entire
        # market_df here. Doing so would (a) leak future data (lookahead
        # bias) and (b) leave the regime frozen at the final bar's state
        # for the whole backtest, since we never advanced the timer
        # afterwards. Instead, the timer is advanced one bar at a time
        # inside on_bar() using the matching index session.

    def _advance_timer_to(self, ts: pd.Timestamp) -> None:
        """
        Feed the MarketTimer every market index bar between the last one
        we showed it and `ts` (inclusive). Called once per equity bar so
        the regime evolves as the backtest progresses, with no lookahead.
        """
        if self._market_df is None or self._market_df.empty:
            return

        # Slice the next chunk of market history and feed it through.
        if self._last_market_ts is None:
            window = self._market_df.loc[:ts]
        else:
            window = self._market_df.loc[
                (self._market_df.index > self._last_market_ts)
                & (self._market_df.index <= ts)
            ]

        if window.empty:
            return

        for mts, row in window.iterrows():
            self._timer.update(
                timestamp=mts,
                open_=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row.get("volume", 0)),
            )
        self._last_market_ts = window.index[-1]

    def on_bar(self, bar: Bar, history) -> Optional[Signal]:
        self._bar_count += 1

        # Advance the regime detector with all market index bars at or
        # before the current equity bar. This is what fixes the
        # "consistently bear" symptom: previously the timer was only
        # warmed once in __init__ and then never updated again.
        self._advance_timer_to(bar.timestamp)

        if len(history) < 60:
            return None

        # ── If in position: check exits ───────────────────────────────────
        if self._in_position and self._entry_price is not None:
            return self._check_exits(bar, history)

        # ── Not in position: check entry conditions ───────────────────────

        # 1. Market regime: no buying in a bear market
        if self._timer.is_bear:
            if self.verbose:
                print(f"  [{bar.timestamp.date()}] Bear market — no buy")
            return None

        # 2. Relative strength
        if self._market_df is not None:
            rs = relative_strength(history, self._market_df)
            if rs is not None and rs < self.rs_min:
                if self.verbose:
                    print(f"  [{bar.timestamp.date()}] RS {rs:.2f} < {self.rs_min} — skip")
                return None

        # 3. Fundamental filter (C, A, S legs)
        verdict = self._filter.check(bar.symbol, bar.timestamp, self.fundamentals)
        if not verdict.passed:
            if self.verbose:
                print(f"  [{bar.timestamp.date()}] Fundamental filter FAIL (score={verdict.score})")
                for r in verdict.reasons_fail:
                    print(f"    ✗ {r}")
            return None

        # 4. Chart pattern detection
        pattern = self._detect_pattern(history)
        if not pattern.valid or pattern.pivot is None:
            return None

        # 5. Breakout: current bar must close above pivot on high volume
        if bar.close <= pattern.pivot:
            return None

        if not volume_confirms_breakout(history):
            if self.verbose:
                print(f"  [{bar.timestamp.date()}] Breakout on weak volume — skip")
            return None

        # ── All checks passed → enter ──────────────────────────────────────
        if self.verbose:
            print(f"\n  [{bar.timestamp.date()}] BUY {bar.symbol} @ {bar.close:.2f}")
            print(f"    Pattern : {pattern.reason}")
            print(f"    Pivot   : {pattern.pivot:.2f}")
            print(f"    Score   : {verdict.score}/100")

        self._in_position   = True
        self._entry_price   = bar.close
        self._entry_bar     = self._bar_count
        self._hold_until_bar = None

        stop  = round(bar.close * (1 - self.stop_loss_pct), 2)
        tp    = round(bar.close * (1 + self.profit_target_pct), 2)

        return Signal(
            symbol=bar.symbol,
            direction=Direction.LONG,
            size=self.size,
            stop_loss=stop,
            take_profit=tp,
            reason=f"canslim_{pattern.pattern.name.lower()}",
        )

    def _check_exits(self, bar: Bar, history) -> Optional[Signal]:
        assert self._entry_price is not None
        gain = (bar.close - self._entry_price) / self._entry_price
        bars_held = self._bar_count - self._entry_bar

        # ── Rocket rule: if +20% in < rocket_hold_days, hold 8 weeks ─────
        if gain >= self.profit_target_pct and bars_held <= self.rocket_hold_days:
            if self._hold_until_bar is None:
                self._hold_until_bar = self._entry_bar + 56  # 8 weeks ≈ 56 trading days
                if self.verbose:
                    print(f"  [{bar.timestamp.date()}] Rocket rule activated — hold 8 weeks")

        if self._hold_until_bar and self._bar_count < self._hold_until_bar:
            # Still in rocket hold — only exit on hard stop
            if bar.close <= self._entry_price * (1 - self.stop_loss_pct):
                return self._exit(bar, "stop_loss_during_rocket_hold")
            return None

        # ── Normal exits ──────────────────────────────────────────────────

        # Hard stop loss (7–8%)
        if gain <= -self.stop_loss_pct:
            return self._exit(bar, f"stop_loss({gain:.1%})")

        # Profit target (20%)
        if gain >= self.profit_target_pct:
            return self._exit(bar, f"profit_target({gain:.1%})")

        # Late-stage pattern failure: stock breaks below 10-week MA
        if len(history) >= 50:
            ma50 = history["close"].iloc[-50:].mean()
            if bar.close < ma50 and bars_held > 10:
                return self._exit(bar, f"below_10wk_ma({bar.close:.2f}<{ma50:.2f})")

        return None

    def _exit(self, bar: Bar, reason: str) -> Signal:
        if self.verbose:
            gain = (bar.close - (self._entry_price or bar.close)) / (self._entry_price or bar.close)
            print(f"  [{bar.timestamp.date()}] SELL {bar.symbol} @ {bar.close:.2f} | {reason} | gain={gain:.1%}")
        self._in_position   = False
        self._entry_price   = None
        self._hold_until_bar = None
        return Signal(
            symbol=bar.symbol,
            direction=Direction.SHORT,
            size=1.0,
            reason=reason,
        )

    def _detect_pattern(self, history):
        """Try each pattern in priority order."""
        cup = detect_cup_with_handle(history)
        if cup.valid:
            return cup

        db = detect_double_bottom(history)
        if db.valid:
            return db

        flat = detect_flat_base(history)
        if flat.valid:
            return flat

        from backtest.strategy.patterns import PatternResult
        return PatternResult(
            pattern=PatternType.NONE,
            pivot=None, base_low=None, base_high=None,
            depth_pct=None, weeks=None, valid=False,
        )
