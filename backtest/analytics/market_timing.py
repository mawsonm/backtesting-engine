"""
backtest/analytics/market_timing.py
-------------------------------------
Market direction detection based on CAN SLIM rules:

  - Distribution day counting (vol up + index down >= 0.2%)
  - Follow-through day detection (index up >= 1.5% on higher volume,
    on day 4-7 of a rally attempt from a correction low)
  - Bull / bear regime classification with an intermediate
    "uptrend under pressure" warning state

Used by the CAN SLIM strategy to avoid buying breakouts in a bear market.

Notes on the IBD methodology this module follows:

  * A distribution day is a session where the index closes down by 0.2%
    or more on volume that is HIGHER than the prior session's volume.
  * Distribution days expire after `distribution_window` trading bars.
  * The market is in a confirmed uptrend until distribution days
    accumulate. Reaching `warning_threshold` puts the market under
    pressure (still bullish, but cautious). Reaching `bear_threshold`
    flips the regime to bear (no buying).
  * To exit bear, a follow-through day (FTD) must occur on day 4-7
    of a rally attempt counted FROM the correction low. A rally
    attempt is alive as long as the correction low is not undercut.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import pandas as pd


class MarketRegime(Enum):
    BULL      = auto()  # Confirmed uptrend - buy breakouts
    WARNING   = auto()  # Uptrend under pressure - still bullish but cautious
    BEAR      = auto()  # Market in correction - do not buy
    UNCERTAIN = auto()  # Not enough data yet


@dataclass
class MarketState:
    regime: MarketRegime
    distribution_days: int                # count in the rolling window
    rally_day: int                        # 0 = not in a rally attempt
    bars_since_low: int                   # bars elapsed since correction low (0 if not in bear)
    follow_through_confirmed: bool        # was the current bull leg confirmed by an FTD?
    correction_low: Optional[float] = None  # lowest close seen during the current bear cycle


class MarketTimer:
    """
    Tracks a market index feed bar-by-bar and classifies the regime.

    Parameters
    ----------
    bear_threshold : int
        Number of distribution days in the rolling window required to
        flip BULL/WARNING -> BEAR. IBD's modern rule of thumb is 5-6;
        default is 6 to avoid whipsawing on normal pullbacks.
    warning_threshold : int
        Number of distribution days that puts the market "under
        pressure" (still bullish, but cautious). Default 4.
    distribution_window : int
        Rolling lookback window in trading bars (not calendar days).
        IBD uses ~25 bars (5 weeks). Default 25.
    distribution_drop_pct : float
        Minimum same-day decline (as a positive fraction) to count a
        distribution day. Default 0.002 (0.2%).
    follow_through_pct : float
        Minimum single-day gain on bar 4-7 of a rally to confirm a
        follow-through day. IBD's modern threshold is ~1.5%, relaxed
        from the original 2%. Default 0.015.
    min_rally_day : int
        Earliest bar (from the correction low) on which an FTD can fire.
        Default 4.
    max_rally_day : int
        Latest bar (from the correction low) on which an FTD can fire.
        Default 12 - widened from the strict IBD 7 because real rallies
        often need a few extra sessions to put in their power day, and
        the strict 4-7 window misses many valid bottoms.
    require_above_average_volume : bool
        If True (default), a distribution day must also have volume
        ABOVE the rolling `volume_average_window`-bar average. The
        strict IBD definition only requires volume higher than the
        prior session, but in practice that gate is essentially a
        coin flip: ~half of all down-days qualify, and dist-day
        counts climb fast even in healthy uptrends. Requiring volume
        above average is what real IBD analysts do when judging
        whether a session is "real" distribution vs. noise.
    volume_average_window : int
        Lookback window in bars for the rolling average-volume gate.
        Default 50 (~10 weeks).
    expire_above_pct : float
        IBD's "5% rule": a distribution day is removed from the count
        when the index later closes >= (1 + expire_above_pct) above the
        dist day's close. Default 0.05. Without this rule the count
        only drops via the trailing window, which makes dist days
        accumulate faster than they should during slow grinds.
    rally_invalidate_pct : float
        Fallback bear -> bull rule. If a textbook FTD never fires but
        the index rallies this far above the correction low (default
        7%) AND distribution days have dropped below the warning
        threshold, flip back to BULL. Without this rule the regime
        gets stuck in BEAR forever in steady uptrends where the
        strict FTD criteria are statistically improbable.

    Backwards compatibility
    -----------------------
    `distribution_threshold` is accepted as an alias for `bear_threshold`
    so existing callers do not break.
    """

    def __init__(
        self,
        bear_threshold: int          = 6,
        warning_threshold: int       = 4,
        distribution_window: int     = 25,
        distribution_drop_pct: float = 0.002,
        follow_through_pct: float    = 0.015,
        min_rally_day: int           = 4,
        max_rally_day: int           = 12,
        require_above_average_volume: bool = True,
        volume_average_window: int   = 50,
        expire_above_pct: float      = 0.05,
        rally_invalidate_pct: float  = 0.07,
        # legacy alias - older code calls MarketTimer(distribution_threshold=4)
        distribution_threshold: Optional[int] = None,
    ):
        if distribution_threshold is not None:
            bear_threshold = distribution_threshold

        if warning_threshold > bear_threshold:
            warning_threshold = bear_threshold  # warning must be <= bear

        self.bear_threshold        = bear_threshold
        self.warning_threshold     = warning_threshold
        self.dist_window           = distribution_window
        self.distribution_drop_pct = distribution_drop_pct
        self.follow_through_pct    = follow_through_pct
        self.min_rally_day         = min_rally_day
        self.max_rally_day         = max_rally_day
        self.require_above_average_volume = require_above_average_volume
        self.volume_average_window = volume_average_window
        self.expire_above_pct      = expire_above_pct
        self.rally_invalidate_pct  = rally_invalidate_pct

        self._regime               = MarketRegime.UNCERTAIN
        # Each entry is (bar_index, close_on_that_bar) so we can prune
        # via the 5% rule as well as the trailing window.
        self._dist_bars: list[tuple[int, float]] = []
        self._bar_index: int       = 0

        # Rolling volume buffer (bounded to volume_average_window)
        self._volumes: list[float] = []

        # Bear-cycle state
        self._correction_low: Optional[float] = None
        self._low_bar_index: int   = 0    # bar index where current correction low was set
        self._rally_day: int       = 0    # number of up-closes since the low
        self._ftd_confirmed        = False

        self._prev_close: Optional[float]  = None
        self._prev_volume: Optional[float] = None

    # ------------------------------------------------------------------
    # Main update loop
    # ------------------------------------------------------------------
    def update(self, timestamp, open_: float, high: float, low: float,
               close: float, volume: float) -> MarketState:
        """Process one index bar and return the current market state."""
        self._bar_index += 1

        # 1. Distribution day check ---------------------------------------
        # Compute the rolling-average volume BEFORE appending the current
        # bar's volume, so today's value cannot bias its own gate.
        avg_volume = (sum(self._volumes) / len(self._volumes)
                      if self._volumes else None)

        if self._prev_close is not None and self._prev_volume is not None:
            price_change = (close - self._prev_close) / self._prev_close
            vol_up_vs_prev = volume > self._prev_volume
            vol_above_avg = (
                not self.require_above_average_volume
                or avg_volume is None
                or volume > avg_volume
            )
            if (price_change <= -self.distribution_drop_pct
                    and vol_up_vs_prev
                    and vol_above_avg):
                self._dist_bars.append((self._bar_index, close))

        # Prune distribution days that have aged out of the trailing
        # window OR that the index has since rallied >= expire_above_pct
        # above (IBD's "5% rule").
        cutoff_bar = self._bar_index - self.dist_window
        expire_level_factor = 1.0 + self.expire_above_pct
        self._dist_bars = [
            (bar, dclose) for (bar, dclose) in self._dist_bars
            if bar > cutoff_bar and close < dclose * expire_level_factor
        ]
        dist_count = len(self._dist_bars)

        # Update rolling volume buffer for the next bar
        self._volumes.append(volume)
        if len(self._volumes) > self.volume_average_window:
            self._volumes.pop(0)

        # 2. Regime transitions -------------------------------------------
        # On the very first bar, default to BULL (we cannot decide
        # anything yet, but BULL is the neutral default for the strategy).
        if self._regime == MarketRegime.UNCERTAIN:
            self._regime = MarketRegime.BULL

        # BULL/WARNING -> BEAR: enough distribution days
        if self._regime in (MarketRegime.BULL, MarketRegime.WARNING) \
                and dist_count >= self.bear_threshold:
            self._enter_bear(close)

        # BULL <-> WARNING: between warning_threshold and bear_threshold
        elif self._regime == MarketRegime.BULL \
                and dist_count >= self.warning_threshold:
            self._regime = MarketRegime.WARNING
        elif self._regime == MarketRegime.WARNING \
                and dist_count < self.warning_threshold:
            # Distribution days have aged out - back to a clean uptrend
            self._regime = MarketRegime.BULL

        # 3. Bear-state housekeeping --------------------------------------
        if self._regime == MarketRegime.BEAR:
            self._handle_bear_bar(close, volume, dist_count)
        else:
            # Out of bear - clear correction state
            self._correction_low = None
            self._rally_day = 0
            self._low_bar_index = 0

        bars_since_low = (self._bar_index - self._low_bar_index
                          if self._regime == MarketRegime.BEAR and self._low_bar_index > 0
                          else 0)

        self._prev_close  = close
        self._prev_volume = volume

        return MarketState(
            regime=self._regime,
            distribution_days=dist_count,
            rally_day=self._rally_day,
            bars_since_low=bars_since_low,
            follow_through_confirmed=self._ftd_confirmed,
            correction_low=self._correction_low,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _enter_bear(self, close: float) -> None:
        """Flip to BEAR. Seed the correction low with the current close;
        it will be lowered as soon as a lower close prints."""
        self._regime = MarketRegime.BEAR
        self._ftd_confirmed = False
        self._correction_low = close
        self._low_bar_index = self._bar_index
        self._rally_day = 0

    def _handle_bear_bar(self, close: float, volume: float,
                         dist_count: int) -> None:
        """
        Update correction-low and rally tracking on a bear-market bar.

        Per IBD rules:
          * A rally attempt is alive as long as the index does NOT close
            below the correction low. Down days WITHIN a rally attempt
            do not invalidate it; only undercutting the low does.
          * Day 1 of the rally is the day after the low. The FTD must
            occur on day 4-7 (we widen to 4-12 by default).

        Plus one non-IBD fallback: if the index rallies far above the
        correction low without ever putting in a textbook FTD AND the
        distribution day count has receded below the warning threshold,
        we flip back to BULL anyway. This avoids getting permanently
        stuck in BEAR during a slow grind upward.
        """
        # Undercut the correction low? Reset the rally and re-anchor.
        if self._correction_low is None or close < self._correction_low:
            self._correction_low = close
            self._low_bar_index = self._bar_index
            self._rally_day = 0
            return

        # Otherwise the rally attempt is alive. Count up-closes for
        # display/diagnostics, and check whether this bar qualifies as
        # a follow-through day.
        if self._prev_close is not None and close > self._prev_close:
            self._rally_day += 1

        # bars_since_low: 0 on the low bar itself, 1 the next session, etc.
        bars_since_low = self._bar_index - self._low_bar_index

        if self.min_rally_day <= bars_since_low <= self.max_rally_day \
                and self._prev_close is not None:
            day_gain = (close - self._prev_close) / self._prev_close
            vol_up = (self._prev_volume is None
                      or volume > self._prev_volume)
            if day_gain >= self.follow_through_pct and vol_up:
                self._confirm_follow_through()
                return

        # Fallback exit: rallied past invalidate threshold without an FTD.
        if (self._correction_low is not None
                and close >= self._correction_low * (1 + self.rally_invalidate_pct)
                and dist_count < self.warning_threshold):
            self._regime = MarketRegime.BULL
            # Note: NOT setting _ftd_confirmed here - this exit was via
            # the soft fallback, not a confirmed follow-through day.
            self._ftd_confirmed = False
            self._correction_low = None
            self._low_bar_index = 0
            self._rally_day = 0

    def _confirm_follow_through(self) -> None:
        """A follow-through day fired - flip back to a confirmed uptrend."""
        self._regime = MarketRegime.BULL
        self._ftd_confirmed = True
        self._correction_low = None
        self._low_bar_index = 0
        self._rally_day = 0
        # Clear distribution days: a confirmed FTD resets the count.
        self._dist_bars.clear()

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------
    @property
    def regime(self) -> MarketRegime:
        return self._regime

    @property
    def is_bull(self) -> bool:
        """True only when in a confirmed uptrend (excludes WARNING)."""
        return self._regime == MarketRegime.BULL

    @property
    def is_bear(self) -> bool:
        return self._regime == MarketRegime.BEAR

    @property
    def is_warning(self) -> bool:
        return self._regime == MarketRegime.WARNING

    @property
    def is_buyable(self) -> bool:
        """
        Whether new long entries are permitted. Buying is OK in a
        confirmed uptrend, allowed-but-cautious under pressure, and
        forbidden in a bear market.
        """
        return self._regime in (MarketRegime.BULL, MarketRegime.WARNING)
