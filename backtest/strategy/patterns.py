"""
backtest/strategy/patterns.py
------------------------------
Chart pattern detection for CAN SLIM bases.

Implements:
  - Cup with handle
  - Double bottom
  - Flat base
  - Breakout confirmation (volume spike)
  - Relative strength calculation

All detection uses only past price/volume data passed in as a DataFrame.
No lookahead. Patterns return a PatternResult with the pivot/buy point.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import numpy as np
import pandas as pd


class PatternType(Enum):
    CUP_WITH_HANDLE  = auto()
    DOUBLE_BOTTOM    = auto()
    FLAT_BASE        = auto()
    NONE             = auto()


@dataclass
class PatternResult:
    pattern:      PatternType
    pivot:        Optional[float]    # buy point (pivot/breakout price)
    base_low:     Optional[float]
    base_high:    Optional[float]
    depth_pct:    Optional[float]    # cup/base depth as % of high
    weeks:        Optional[int]      # base duration in weeks
    valid:        bool
    reason:       str = ""


def _to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample daily OHLCV to weekly bars."""
    return df.resample("W").agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }).dropna()


def detect_cup_with_handle(history: pd.DataFrame, lookback: int = 200) -> PatternResult:
    """
    Detect a cup-with-handle pattern in the recent `lookback` bars.

    CAN SLIM rules enforced:
      - Base: 7–65 weeks
      - Depth: 12–33% from peak to trough
      - Handle: forms in upper half of base, drops 8–12%
      - Handle duration: ≥ 2 weeks
      - Volume dry-up near handle low
    """
    null = PatternResult(PatternType.NONE, None, None, None, None, None, False)

    if len(history) < 60:
        return null

    df = history.iloc[-lookback:].copy()
    weekly = _to_weekly(df)

    if len(weekly) < 7:
        return null

    # Find the base: scan for a high, followed by a decline and recovery
    highs = weekly["high"]
    lows  = weekly["low"]

    left_peak_idx = highs.iloc[:-4].idxmax()
    left_peak     = highs[left_peak_idx]
    after_peak    = weekly[weekly.index > left_peak_idx]

    if len(after_peak) < 6:
        return null

    base_low_idx = after_peak["low"].idxmin()
    base_low     = after_peak["low"][base_low_idx]
    depth_pct    = (left_peak - base_low) / left_peak

    if not (0.12 <= depth_pct <= 0.33):
        return PatternResult(
            PatternType.NONE, None, left_peak, base_low, depth_pct, None, False,
            reason=f"Depth {depth_pct:.1%} outside 12–33% range",
        )

    # Right side recovery: close must get back to within 5% of left peak
    after_low = after_peak[after_peak.index > base_low_idx]
    if after_low.empty:
        return null

    recovery_high = after_low["high"].max()
    if recovery_high < left_peak * 0.95:
        return PatternResult(
            PatternType.NONE, None, left_peak, base_low, depth_pct, None, False,
            reason="Right side recovery incomplete (< 95% of left peak)",
        )

    # Base duration
    n_weeks = len(weekly[weekly.index >= left_peak_idx])
    if not (7 <= n_weeks <= 65):
        return PatternResult(
            PatternType.NONE, None, left_peak, base_low, depth_pct, n_weeks, False,
            reason=f"Base duration {n_weeks}w outside 7–65w range",
        )

    # Handle detection: last 2–6 weeks of the base
    handle_bars = after_low.iloc[-6:]
    if len(handle_bars) < 2:
        return PatternResult(
            PatternType.CUP_WITH_HANDLE, left_peak, left_peak, base_low,
            depth_pct, n_weeks, False,
            reason="Handle too short (< 2 weeks)",
        )

    handle_high  = handle_bars["high"].max()
    handle_low   = handle_bars["low"].min()
    handle_depth = (handle_high - handle_low) / handle_high

    if not (0.08 <= handle_depth <= 0.15):
        return PatternResult(
            PatternType.CUP_WITH_HANDLE, handle_high, left_peak, base_low,
            depth_pct, n_weeks, False,
            reason=f"Handle depth {handle_depth:.1%} outside 8–15%",
        )

    # Handle must be in upper half of base
    base_midpoint = (left_peak + base_low) / 2
    if handle_low < base_midpoint:
        return PatternResult(
            PatternType.CUP_WITH_HANDLE, handle_high, left_peak, base_low,
            depth_pct, n_weeks, False,
            reason="Handle forms in lower half of base",
        )

    # Volume dry-up in handle: avg volume in handle < avg volume in base
    handle_vol_avg = handle_bars["volume"].mean()
    cup_vol_avg    = weekly["volume"].mean()
    vol_dryup      = handle_vol_avg < cup_vol_avg * 0.8

    pivot = handle_high  # buy above the handle high

    return PatternResult(
        pattern=PatternType.CUP_WITH_HANDLE,
        pivot=round(pivot, 2),
        base_high=left_peak,
        base_low=base_low,
        depth_pct=depth_pct,
        weeks=n_weeks,
        valid=True,
        reason=f"Cup w/ handle | depth={depth_pct:.1%} | {n_weeks}w | vol_dryup={vol_dryup}",
    )


def detect_double_bottom(history: pd.DataFrame, lookback: int = 120) -> PatternResult:
    """
    Detect a double-bottom (W-pattern) where the second trough
    slightly undercuts the first.
    """
    null = PatternResult(PatternType.NONE, None, None, None, None, None, False)
    if len(history) < 30:
        return null

    df = history.iloc[-lookback:].copy()
    weekly = _to_weekly(df)

    if len(weekly) < 7:
        return null

    closes = weekly["close"].values
    n = len(closes)

    # Find two troughs
    first_low_i  = int(np.argmin(closes[:n // 2]))
    second_low_i = int(np.argmin(closes[n // 2:])) + n // 2

    first_low  = closes[first_low_i]
    second_low = closes[second_low_i]

    # Second trough should slightly undercut first (by 0-5%)
    if not (first_low * 0.95 <= second_low <= first_low * 1.02):
        return PatternResult(
            PatternType.NONE, None, None, None, None, None, False,
            reason=f"Second low {second_low:.2f} doesn't undercut first {first_low:.2f}",
        )

    # Middle peak (the middle of the W) is the buy point
    mid_peak_i = int(np.argmax(closes[first_low_i:second_low_i])) + first_low_i
    mid_peak   = closes[mid_peak_i]
    pivot      = mid_peak  # buy at middle-peak breakout

    depth_pct = (mid_peak - min(first_low, second_low)) / mid_peak
    n_weeks   = second_low_i - first_low_i

    return PatternResult(
        pattern=PatternType.DOUBLE_BOTTOM,
        pivot=round(pivot, 2),
        base_high=mid_peak,
        base_low=min(first_low, second_low),
        depth_pct=depth_pct,
        weeks=n_weeks,
        valid=True,
        reason=f"Double bottom | pivot={pivot:.2f} | {n_weeks}w",
    )


def detect_flat_base(history: pd.DataFrame, lookback: int = 60) -> PatternResult:
    """
    Flat base: tight price range for ≥ 5 weeks, not correcting more than 10–15%.
    Typically forms after a prior advance of ≥ 20%.
    """
    null = PatternResult(PatternType.NONE, None, None, None, None, None, False)
    if len(history) < 30:
        return null

    df = history.iloc[-lookback:].copy()
    weekly = _to_weekly(df)

    if len(weekly) < 5:
        return null

    base_high = weekly["high"].max()
    base_low  = weekly["low"].min()
    depth_pct = (base_high - base_low) / base_high

    if depth_pct > 0.15:
        return PatternResult(
            PatternType.NONE, None, base_high, base_low, depth_pct, len(weekly), False,
            reason=f"Flat base too deep: {depth_pct:.1%} (max 15%)",
        )

    if len(weekly) < 5:
        return PatternResult(
            PatternType.NONE, None, base_high, base_low, depth_pct, len(weekly), False,
            reason=f"Flat base too short: {len(weekly)}w (min 5w)",
        )

    pivot = base_high

    return PatternResult(
        pattern=PatternType.FLAT_BASE,
        pivot=round(pivot, 2),
        base_high=base_high,
        base_low=base_low,
        depth_pct=depth_pct,
        weeks=len(weekly),
        valid=True,
        reason=f"Flat base | depth={depth_pct:.1%} | {len(weekly)}w | pivot={pivot:.2f}",
    )


def volume_confirms_breakout(
    history: pd.DataFrame,
    lookback_avg: int = 50,
    min_multiplier: float = 1.4,
) -> bool:
    """
    Returns True if today's volume is ≥ 1.4× the 50-day average — confirming breakout.
    """
    if len(history) < lookback_avg + 1:
        return False
    avg_vol     = history["volume"].iloc[-(lookback_avg + 1):-1].mean()
    today_vol   = history["volume"].iloc[-1]
    return today_vol >= avg_vol * min_multiplier


def relative_strength(
    stock_history: pd.DataFrame,
    market_history: pd.DataFrame,
    period: int = 252,
) -> Optional[float]:
    """
    Calculate relative price strength of a stock vs the market
    over the last `period` bars (default ~12 months).
    Returns a 0–100 score (IBD-style) based on percentile would require
    a universe — here we return the raw ratio for threshold testing.

    CAN SLIM: look for RS ≥ 1.0 (outperforming), ideally ≥ 1.1+.
    """
    if len(stock_history) < period or len(market_history) < period:
        return None

    stock_return  = stock_history["close"].iloc[-1] / stock_history["close"].iloc[-period] - 1
    market_return = market_history["close"].iloc[-1] / market_history["close"].iloc[-period] - 1

    if market_return == -1:
        return None

    rs = (1 + stock_return) / (1 + market_return)
    return rs


def count_distribution_days(
    market_history: pd.DataFrame,
    window: int = 25,
) -> int:
    """
    Count distribution days in the last `window` bars.
    Distribution day: volume > previous day AND close change ≤ -0.2%.
    """
    if len(market_history) < 2:
        return 0

    df = market_history.iloc[-window:].copy()
    price_chg = df["close"].pct_change()
    vol_up    = df["volume"] > df["volume"].shift(1)
    dist_days = ((price_chg <= -0.002) & vol_up).sum()
    return int(dist_days)
