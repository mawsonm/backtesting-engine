"""
backtest/strategy/filters.py
------------------------------
CANSLIMFilter: evaluates the fundamental legs of the CAN SLIM checklist
and returns a pass/fail verdict with reasons.

Designed to be called inside on_bar() before emitting a Signal:

    verdict = canslim_filter.check(bar.symbol, bar.timestamp, fundamentals)
    if not verdict.passed:
        return None  # don't buy
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from backtest.data.fundamentals import FundamentalData


@dataclass
class FilterVerdict:
    passed: bool
    score: int              # 0-100 composite score
    reasons_pass: List[str] = field(default_factory=list)
    reasons_fail: List[str] = field(default_factory=list)

    def __str__(self):
        status = "PASS" if self.passed else "FAIL"
        lines = [f"[{status}] Score={self.score}/100"]
        for r in self.reasons_pass:
            lines.append(f"  ✓ {r}")
        for r in self.reasons_fail:
            lines.append(f"  ✗ {r}")
        return "\n".join(lines)


@dataclass
class CANSLIMConfig:
    # ── C: Current Quarterly Earnings ─────────────────────────────────────
    min_eps_growth_yoy: float    = 0.20   # ≥ 20% YoY EPS growth
    min_revenue_growth_yoy: float = 0.25  # ≥ 25% YoY revenue growth
    require_eps_acceleration: bool = True  # no 2-quarter deceleration

    # ── A: Annual Earnings ────────────────────────────────────────────────
    min_roe: float               = 0.17   # ROE ≥ 17%

    # ── S: Supply and Demand ──────────────────────────────────────────────
    max_debt_to_equity: float    = 2.0    # Low corporate debt

    # ── Pass threshold ───────────────────────────────────────────────────
    min_score_to_pass: int       = 60     # out of 100


class CANSLIMFilter:
    """
    Evaluates the fundamental CAN SLIM criteria for a given stock and date.
    Each criterion contributes points to a composite score.
    """

    def __init__(self, config: Optional[CANSLIMConfig] = None):
        self.config = config or CANSLIMConfig()

    def check(
        self,
        symbol: str,
        date,
        fundamental: Optional[FundamentalData],
    ) -> FilterVerdict:
        """
        Run all fundamental checks. Returns a FilterVerdict.
        If no fundamental data is available, passes with a warning
        (lets price-only signals through — useful for testing).
        """
        if fundamental is None or fundamental.df.empty:
            return FilterVerdict(
                passed=True,
                score=50,
                reasons_pass=["No fundamental data — price-only mode"],
            )

        cfg = self.config
        score = 0
        max_score = 0
        passes = []
        fails = []

        # ── C1: EPS growth YoY ≥ 20% (30 pts) ──────────────────────────
        max_score += 30
        eps_g = fundamental.eps_growth_yoy(date)
        if eps_g is None:
            fails.append("EPS growth: insufficient data")
        elif eps_g >= cfg.min_eps_growth_yoy:
            score += 30
            passes.append(f"EPS growth YoY: {eps_g:.1%} ≥ {cfg.min_eps_growth_yoy:.0%} ✓")
        else:
            # Partial credit for positive growth
            if eps_g > 0:
                score += 10
            fails.append(f"EPS growth YoY: {eps_g:.1%} < {cfg.min_eps_growth_yoy:.0%}")

        # ── C2: Revenue growth YoY ≥ 25% (20 pts) ──────────────────────
        max_score += 20
        rev_g = fundamental.revenue_growth_yoy(date)
        if rev_g is None:
            fails.append("Revenue growth: insufficient data")
        elif rev_g >= cfg.min_revenue_growth_yoy:
            score += 20
            passes.append(f"Revenue growth YoY: {rev_g:.1%} ≥ {cfg.min_revenue_growth_yoy:.0%} ✓")
        else:
            if rev_g > 0:
                score += 5
            fails.append(f"Revenue growth YoY: {rev_g:.1%} < {cfg.min_revenue_growth_yoy:.0%}")

        # ── C3: EPS acceleration (no 2-quarter deceleration) (20 pts) ───
        if cfg.require_eps_acceleration:
            max_score += 20
            accel = fundamental.eps_acceleration(date)
            if accel is None:
                passes.append("EPS acceleration: insufficient data (skipped)")
                score += 10  # neutral
            elif accel >= 0:
                score += 20
                passes.append(f"EPS accelerating: Δ{accel:+.1%} ✓")
            else:
                fails.append(f"EPS decelerating: Δ{accel:+.1%} — red flag per CAN SLIM")

        # ── A: ROE ≥ 17% (20 pts) ────────────────────────────────────────
        max_score += 20
        roe = fundamental.roe(date)
        if roe is None:
            fails.append("ROE: insufficient data")
        elif roe >= cfg.min_roe:
            score += 20
            passes.append(f"ROE: {roe:.1%} ≥ {cfg.min_roe:.0%} ✓")
        else:
            if roe > 0:
                score += 5
            fails.append(f"ROE: {roe:.1%} < {cfg.min_roe:.0%}")

        # ── S: Debt/Equity (10 pts) ───────────────────────────────────────
        max_score += 10
        de = fundamental.debt_to_equity(date)
        if de is None:
            passes.append("D/E ratio: data unavailable (skipped)")
            score += 5  # neutral
        elif de <= cfg.max_debt_to_equity:
            score += 10
            passes.append(f"D/E ratio: {de:.2f} ≤ {cfg.max_debt_to_equity} ✓")
        else:
            fails.append(f"D/E ratio: {de:.2f} > {cfg.max_debt_to_equity} (high debt)")

        # Normalise to 100
        normalised = int(score / max_score * 100) if max_score > 0 else 50
        passed = normalised >= cfg.min_score_to_pass

        return FilterVerdict(
            passed=passed,
            score=normalised,
            reasons_pass=passes,
            reasons_fail=fails,
        )
