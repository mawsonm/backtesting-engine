"""
backtest/analytics/metrics.py
------------------------------
Compute performance metrics and generate a tearsheet.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def compute_metrics(equity: pd.Series, trades_df: pd.DataFrame, risk_free_rate: float = 0.05) -> dict:
    """Return a dictionary of standard performance metrics."""
    if equity.empty or len(equity) < 2:
        return {}

    returns = equity.pct_change().dropna()

    # Basic
    total_return = (equity.iloc[-1] / equity.iloc[0]) - 1
    n_years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = (1 + total_return) ** (1 / max(n_years, 1e-9)) - 1

    # Risk
    ann_vol = returns.std() * np.sqrt(252)
    sharpe = (returns.mean() * 252 - risk_free_rate) / (ann_vol + 1e-12)

    # Drawdown
    rolling_max = equity.cummax()
    drawdown = (equity - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    calmar = cagr / abs(max_drawdown + 1e-12)

    # Sortino
    downside = returns[returns < 0].std() * np.sqrt(252)
    sortino = (returns.mean() * 252 - risk_free_rate) / (downside + 1e-12)

    # Trade stats
    trade_metrics = {}
    if not trades_df.empty:
        trade_metrics = {
            "total_trades": len(trades_df),
            "win_rate": (trades_df["pnl"] > 0).mean(),
            "avg_win": trades_df.loc[trades_df["pnl"] > 0, "pnl"].mean() if (trades_df["pnl"] > 0).any() else 0,
            "avg_loss": trades_df.loc[trades_df["pnl"] < 0, "pnl"].mean() if (trades_df["pnl"] < 0).any() else 0,
            "profit_factor": (
                trades_df.loc[trades_df["pnl"] > 0, "pnl"].sum()
                / abs(trades_df.loc[trades_df["pnl"] < 0, "pnl"].sum() + 1e-12)
            ),
            "total_commission": trades_df["commission"].sum(),
        }

    return {
        "total_return": total_return,
        "cagr": cagr,
        "ann_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown,
        "calmar_ratio": calmar,
        **trade_metrics,
    }


def print_tearsheet(metrics: dict) -> None:
    """Pretty-print metrics to the console."""
    print("\n" + "=" * 50)
    print("  PERFORMANCE SUMMARY")
    print("=" * 50)

    fmt = {
        "total_return":    ("Total Return",      "{:.2%}"),
        "cagr":            ("CAGR",              "{:.2%}"),
        "ann_volatility":  ("Ann. Volatility",   "{:.2%}"),
        "sharpe_ratio":    ("Sharpe Ratio",      "{:.2f}"),
        "sortino_ratio":   ("Sortino Ratio",     "{:.2f}"),
        "max_drawdown":    ("Max Drawdown",      "{:.2%}"),
        "calmar_ratio":    ("Calmar Ratio",      "{:.2f}"),
        "total_trades":    ("Total Trades",      "{:.0f}"),
        "win_rate":        ("Win Rate",          "{:.2%}"),
        "avg_win":         ("Avg Win ($)",       "{:.2f}"),
        "avg_loss":        ("Avg Loss ($)",      "{:.2f}"),
        "profit_factor":   ("Profit Factor",     "{:.2f}"),
        "total_commission":("Total Commission",  "${:.2f}"),
    }

    for key, (label, pattern) in fmt.items():
        if key in metrics:
            print(f"  {label:<22} {pattern.format(metrics[key])}")
    print("=" * 50 + "\n")


def plot_tearsheet(
    equity: pd.Series,
    trades_df: pd.DataFrame,
    benchmark: Optional[pd.Series] = None,
    strategy_name: str = "Strategy",
    save_path: Optional[str] = None,
) -> None:
    """Plot equity curve, drawdown, monthly returns, and trade distribution."""
    returns = equity.pct_change().dropna()
    rolling_max = equity.cummax()
    drawdown = (equity - rolling_max) / rolling_max

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f"{strategy_name} — Backtest Tearsheet", fontsize=14, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    # 1. Equity curve
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(equity.index, equity.values, color="#1D9E75", linewidth=1.5, label=strategy_name)
    if benchmark is not None:
        bench_scaled = benchmark / benchmark.iloc[0] * equity.iloc[0]
        ax1.plot(bench_scaled.index, bench_scaled.values, color="#888780", linewidth=1, linestyle="--", label="Benchmark")
        ax1.legend(fontsize=9)
    ax1.set_title("Equity Curve", fontsize=10)
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.grid(alpha=0.3)

    # 2. Drawdown
    ax2 = fig.add_subplot(gs[1, :])
    ax2.fill_between(drawdown.index, drawdown.values * 100, 0, color="#E24B4A", alpha=0.5)
    ax2.plot(drawdown.index, drawdown.values * 100, color="#E24B4A", linewidth=0.8)
    ax2.set_title("Drawdown (%)", fontsize=10)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.3)

    # 3. Monthly returns heatmap approximation (bar chart)
    ax3 = fig.add_subplot(gs[2, 0])
    monthly = returns.resample("M").apply(lambda r: (1 + r).prod() - 1) * 100
    colors = ["#1D9E75" if v >= 0 else "#E24B4A" for v in monthly.values]
    ax3.bar(range(len(monthly)), monthly.values, color=colors, width=0.7)
    ax3.axhline(0, color="black", linewidth=0.5)
    ax3.set_title("Monthly Returns (%)", fontsize=10)
    ax3.set_ylabel("Return (%)")
    ax3.set_xticks(range(len(monthly)))
    ax3.set_xticklabels([d.strftime("%b %y") for d in monthly.index], rotation=45, fontsize=7)
    ax3.grid(axis="y", alpha=0.3)

    # 4. Trade P&L distribution
    ax4 = fig.add_subplot(gs[2, 1])
    if not trades_df.empty:
        pnl = trades_df["pnl"]
        colors_pnl = ["#1D9E75" if v >= 0 else "#E24B4A" for v in pnl]
        ax4.bar(range(len(pnl)), pnl.values, color=colors_pnl, width=0.7)
        ax4.axhline(0, color="black", linewidth=0.5)
        ax4.set_title("Trade P&L ($)", fontsize=10)
        ax4.set_ylabel("P&L ($)")
        ax4.set_xlabel("Trade #")
        ax4.grid(axis="y", alpha=0.3)
    else:
        ax4.text(0.5, 0.5, "No closed trades", ha="center", va="center", transform=ax4.transAxes)
        ax4.set_title("Trade P&L", fontsize=10)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Tearsheet saved to {save_path}")
    else:
        plt.show()
