"""
backtest/engine.py
------------------
The main backtest runner. Wires data feed → strategy → broker → portfolio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from tqdm import tqdm

from backtest.analytics.metrics import compute_metrics, plot_tearsheet, print_tearsheet
from backtest.data.feed import DataFeed
from backtest.execution.broker import BrokerConfig, SimulatedBroker
from backtest.portfolio.manager import Portfolio, PortfolioConfig
from backtest.strategy.base import Direction, Strategy


@dataclass
class BacktestConfig:
    initial_cash: float = 100_000.0
    commission_pct: float = 0.001
    slippage_pct: float = 0.0005
    max_drawdown_pct: float = 0.25
    verbose: bool = True


class BacktestEngine:
    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()
        self._broker = SimulatedBroker(
            BrokerConfig(
                commission_pct=self.config.commission_pct,
                slippage_pct=self.config.slippage_pct,
            )
        )
        self._portfolio = Portfolio(
            PortfolioConfig(
                initial_cash=self.config.initial_cash,
                max_drawdown_pct=self.config.max_drawdown_pct,
            )
        )

    def run(
        self,
        feed: DataFeed,
        strategy: Strategy,
        benchmark_feed: Optional[DataFeed] = None,
        plot: bool = True,
        save_plot: Optional[str] = None,
    ) -> dict:
        """
        Run the backtest. Returns a dict of performance metrics.
        """
        cfg = self.config
        portfolio = self._portfolio
        broker = self._broker

        if cfg.verbose:
            print(f"\nBacktest: {strategy.name} on {feed.symbol}")
            print(f"  Period : {feed.df.index[0].date()} → {feed.df.index[-1].date()}")
            print(f"  Bars   : {len(feed)}")
            print(f"  Capital: ${cfg.initial_cash:,.0f}\n")

        strategy.on_start()
        pending_signal = None  # signal waits one bar before execution (next-bar open)

        bar_iter = tqdm(feed, total=len(feed), disable=not cfg.verbose, desc="  Simulating")

        for bar in bar_iter:
            # ── 1. Execute any pending signal at this bar's open ──────────
            if pending_signal is not None and not portfolio.is_halted():
                # Handle exit (FLAT / SHORT in long-only) — close position
                if pending_signal.direction in (Direction.SHORT, Direction.FLAT):
                    pos = portfolio.positions.get(bar.symbol)
                    if pos and pos.is_open:
                        exit_price = bar.open * (1 - broker.config.slippage_pct)
                        comm = max(pos.shares * exit_price * broker.config.commission_pct,
                                   broker.config.min_commission)
                        portfolio.apply_exit(bar.symbol, exit_price, bar.timestamp, comm)
                else:
                    fill = broker.execute(pending_signal, bar, portfolio.cash)
                    if fill:
                        portfolio.apply_fill(fill)
                        pos = portfolio.positions[bar.symbol]
                        pos.stop_loss = pending_signal.stop_loss
                        pos.take_profit = pending_signal.take_profit
                pending_signal = None

            # ── 2. Check stops intrabar ───────────────────────────────────
            stop_signal = portfolio.check_stops(bar)
            if stop_signal:
                pos = portfolio.positions.get(bar.symbol)
                if pos and pos.is_open:
                    price = pos.stop_loss if stop_signal.reason == "stop_loss" else pos.take_profit
                    comm = max(pos.shares * price * broker.config.commission_pct,
                               broker.config.min_commission)
                    portfolio.apply_exit(bar.symbol, price, bar.timestamp, comm)

            # ── 3. Call strategy with history up to (not including) this bar
            history = feed.history()
            signal = strategy.on_bar(bar, history)

            # ── 4. Queue signal for next bar ──────────────────────────────
            if signal is not None:
                pending_signal = signal

            # ── 5. Mark-to-market snapshot ────────────────────────────────
            portfolio.snapshot(bar)

        strategy.on_end()

        # ── Benchmark ─────────────────────────────────────────────────────
        bench_equity = None
        if benchmark_feed is not None:
            bench_equity = (benchmark_feed.df["close"] / benchmark_feed.df["close"].iloc[0]
                            * cfg.initial_cash)

        equity = portfolio.equity_series()
        trades = portfolio.trades_df()
        metrics = compute_metrics(equity, trades)

        if cfg.verbose:
            print_tearsheet(metrics)

        if plot or save_plot:
            plot_tearsheet(
                equity,
                trades,
                benchmark=bench_equity,
                strategy_name=strategy.name,
                save_path=save_plot,
            )

        return metrics

    @property
    def portfolio(self) -> Portfolio:
        return self._portfolio
