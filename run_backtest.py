"""
run_backtest.py
---------------
Example script — run any of the included strategies against a ticker.

Usage:
    python run_backtest.py
    python run_backtest.py --strategy sma --ticker MSFT --start 2018-01-01
"""

import argparse

from backtest.data.feed import DataFeed
from backtest.engine import BacktestConfig, BacktestEngine
from strategies.bollinger_band import BollingerBand
from strategies.momentum import Momentum
from strategies.rsi_reversion import RSIReversion
from strategies.sma_crossover import SMACrossover

STRATEGIES = {
    "sma":        lambda: SMACrossover(fast=20, slow=50),
    "rsi":        lambda: RSIReversion(period=14, oversold=30, overbought=65),
    "momentum":   lambda: Momentum(lookback=252, skip=21),
    "bollinger":  lambda: BollingerBand(period=20, k=2.0),
}


def main():
    parser = argparse.ArgumentParser(description="Run a backtest")
    parser.add_argument("--strategy", default="sma", choices=list(STRATEGIES), help="Strategy to run")
    parser.add_argument("--ticker",   default="SPY", help="Yahoo Finance ticker symbol")
    parser.add_argument("--bench",    default="SPY", help="Benchmark ticker for comparison")
    parser.add_argument("--start",    default="2015-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end",      default=None,  help="End date (YYYY-MM-DD), default=today")
    parser.add_argument("--cash",     default=100_000, type=float, help="Starting capital")
    parser.add_argument("--no-plot",  action="store_true", help="Skip the tearsheet plot")
    parser.add_argument("--save-plot",default=None, help="Save plot to this path (e.g. tearsheet.png)")
    args = parser.parse_args()

    print(f"\nLoading data...")
    feed = DataFeed.from_yahoo(args.ticker, start=args.start, end=args.end)

    bench_feed = None
    if not args.no_plot and args.bench and args.bench != args.ticker:
        bench_feed = DataFeed.from_yahoo(args.bench, start=args.start, end=args.end)

    strategy = STRATEGIES[args.strategy]()
    config = BacktestConfig(initial_cash=args.cash)
    engine = BacktestEngine(config)

    metrics = engine.run(
        feed=feed,
        strategy=strategy,
        benchmark_feed=bench_feed,
        plot=not args.no_plot,
        save_plot=args.save_plot,
    )

    return metrics


if __name__ == "__main__":
    main()
