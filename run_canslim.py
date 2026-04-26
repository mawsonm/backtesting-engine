"""
run_canslim.py
--------------
Run the full CAN SLIM strategy with fundamental data from FMP.

SETUP (one-time):
  1. Get a free API key at https://financialmodelingprep.com/developer/docs
     (free tier: 250 calls/day, ~5 years of history — no credit card needed)
  2. Set your key:
       export FMP_API_KEY="your_key_here"
     or pass it directly: --fmp-key YOUR_KEY

USAGE:
    python run_canslim.py --ticker AAPL --start 2019-01-01
    python run_canslim.py --ticker MSFT --start 2018-01-01 --no-fundamentals
    python run_canslim.py --ticker NVDA --start 2020-01-01 --verbose
"""

import argparse
import os

from backtest.data.feed import DataFeed
from backtest.engine import BacktestConfig, BacktestEngine
from strategies.canslim import CANSLIMStrategy


def main():
    parser = argparse.ArgumentParser(description="Run the CAN SLIM backtest")
    parser.add_argument("--ticker",           default="AAPL",  help="Stock ticker")
    parser.add_argument("--bench",            default="SPY",   help="Benchmark & market index")
    parser.add_argument("--start",            default="2019-01-01")
    parser.add_argument("--end",              default=None)
    parser.add_argument("--cash",             default=100_000, type=float)
    parser.add_argument("--fmp-key",          default=None,    help="FMP API key (or set FMP_API_KEY env var)")
    parser.add_argument("--no-fundamentals",  action="store_true", help="Skip fundamental filter")
    parser.add_argument("--stop-loss",        default=0.08,    type=float, help="Stop loss % (default 8%)")
    parser.add_argument("--profit-target",    default=0.20,    type=float, help="Profit target % (default 20%)")
    parser.add_argument("--verbose",          action="store_true", help="Print pattern/filter decisions")
    parser.add_argument("--no-plot",          action="store_true")
    parser.add_argument("--save-plot",        default=None)
    args = parser.parse_args()

    fmp_key = args.fmp_key or os.environ.get("FMP_API_KEY")

    print(f"\nLoading price data...")
    feed        = DataFeed.from_yahoo(args.ticker, start=args.start, end=args.end)
    market_feed = DataFeed.from_yahoo(args.bench,  start=args.start, end=args.end)

    # Load fundamentals
    fundamentals = None
    if not args.no_fundamentals:
        if not fmp_key:
            print("\n  ⚠  No FMP API key found.")
            print("     Get a free key at https://financialmodelingprep.com/developer/docs")
            print("     Then run: export FMP_API_KEY='your_key'")
            print("     Falling back to price-only mode (no fundamental filter).\n")
        else:
            from backtest.data.fundamentals import FMPLoader
            print(f"  Loading fundamentals for {args.ticker} from FMP...")
            loader       = FMPLoader(api_key=fmp_key)
            fundamentals = loader.load(symbol=args.ticker, start=args.start)
            print(f"  {fundamentals}")

    strategy = CANSLIMStrategy(
        fundamentals=fundamentals,
        market_df=market_feed.df.copy(),
        stop_loss_pct=args.stop_loss,
        profit_target_pct=args.profit_target,
        verbose=args.verbose,
    )

    engine  = BacktestEngine(BacktestConfig(initial_cash=args.cash))
    metrics = engine.run(
        feed=feed,
        strategy=strategy,
        benchmark_feed=market_feed,
        plot=not args.no_plot,
        save_plot=args.save_plot,
    )

    return metrics


if __name__ == "__main__":
    main()
