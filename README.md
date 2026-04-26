# Backtest Engine

A modular, event-driven Python backtesting framework for equity trading strategies. Built to be readable, extensible, and free of lookahead bias.

---

## Features

- **Event-driven bar loop** — data is emitted one bar at a time; strategies never see future prices
- **Realistic execution** — next-bar open fills, configurable slippage and commissions, volume caps
- **Portfolio management** — position tracking, mark-to-market P&L, stop-loss / take-profit, max drawdown circuit breaker
- **4 built-in strategies** — SMA crossover, RSI reversion, momentum, Bollinger Band
- **Full tearsheet** — equity curve, drawdown, monthly returns, trade P&L chart + console metrics
- **Easy to extend** — subclass `Strategy`, implement `on_bar()`, done

---

## Project Structure

```
backtest_engine/
├── backtest/
│   ├── data/
│   │   └── feed.py          # DataFeed, Bar — loads OHLCV, emits bars
│   ├── strategy/
│   │   └── base.py          # Strategy ABC, Signal, Direction
│   ├── execution/
│   │   └── broker.py        # SimulatedBroker, Fill, BrokerConfig
│   ├── portfolio/
│   │   └── manager.py       # Portfolio, Position, PortfolioConfig
│   ├── analytics/
│   │   └── metrics.py       # compute_metrics, plot_tearsheet, print_tearsheet
│   └── engine.py            # BacktestEngine — wires everything together
│
├── strategies/
│   ├── sma_crossover.py     # SMA Crossover
│   ├── rsi_reversion.py     # RSI Mean Reversion
│   ├── momentum.py          # Time-Series Momentum
│   └── bollinger_band.py    # Bollinger Band Reversion
│
├── tests/
│   └── test_core.py         # pytest unit tests
│
├── run_backtest.py          # CLI entry point
├── requirements.txt
└── pyproject.toml
```

---

## Installation

```bash
# 1. Clone / unzip the repo
cd backtest_engine

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Quick Start

### Run from the command line

```bash
# SMA crossover on SPY, 2015–today
python run_backtest.py --strategy sma --ticker SPY --start 2015-01-01

# RSI reversion on AAPL with a custom capital amount
python run_backtest.py --strategy rsi --ticker AAPL --start 2018-01-01 --cash 50000

# Momentum on QQQ, save the tearsheet image
python run_backtest.py --strategy momentum --ticker QQQ --start 2016-01-01 --save-plot tearsheet.png

# Bollinger Band, no plot
python run_backtest.py --strategy bollinger --ticker MSFT --no-plot
```

Available strategies: `sma`, `rsi`, `momentum`, `bollinger`

---

### Use the API directly

```python
from backtest.data.feed import DataFeed
from backtest.engine import BacktestEngine, BacktestConfig
from strategies.sma_crossover import SMACrossover

# Load data
feed = DataFeed.from_yahoo("AAPL", start="2018-01-01", end="2023-12-31")

# Configure and run
engine = BacktestEngine(BacktestConfig(initial_cash=50_000))
metrics = engine.run(feed=feed, strategy=SMACrossover(fast=20, slow=50))

print(metrics["sharpe_ratio"])
print(metrics["max_drawdown"])
```

---

## Writing a Custom Strategy

Subclass `Strategy` and implement `on_bar()`. Return a `Signal` or `None`.

```python
from backtest.data.feed import Bar
from backtest.strategy.base import Direction, Signal, Strategy

class MyStrategy(Strategy):
    def __init__(self):
        super().__init__(name="My Strategy")
        self._in_position = False

    def on_bar(self, bar: Bar, history) -> Signal | None:
        # history: pd.DataFrame of all bars so far (current bar NOT included)
        if len(history) < 30:
            return None

        sma_30 = history["close"].iloc[-30:].mean()

        if bar.close > sma_30 * 1.02 and not self._in_position:
            self._in_position = True
            return Signal(
                symbol=bar.symbol,
                direction=Direction.LONG,
                size=0.95,              # use 95% of available cash
                stop_loss=bar.close * 0.95,   # 5% stop
                reason="above_sma30",
            )

        if bar.close < sma_30 and self._in_position:
            self._in_position = False
            return Signal(symbol=bar.symbol, direction=Direction.SHORT, size=1.0)

        return None
```

Then run it:

```python
from backtest.engine import BacktestEngine
from backtest.data.feed import DataFeed

feed = DataFeed.from_yahoo("TSLA", start="2020-01-01")
engine = BacktestEngine()
metrics = engine.run(feed=feed, strategy=MyStrategy())
```

---

## Configuration

### BacktestConfig

| Parameter | Default | Description |
|---|---|---|
| `initial_cash` | `100_000` | Starting capital |
| `commission_pct` | `0.001` | Commission as fraction of trade value (0.1%) |
| `slippage_pct` | `0.0005` | Slippage as fraction of fill price (0.05%) |
| `max_drawdown_pct` | `0.25` | Halt trading if drawdown exceeds this (25%) |
| `verbose` | `True` | Print progress and tearsheet to console |

### Signal fields

| Field | Type | Description |
|---|---|---|
| `symbol` | `str` | Ticker |
| `direction` | `Direction` | `LONG`, `SHORT`, or `FLAT` |
| `size` | `float` | Fraction of cash (0–1) or number of shares if `use_shares=True` |
| `stop_loss` | `float \| None` | Absolute price level for stop |
| `take_profit` | `float \| None` | Absolute price level for take profit |
| `reason` | `str` | Optional label shown in trade log |

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Common Pitfalls

**Lookahead bias** — the engine enforces a one-bar delay between signal generation and execution. Signals are always filled at the *next* bar's open. Never use `bar.close` as your fill price.

**Survivorship bias** — `yfinance` only returns currently listed tickers. For rigorous research, use a point-in-time dataset (e.g. Sharadar, Norgate).

**Overfitting** — run walk-forward validation: train on years 1–5, test on year 6. Don't optimise parameters on the full history.

**Small float tickers** — volume caps may prevent fills. Check `broker.config.max_volume_pct` if trades aren't executing.

---

## Extending the Engine

- **Multiple assets**: run separate `DataFeed` + `Engine` instances per symbol, or subclass `Engine` to handle a dict of feeds
- **Parameter optimisation**: wrap `engine.run()` in an `optuna` study, optimising for Sharpe ratio
- **Live trading**: replace `SimulatedBroker` with a broker API client (Alpaca, IBKR) — the `Strategy` and `Portfolio` layers are broker-agnostic
- **Alternative data**: extend `Bar` with extra fields (sentiment score, short interest) and pass them through `on_bar()`
