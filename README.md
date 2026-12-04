# Stock Direction Analyser

An algorithmic trading system that uses XGBoost to predict stock direction (up or down over the next 5 days) and scan multiple tickers daily for high-confidence signals.

## What It Does

Two modes:

- **`main.py`** — Deep single-ticker analysis. Trains a walk-forward model, backtests the strategy, and generates charts comparing the strategy against buy & hold.
- **`scan.py`** — Daily multi-ticker scanner. Loads cached models for up to 20 stocks, applies a 200-day SMA regime filter, and outputs a ranked signal table + CSV.

## Quick Start

```bash
pip install -r requirements.txt

# Deep analysis on a single stock
python main.py --ticker NVDA

# Scan 20 stocks for today's signals
python scan.py

# Scan specific tickers
python scan.py --tickers NVDA TSLA AMD AAPL MSFT

# Force retrain all cached models
python scan.py --retrain
```

## How It Works

### 1. Feature Engineering (44 features)

Raw OHLCV data is transformed into 44 **scale-free** indicators (returns, ratios to moving averages, and bounded oscillators). Nothing depends on the raw price level, so a model trained when a stock traded at $50 still applies at $500.

| Category | Features |
|----------|----------|
| Returns | Daily returns for the last 5 days; 5/10/20/60-day returns |
| Trend | Close vs SMA 7/21/50/200, close vs EMA 12/26, SMA 50 vs 200 |
| MACD | MACD, signal, histogram (as % of price) |
| Momentum | RSI (Wilder), Stochastic %K/%D, Williams %R |
| Volatility | Bollinger width/position, 20-day vol, 5/20 vol ratio, ATR %, range % |
| Volume | Volume change, volume ratio, 20-day OBV slope (normalised) |
| Price action | Close position in the day's range, overnight gap |
| Market | VIX, VIX 5-day change, VIX vs 1-year median, ADX |
| Distance | Distance from 52-week high/low |
| Market context | SPY 5/20-day return, SPY vs 200-day SMA, stock's 20-day return relative to SPY |

**Target:** Binary — will the stock close higher 5 days from now? (1 = yes, 0 = no)

### 2. Walk-Forward Validation

The model is trained using an expanding window to prevent look-ahead bias:

```
Training window 1: Days 1–504  → Predict days 505–567
Training window 2: Days 1–567  → Predict days 568–630
Training window 3: Days 1–630  → Predict days 631–693
...and so on
```

Each prediction is made using only data that would have been available at that time. Because every label looks 5 days ahead, the last 5 rows before each test block are **purged** from training. Otherwise their labels would depend on prices inside the test block.

The scanner's live model is trained separately on **all** available history (`train_final_model`), not on the last walk-forward fold.

### 3. XGBoost Classifier

Key settings:
- `n_estimators`: up to 500 (early stopping after 50 rounds without improvement)
- `max_depth`: 3, `min_child_weight`: 10, `reg_lambda`: 5 (heavier regularisation for noisy data)
- `learning_rate`: 0.03
- `scale_pos_weight`: auto-computed to correct class imbalance
- `eval_metric`: AUC

### 4. Position Sizing

Position size scales with model confidence:

```
position_size = (probability - 0.5) × 4, capped at 1.0
```

A 0.52 probability → 8% position. A 0.75 probability → 100% position.

### 5. Backtesting

- Signals hold for 5 days (non-overlapping)
- Enters at next-day open; day 1 earns open→close, later days earn close→close (overnight gaps count)
- Volatility-scaled stop-loss: 2.5 × the 20-day daily volatility at signal time, clamped to 2–15% (see `risk.py`). It's checked against the intraday Low; if the open gaps through the stop, the fill is the open
- 0.1% transaction cost on entry and on exit
- Benchmarked against buy & hold **over the same out-of-sample window**

### 6. Paper Trader (`trader.py`)

Runs once per weekday via GitHub Actions and follows **the same rules as the backtest**:

1. **Fill**: signals queued on the previous run are bought at the **open of the next session** after the signal bar.
2. **Exit**: open positions are replayed bar by bar on completed daily bars. A position exits at its stop if a bar's Low reaches it (or at the open if it gapped through), otherwise at the close of the 5th bar.
3. **Scan**: new signals are queued (shown in Telegram as *Queued — buy at next open*) with their volatility-scaled stop.

Because only completed bars are used, the time of day the job runs doesn't matter (so daylight saving and GitHub's late starts don't either). A second run on the same day is skipped; use `python trader.py --force`, or the *force* option on the manual workflow trigger, to rerun.

Positions opened before this logic existed have no stored `stop_pct` and keep their original fixed 2% stop.

### 7. News Sentiment (logged only)

Each run, `sentiment.py` pulls recent Yahoo Finance headlines for every scanned ticker and scores them with **FinBERT** (`ProsusAI/finbert`), a free finance-tuned model that runs locally on CPU. No API key and no cost.

- **Relevance:** the Yahoo feed attaches many articles about other companies, so a headline only counts if it names the company (see `COMPANY_ALIASES` in `sentiment.py`; index ETFs count market-wide news). Each relevant headline scores P(positive) − P(negative), from −1 to +1, and the ticker's score is their average.
- **It does not affect trades.** Free news has no history, so its value can't be backtested yet. Scores are stored in `paper_trading.db` (`headlines`, `sentiment_log`) and shown in Telegram (`news +0.4`, plus a *Notable news* section for |score| ≥ 0.5) and on the dashboard.
- **Test it before using it:** once a few months are logged, run `python sentiment.py --evaluate`. It measures whether sentiment predicted the next 5-day return (rank correlation and returns by negative/neutral/positive bucket).
- **Limits:** FinBERT reads tone, not context. "Mastercard soars, outruns Visa" counts as positive for Visa, and clickbait questions often score strongly.
- **Setup:** `torch` and `transformers` are in `requirements.txt`; the model (~420 MB) downloads on first use and GitHub Actions caches it. On Linux, install the CPU build of torch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`. If either is missing, sentiment is skipped and trading runs as normal.
- **Optional paid scorer:** `SENTIMENT_BACKEND=claude` uses Claude Haiku instead, which judges relevance itself and writes a one-line summary. It needs an Anthropic API key (billed separately from a Claude Pro subscription). `SENTIMENT_BACKEND=off` disables sentiment.

```bash
python sentiment.py --tickers AAPL XOM   # score now and print
python scan.py --sentiment               # scanner with a News column
python sentiment.py --evaluate           # does logged sentiment predict returns?
```

### 8. Regime Filter (scanner only)

Before emitting a signal, the scanner checks: `close > 200-day SMA`. If the stock is in a downtrend, the signal is suppressed regardless of model confidence. This keeps the strategy long-only and avoids catching falling knives.

### 9. Model Caching (scanner only)

Models are saved to `models/` after training. On subsequent runs, cached models load in seconds instead of retraining (~2 min per ticker). Models auto-retrain after 7 days, or on demand with `--retrain`.

## CLI Reference

### `main.py`

```bash
python main.py --ticker SPY --period 1825 --capital 100000 --threshold 0.52
```

| Flag | Default | Description |
|------|---------|-------------|
| `--ticker` | `SPY` | Stock ticker |
| `--period` | `1825` | Days of history (5 years) |
| `--capital` | `100000` | Starting capital |
| `--threshold` | `0.52` | Signal confidence cutoff |

### `scan.py`

```bash
python scan.py --tickers AAPL NVDA TSLA --threshold 0.55 --retrain
```

| Flag | Default | Description |
|------|---------|-------------|
| `--tickers` | 20 large-caps | Space-separated list of tickers |
| `--period` | `1825` | Days of history |
| `--threshold` | `0.52` | Signal confidence cutoff |
| `--retrain` | off | Force retrain all models |

**Default ticker list (20):**
SPY, QQQ, AAPL, MSFT, NVDA, TSLA, AMZN, GOOGL, META, AMD, NFLX, JPM, V, UNH, XOM, BABA, COIN, PLTR, SMCI, MSTR

## Output

### `main.py` — Terminal

```
=================================================================
  NVDA  |  1825 days of data
=================================================================
  Strategy Return              +24.16%
  Buy & Hold Return          +1441.23%
  Beats Buy & Hold                  NO
  -------------------------------------------
  Sharpe Ratio                      0.51
  Sortino Ratio                     0.74
  Calmar Ratio                      0.31
  Max Drawdown                     -7.40%
  Win Rate                         57.14%
  Total Trades                        105
=================================================================
```

### `main.py` — Chart (saved to `charts/`)

3-panel PNG:
1. Equity curve: strategy vs buy & hold
2. Walk-forward trade signals over time
3. Top 20 feature importances

### `scan.py` — Terminal

```
=================================================================
  SCANNER — 2026-05-11  |  threshold: 0.52  |  20 tickers
=================================================================
  Ticker     Prob  Signal   Regime
  ------- ------  ------- -------
  NVDA       0.74  LONG     YES
  TSLA       0.69  LONG     YES
  AMD        0.63  LONG     YES
  AAPL       0.48  -        YES
  META       0.38  -        NO
=================================================================
  3 long signals
=================================================================
```

### `scan.py` — CSV (saved to `signals/YYYY-MM-DD.csv`)

```
date,ticker,prob,signal,regime_ok,close,sma_200
2026-05-11,NVDA,0.74,1,True,891.23,712.45
2026-05-11,TSLA,0.69,1,True,174.56,201.12
```

One file per day. Build up a backlog over time.

## Metrics Explained

| Metric | What it means |
|--------|--------------|
| **Sharpe Ratio** | Return per unit of risk. Above 1.0 is good, above 2.0 is excellent |
| **Sortino Ratio** | Like Sharpe but only penalises downside volatility |
| **Calmar Ratio** | Annualised return divided by max drawdown |
| **Max Drawdown** | Largest peak-to-trough loss during the period |
| **Win Rate** | % of trades with a positive net return |
| **Profit Factor** | Gross winning trade P&L ÷ gross losing trade P&L |
| **Stopped Out** | % of trades that exited on the stop-loss |

## File Structure

```
Analyser/
├── main.py              # Single-ticker deep analysis
├── scan.py              # Multi-ticker daily scanner
├── features.py          # Feature engineering (44 features + inference)
├── model.py             # XGBoost training, walk-forward, save/load
├── backtest.py          # Simulation engine and metrics
├── risk.py              # Shared trade rules: hold period, volatility stop, exit replay
├── trader.py            # Daily paper trader (GitHub Actions)
├── sentiment.py         # News sentiment via FinBERT (logged, not traded)
├── db.py                # SQLite storage for positions, queued entries, run log
├── alerts.py            # Telegram messages
├── dashboard/           # Streamlit dashboard
├── requirements.txt
├── charts/              # PNG charts from main.py runs
├── models/              # Cached XGBoost models (auto-generated)
├── signals/             # Daily CSV outputs from scan.py (auto-generated)
└── tests/
    ├── conftest.py
    ├── test_features.py
    ├── test_model.py
    ├── test_backtest.py
    ├── test_integration.py
    ├── test_scan.py
    ├── test_trader.py
    ├── test_sentiment.py
    ├── test_db.py
    ├── test_alerts.py
    └── test_dashboard_data.py
```

## Running Tests

```bash
pytest -v
```

109 tests covering feature engineering, model training (including leakage checks), backtest accounting, scanner logic, model caching, regime filtering, the paper trader, and news sentiment (with fake models, so tests download nothing and make no API calls).

## Requirements

- Python 3.11+
- At least 2 years of price history per ticker (stocks launched less than ~2 years ago won't have enough data)

```bash
pip install -r requirements.txt
```

## Limitations

- **Long-only**: No short selling
- **US equities only**: Requires Yahoo Finance data
- **New stocks unsupported**: Needs ~2 years of history minimum
- **No intraday**: Daily bars only
- **Transaction costs**: Fixed at 0.1% per trade (real costs may vary)
- **Past performance**: Backtested results do not guarantee future returns

## Roadmap

- **Phase 3 (next):** Paper trading via Alpaca API with daily automated runs and Telegram alerts
- **Phase 4:** Live trading on a real account with client reporting dashboard

---

*Research tool only. Not financial advice. Always do your own due diligence.*
