"""Self-simulated paper trader, run once per weekday by GitHub Actions.

It follows the same rules as backtest.py, so paper results are comparable:

* A signal computed from day D's close is queued, then filled at the **open of
  the next session** (looked up on the following run).
* Exits are replayed bar by bar from completed daily bars: stop-loss if a bar's
  intraday Low reaches the stop (filled at the stop, or the open if it gapped
  through), otherwise exit at the close of the 5th bar.

Because everything is derived from completed bars, the result does not depend
on what time of day the job runs, and a second run on the same day is a no-op.
"""
import argparse
import warnings
from datetime import date

import pandas as pd

warnings.filterwarnings("ignore")

from alerts import format_daily_message, send_telegram
from db import (
    add_pending,
    close_position,
    delete_pending,
    get_open_positions,
    get_pending,
    has_run,
    init_db,
    log_daily,
    open_position,
)
from features import fetch_prices
from risk import HOLD_DAYS, LEGACY_STOP_PCT, simulate_exit
from scan import DEFAULT_TICKERS, scan
from sentiment import get_sentiment

PENDING_MAX_AGE_DAYS = 10  # drop a queued entry if no fill bar appears by then


def _bars_cache():
    cache: dict[str, pd.DataFrame] = {}

    def get(ticker: str) -> pd.DataFrame:
        if ticker not in cache:
            cache[ticker] = fetch_prices(ticker, period_days=45)
        return cache[ticker]

    return get


def _fill_pending(get_bars, db_path: str, today: date) -> list[dict]:
    """Turn queued signals into positions at the next session's open."""
    filled = []
    for p in get_pending(db_path):
        signal_day = pd.Timestamp(p["signal_date"])
        try:
            bars = get_bars(p["ticker"])
        except Exception:
            bars = pd.DataFrame()
        after = bars[bars.index > signal_day] if not bars.empty else bars
        if after.empty:
            if (pd.Timestamp(today) - signal_day).days > PENDING_MAX_AGE_DAYS:
                delete_pending(p["id"], db_path)
            continue
        entry_day = after.index[0]
        entry_price = float(after["Open"].iloc[0])
        open_date = entry_day.date().isoformat()
        pid = open_position(p["ticker"], open_date, entry_price, p["prob"], db_path, stop_pct=p["stop_pct"])
        delete_pending(p["id"], db_path)
        filled.append({
            "id": pid, "ticker": p["ticker"], "open_date": open_date,
            "entry_price": entry_price, "prob": p["prob"], "stop_pct": p["stop_pct"],
        })
    return filled


def _process_exits(get_bars, db_path: str, hold_days: int) -> list[dict]:
    """Close any open position whose stop or hold period was hit on a completed bar."""
    closed = []
    for pos in get_open_positions(db_path):
        try:
            bars = get_bars(pos["ticker"])
        except Exception:
            continue
        bars = bars[bars.index >= pd.Timestamp(pos["open_date"])]
        stop_pct = pos.get("stop_pct")
        if stop_pct is None:
            stop_pct = LEGACY_STOP_PCT
        exit_ = simulate_exit(bars, pos["entry_price"], stop_pct, hold_days)
        if exit_ is None:
            continue
        pnl_pct = (exit_["exit_price"] - pos["entry_price"]) / pos["entry_price"] * 100
        exit_date = exit_["exit_date"].date().isoformat()
        close_position(pos["id"], exit_date, exit_["exit_price"], exit_["exit_reason"], pnl_pct, db_path)
        closed.append({**pos, "exit_date": exit_date, "exit_price": exit_["exit_price"],
                       "exit_reason": exit_["exit_reason"], "pnl_pct": pnl_pct})
    return closed


def _add_sentiment(scan_df: pd.DataFrame, db_path: str, today_str: str) -> pd.DataFrame:
    """Attach news sentiment columns. Any failure leaves the scan untouched."""
    try:
        as_of = dict(zip(scan_df["ticker"], scan_df["as_of"])) if "as_of" in scan_df else {}
        sent = get_sentiment(list(scan_df["ticker"]), db_path=db_path, run_date=today_str, as_of=as_of)
        return scan_df.merge(sent, on="ticker", how="left")
    except Exception as e:
        print(f"  [sentiment] skipped — {e.__class__.__name__}: {e}")
        return scan_df


def run_daily(
    tickers: list[str] | None = None,
    threshold: float = 0.52,
    hold_days: int = HOLD_DAYS,
    db_path: str = "paper_trading.db",
    today: date | None = None,
    force: bool = False,
    with_sentiment: bool = True,
) -> pd.DataFrame:
    init_db(db_path)
    today = today or date.today()
    today_str = today.isoformat()
    tickers = tickers or DEFAULT_TICKERS

    if not force and has_run(today_str, db_path):
        print(f"Already ran for {today_str} — skipping (use --force to rerun).")
        return pd.DataFrame()

    get_bars = _bars_cache()

    # 1. Fill yesterday's queued signals at the following open.
    opened_today = _fill_pending(get_bars, db_path, today)

    # 2. Replay completed bars for stops / hold expiry (includes fresh fills).
    closed_today = _process_exits(get_bars, db_path, hold_days)

    # 3. Scan and queue new entries for tickers not already held or queued.
    scan_df = scan(tickers, threshold=threshold)

    # 3b. News sentiment — logged and reported only; it does NOT affect trades.
    if with_sentiment and not scan_df.empty:
        scan_df = _add_sentiment(scan_df, db_path, today_str)
    busy = {p["ticker"] for p in get_open_positions(db_path)}
    busy |= {p["ticker"] for p in get_pending(db_path)}
    queued: list[dict] = []
    new_longs = scan_df[scan_df["signal"] == 1] if not scan_df.empty else pd.DataFrame()
    for _, row in new_longs.iterrows():
        if row["ticker"] in busy:
            continue
        as_of = row.get("as_of")
        signal_date = as_of if isinstance(as_of, str) and as_of else today_str
        stop_pct = row.get("stop_pct")
        stop_pct = float(stop_pct) if pd.notna(stop_pct) else None
        add_pending(row["ticker"], signal_date, float(row["prob"]), stop_pct, db_path)
        queued.append({"ticker": row["ticker"], "prob": float(row["prob"]), "stop_pct": stop_pct})
        busy.add(row["ticker"])

    # 4. Log daily summary.
    log_daily(
        today_str,
        int(scan_df["signal"].sum()) if not scan_df.empty else 0,
        len(opened_today),
        len(closed_today),
        db_path,
    )

    # 5. Telegram alert (falls back to stdout if not configured).
    still_open = get_open_positions(db_path)
    msg = format_daily_message(scan_df, opened_today, closed_today, still_open, today_str, queued=queued)
    if not send_telegram(msg):
        try:
            print(msg)
        except UnicodeEncodeError:  # e.g. Windows console without UTF-8
            print(msg.encode("ascii", "replace").decode("ascii"))

    return scan_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily paper trader")
    parser.add_argument("--force", action="store_true", help="Run even if today was already processed")
    args = parser.parse_args()
    run_daily(force=args.force)
