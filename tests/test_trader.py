import sqlite3
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

DATES = pd.bdate_range("2026-04-01", periods=30)


def _scan_df(signal: int = 1, ticker: str = "AAPL", as_of=DATES[9], stop_pct=0.04) -> pd.DataFrame:
    return pd.DataFrame([{
        "ticker": ticker, "prob": 0.68, "signal": signal,
        "regime_ok": True, "near_earnings": False, "close": 175.0, "sma_200": 160.0,
        "stop_pct": stop_pct, "as_of": as_of.date().isoformat(),
    }])


def _bars(close=175.0, open_=None, low=None) -> pd.DataFrame:
    """Flat OHLC bars; pass arrays to shape individual days."""
    c = np.broadcast_to(np.asarray(close, dtype=float), (len(DATES),)).copy()
    o = c.copy() if open_ is None else np.broadcast_to(np.asarray(open_, dtype=float), (len(DATES),)).copy()
    lo = np.minimum(o, c) if low is None else np.broadcast_to(np.asarray(low, dtype=float), (len(DATES),)).copy()
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c), "Low": lo, "Close": c}, index=DATES)


def _run(db, scan_df, bars, today, **kw):
    from trader import run_daily
    with patch("trader.scan", return_value=scan_df), \
         patch("trader.fetch_prices", return_value=bars), \
         patch("trader.send_telegram", return_value=True):
        return run_daily(tickers=["AAPL"], db_path=db, today=today, **kw)


def test_signal_is_queued_then_filled_at_next_open(tmp_path):
    from db import get_open_positions, get_pending

    db = str(tmp_path / "t.db")
    opens = np.full(len(DATES), 175.0)
    opens[10] = 177.5  # the session after the signal bar (DATES[9])

    # Day 1: signal on DATES[9]'s close → queued, nothing bought yet.
    _run(db, _scan_df(), _bars(open_=opens).iloc[:10], today=date(2026, 4, 15))
    assert get_open_positions(db) == []
    assert [p["ticker"] for p in get_pending(db)] == ["AAPL"]

    # Day 2: DATES[10] bar now exists → filled at its open, not the prior close.
    _run(db, _scan_df(signal=0), _bars(open_=opens).iloc[:11], today=date(2026, 4, 16))
    positions = get_open_positions(db)
    assert len(positions) == 1
    assert positions[0]["entry_price"] == pytest.approx(177.5)
    assert positions[0]["open_date"] == DATES[10].date().isoformat()
    assert positions[0]["stop_pct"] == pytest.approx(0.04)
    assert get_pending(db) == []


def test_position_closes_at_close_of_fifth_bar(tmp_path):
    from db import get_open_positions, init_db, open_position

    db = str(tmp_path / "t.db")
    init_db(db)
    open_position("AAPL", DATES[5].date().isoformat(), 170.0, 0.68, db, stop_pct=0.05)
    closes = np.full(len(DATES), 172.0)
    closes[9] = 180.0  # 5th bar counting the entry bar (5,6,7,8,9)

    _run(db, _scan_df(signal=0), _bars(close=closes), today=date(2026, 5, 1))

    assert get_open_positions(db) == []
    with sqlite3.connect(db) as conn:
        exit_date, exit_price, reason = conn.execute(
            "SELECT exit_date, exit_price, exit_reason FROM positions"
        ).fetchone()
    assert reason == "hold_expired"
    assert exit_date == DATES[9].date().isoformat()
    assert exit_price == pytest.approx(180.0)


def test_stop_uses_intraday_low_and_fills_at_stop(tmp_path):
    from db import init_db, open_position

    db = str(tmp_path / "t.db")
    init_db(db)
    open_position("AAPL", DATES[5].date().isoformat(), 200.0, 0.68, db, stop_pct=0.05)
    lows = np.full(len(DATES), 199.0)
    lows[7] = 185.0  # dips below the 190 stop intraday, but closes at 200
    _run(db, _scan_df(signal=0), _bars(close=200.0, low=lows), today=date(2026, 5, 1))

    with sqlite3.connect(db) as conn:
        exit_date, exit_price, reason = conn.execute(
            "SELECT exit_date, exit_price, exit_reason FROM positions"
        ).fetchone()
    assert reason == "stop_loss"
    assert exit_date == DATES[7].date().isoformat()
    assert exit_price == pytest.approx(190.0)


def test_gap_through_stop_fills_at_open(tmp_path):
    from db import init_db, open_position

    db = str(tmp_path / "t.db")
    init_db(db)
    open_position("AAPL", DATES[5].date().isoformat(), 200.0, 0.68, db, stop_pct=0.05)
    px = np.full(len(DATES), 200.0)
    px[6:] = 170.0  # gaps far below the 190 stop
    _run(db, _scan_df(signal=0), _bars(close=px, open_=px), today=date(2026, 5, 1))

    with sqlite3.connect(db) as conn:
        exit_price, reason = conn.execute("SELECT exit_price, exit_reason FROM positions").fetchone()
    assert reason == "stop_loss"
    assert exit_price == pytest.approx(170.0)


def test_legacy_position_without_stop_pct_uses_2pct(tmp_path):
    from db import init_db, open_position

    db = str(tmp_path / "t.db")
    init_db(db)
    open_position("AAPL", DATES[5].date().isoformat(), 200.0, 0.68, db)  # stop_pct NULL
    lows = np.full(len(DATES), 199.0)
    lows[6] = 195.5  # below 196 (2% stop) — would survive a wider vol stop
    _run(db, _scan_df(signal=0), _bars(close=200.0, low=lows), today=date(2026, 5, 1))

    with sqlite3.connect(db) as conn:
        exit_price, reason = conn.execute("SELECT exit_price, exit_reason FROM positions").fetchone()
    assert reason == "stop_loss"
    assert exit_price == pytest.approx(196.0)


def test_open_position_not_yet_expired_stays_open(tmp_path):
    from db import get_open_positions, init_db, open_position

    db = str(tmp_path / "t.db")
    init_db(db)
    open_position("AAPL", DATES[-2].date().isoformat(), 175.0, 0.68, db, stop_pct=0.05)
    _run(db, _scan_df(signal=0), _bars(), today=date(2026, 5, 13))
    assert len(get_open_positions(db)) == 1


def test_skips_ticker_already_held_or_queued(tmp_path):
    from db import get_open_positions, get_pending, init_db, open_position

    db = str(tmp_path / "t.db")
    init_db(db)
    open_position("AAPL", DATES[-2].date().isoformat(), 175.0, 0.65, db, stop_pct=0.05)
    _run(db, _scan_df(signal=1), _bars(), today=date(2026, 5, 13))

    assert len(get_open_positions(db)) == 1
    assert get_pending(db) == []


def test_second_run_same_day_is_skipped(tmp_path):
    from db import get_pending

    db = str(tmp_path / "t.db")
    _run(db, _scan_df(), _bars().iloc[:10], today=date(2026, 4, 15))
    result = _run(db, _scan_df(ticker="MSFT"), _bars().iloc[:10], today=date(2026, 4, 15))

    assert result.empty
    assert [p["ticker"] for p in get_pending(db)] == ["AAPL"]

    _run(db, _scan_df(ticker="MSFT"), _bars().iloc[:10], today=date(2026, 4, 15), force=True)
    assert {p["ticker"] for p in get_pending(db)} == {"AAPL", "MSFT"}


def test_run_daily_returns_scan_dataframe(tmp_path):
    result = _run(str(tmp_path / "t.db"), _scan_df(), _bars(), today=date(2026, 5, 13))
    assert isinstance(result, pd.DataFrame)
    assert "signal" in result.columns


def test_init_db_migrates_old_schema(tmp_path):
    """The live DB predates stop_pct / pending_entries; init_db must upgrade it in place."""
    from db import get_open_positions, init_db

    db = str(tmp_path / "old.db")
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT NOT NULL,
            open_date TEXT NOT NULL, entry_price REAL NOT NULL, prob REAL NOT NULL,
            exit_date TEXT, exit_price REAL, exit_reason TEXT, pnl_pct REAL)""")
        conn.execute("INSERT INTO positions (ticker, open_date, entry_price, prob) "
                     "VALUES ('AAPL', '2026-11-27', 355.58, 0.68)")

    init_db(db)
    init_db(db)  # idempotent

    positions = get_open_positions(db)
    assert len(positions) == 1
    assert positions[0]["stop_pct"] is None
