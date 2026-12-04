"""Shared trade rules, so the backtest, scanner, paper trader and dashboard agree."""
import math

import pandas as pd

HOLD_DAYS = 5          # trading days a position is held
VOL_WINDOW = 20        # days of returns used to measure volatility
STOP_VOL_MULT = 2.5    # stop distance = this many daily standard deviations
STOP_MIN_PCT = 0.02    # never tighter than 2%
STOP_MAX_PCT = 0.15    # never wider than 15%
LEGACY_STOP_PCT = 0.02  # positions opened before stops were volatility-scaled


def daily_vol(close: pd.Series, window: int = VOL_WINDOW) -> pd.Series:
    """Rolling standard deviation of daily returns."""
    return close.pct_change().rolling(window).std()


def stop_pct_from_vol(vol: float, mult: float = STOP_VOL_MULT) -> float:
    """Stop distance (as a fraction of entry) scaled to the stock's recent volatility.

    A fixed 2% stop sits inside a single day's normal move for volatile names
    (e.g. COIN, SMCI), so it fires on noise. Scaling by volatility keeps the stop
    a similar number of standard deviations away for every ticker.
    """
    if vol is None or not math.isfinite(vol) or vol <= 0:
        return STOP_MIN_PCT
    return float(min(max(mult * vol, STOP_MIN_PCT), STOP_MAX_PCT))


def current_stop_pct(close: pd.Series, mult: float = STOP_VOL_MULT) -> float:
    """Stop distance based on volatility as of the last bar in ``close``."""
    vol = daily_vol(close).iloc[-1] if len(close) > VOL_WINDOW else float("nan")
    return stop_pct_from_vol(float(vol), mult)


def simulate_exit(
    bars: pd.DataFrame,
    entry_price: float,
    stop_pct: "float | None",
    hold_days: int = HOLD_DAYS,
) -> "dict | None":
    """Walk forward through ``bars`` (first row = entry day) and find the exit.

    Same rules as the backtest:
      * if a bar's Low reaches the stop, exit at the stop, or at the Open if the
        market gapped through it;
      * otherwise exit at the Close of the ``hold_days``-th bar.

    Returns ``{"exit_date", "exit_price", "exit_reason"}`` or ``None`` if the
    trade is still open.
    """
    stop_level = entry_price * (1 - stop_pct) if stop_pct else None
    for k, (dt, bar) in enumerate(bars.iterrows()):
        if k >= hold_days:
            break
        if stop_level is not None and float(bar["Low"]) <= stop_level:
            return {
                "exit_date": dt,
                "exit_price": min(float(bar["Open"]), stop_level),
                "exit_reason": "stop_loss",
            }
        if k == hold_days - 1:
            return {
                "exit_date": dt,
                "exit_price": float(bar["Close"]),
                "exit_reason": "hold_expired",
            }
    return None
