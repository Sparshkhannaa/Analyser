import numpy as np
import pandas as pd

from risk import HOLD_DAYS, STOP_VOL_MULT, daily_vol, stop_pct_from_vol


def _near_earnings_set(earnings_dates, window: int) -> set:
    near = set()
    if earnings_dates is not None and len(earnings_dates) > 0:
        for ed in earnings_dates:
            ed = pd.Timestamp(ed).normalize()
            for delta in range(-window, window + 1):
                near.add(ed + pd.Timedelta(days=delta))
    return near


def run_backtest(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    initial_capital: float = 100_000.0,
    cost_pct: float = 0.001,
    hold_days: int = HOLD_DAYS,
    stop_loss_pct: "float | str | None" = "vol",
    stop_vol_mult: float = STOP_VOL_MULT,
    earnings_dates: "pd.DatetimeIndex | None" = None,
    earnings_window: int = 2,
) -> pd.DataFrame:
    """Simulate non-overlapping long trades from walk-forward signals.

    Row convention: row ``i`` holds the position decided at the close of day ``i``
    and its ``trade_return`` is the return realised on day ``i + 1``.

    A signal on day ``i`` enters at the open of ``i + 1``. The first day earns
    open→close; each following day earns close→close, so overnight gaps count.
    If the intraday Low breaches the stop, the trade exits at the stop price, or at
    the open if the market gapped through it. Costs are charged on entry and exit.

    ``stop_loss_pct``: ``"vol"`` (default) sets each trade's stop to
    ``stop_vol_mult`` × the 20-day daily volatility at signal time, clamped to
    2–15%; a float uses a fixed stop; ``None`` disables the stop.

    The per-trade ledger is attached as ``bt.attrs["trades"]``.
    """
    all_dates = prices.index
    opens = prices["Open"].to_numpy(dtype=float)
    lows = prices["Low"].to_numpy(dtype=float)
    closes = prices["Close"].to_numpy(dtype=float)
    vols = daily_vol(prices["Close"]).to_numpy(dtype=float)
    n = len(all_dates)

    size = np.zeros(n)
    ret = np.zeros(n)
    cost = np.zeros(n)
    trades = []

    near = _near_earnings_set(earnings_dates, earnings_window)
    next_free_idx = 0  # first signal-day index at which a new trade may start

    for date, row in signals.iterrows():
        if row["signal"] != 1 or date not in all_dates:
            continue
        idx = all_dates.get_loc(date)
        if idx < next_free_idx or idx + 1 >= n:
            continue
        if pd.Timestamp(date).normalize() in near:
            continue

        pos = float(np.clip((row["prob"] - 0.5) * 4, 0.0, 1.0))
        if pos <= 0:
            continue

        if stop_loss_pct == "vol":
            stop_pct = stop_pct_from_vol(vols[idx], stop_vol_mult)
        else:
            stop_pct = stop_loss_pct
        entry = opens[idx + 1]
        stop_level = entry * (1 - stop_pct) if stop_pct else None
        last_row = min(idx + hold_days - 1, n - 2)
        exit_reason = "hold_expired"
        exit_price = closes[last_row + 1]
        ref = entry

        for r in range(idx, last_row + 1):
            day = r + 1
            size[r] = pos
            if stop_level is not None and lows[day] <= stop_level:
                exit_price = min(opens[day], stop_level)
                ret[r] = exit_price / ref - 1
                exit_reason = "stop_loss"
                last_row = r
                break
            ret[r] = closes[day] / ref - 1
            ref = closes[day]

        cost[idx] += pos * cost_pct
        cost[last_row] += pos * cost_pct
        trade_ret = exit_price / entry - 1
        trades.append({
            "signal_date": date,
            "entry_date": all_dates[idx + 1],
            "exit_date": all_dates[last_row + 1],
            "entry": entry,
            "exit": exit_price,
            "prob": float(row["prob"]),
            "size": pos,
            "stop_pct": stop_pct,
            "return": trade_ret,
            "net_return": pos * trade_ret - 2 * pos * cost_pct,
            "exit_reason": exit_reason,
        })
        next_free_idx = last_row + 1

    df = prices[["Open", "Close"]].copy()
    df["position_size"] = size
    df["trade_return"] = ret
    df["cost"] = cost
    df["bh_daily"] = df["Close"].shift(-1) / df["Close"] - 1
    df = df.iloc[:-1]  # last row has no next-day return

    # Evaluate both strategy and buy & hold over the same window: from the first
    # day a signal could have been acted on.
    if len(signals) > 0:
        df = df.loc[df.index >= signals.index.min()]

    df["strategy_return"] = df["position_size"] * df["trade_return"] - df["cost"]
    df["cumulative"] = (1 + df["strategy_return"]).cumprod()
    df["portfolio_value"] = initial_capital * df["cumulative"]

    df["bh_cumulative"] = (1 + df["bh_daily"]).cumprod()
    df["bh_value"] = initial_capital * df["bh_cumulative"]

    df.attrs["trades"] = pd.DataFrame(trades)
    return df


def compute_metrics(bt: pd.DataFrame, risk_free_rate: float = 0.0) -> dict:
    trading_days = 252
    ret = bt["strategy_return"].dropna()

    ann_return = ret.mean() * trading_days
    ann_vol = ret.std() * np.sqrt(trading_days)

    downside = ret[ret < 0]
    ann_downside = (
        downside.std() * np.sqrt(trading_days) if len(downside) > 1 else 1e-9
    )

    cumulative = bt["cumulative"]
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = float(drawdown.min())

    trades = bt.attrs.get("trades")
    if trades is None or len(trades) == 0:
        trades = pd.DataFrame(columns=["return", "net_return", "exit_reason"])
    n_trades = len(trades)
    win_rate = float((trades["net_return"] > 0).mean()) if n_trades else 0.0
    gross_win = trades.loc[trades["net_return"] > 0, "net_return"].sum()
    gross_loss = -trades.loc[trades["net_return"] < 0, "net_return"].sum()

    sharpe = (ann_return - risk_free_rate) / ann_vol if ann_vol > 1e-9 else 0.0
    sortino = (ann_return - risk_free_rate) / ann_downside if ann_downside > 1e-9 else 0.0
    calmar = ann_return / abs(max_drawdown) if max_drawdown < -1e-9 else 0.0

    return {
        "total_return": float(cumulative.iloc[-1] - 1),
        "ann_return": float(ann_return),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": float(calmar),
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "trade_count": n_trades,
        "avg_trade_return": float(trades["return"].mean()) if n_trades else 0.0,
        "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else float("inf") if gross_win > 0 else 0.0,
        "stop_rate": float((trades["exit_reason"] == "stop_loss").mean()) if n_trades else 0.0,
        "exposure": float((bt["position_size"] > 0).mean()),
        "bh_return": float(bt["bh_cumulative"].iloc[-1] - 1),
        "beats_bh": bool(
            (cumulative.iloc[-1] - 1) > (bt["bh_cumulative"].iloc[-1] - 1)
        ),
    }
