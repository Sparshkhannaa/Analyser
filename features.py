import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta


def fetch_prices(ticker: str, period_days: int = 1825) -> pd.DataFrame:
    end = datetime.utcnow().date()
    start = end - timedelta(days=period_days)
    df = yf.download(
        ticker,
        start=start.isoformat(),
        end=end.isoformat(),
        interval="1d",
        progress=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}.")
    df.index = pd.to_datetime(df.index)
    return df


def fetch_vix(period_days: int = 1825) -> pd.DataFrame:
    return fetch_prices("^VIX", period_days)


def fetch_market(period_days: int = 1825) -> pd.DataFrame:
    """Broad-market benchmark used for market-context features."""
    return fetch_prices("SPY", period_days)


def fetch_earnings_dates(ticker: str) -> pd.DatetimeIndex:
    """Return all known earnings dates for ticker (past + upcoming)."""
    try:
        t = yf.Ticker(ticker)
        dates = t.earnings_dates
        if dates is None or dates.empty:
            return pd.DatetimeIndex([])
        return pd.DatetimeIndex(dates.index.normalize().unique().tz_localize(None))
    except Exception:
        return pd.DatetimeIndex([])


def is_near_earnings(date: pd.Timestamp, earnings_dates: pd.DatetimeIndex, window: int = 2) -> bool:
    """Return True if date falls within window trading days of any earnings date."""
    if earnings_dates.empty:
        return False
    date = pd.Timestamp(date).normalize()
    return any(abs((date - e).days) <= window for e in earnings_dates)


def _compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=close.index
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=close.index
    )

    alpha = 1.0 / period
    tr_s = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_s = plus_dm.ewm(alpha=alpha, adjust=False).mean()
    minus_s = minus_dm.ewm(alpha=alpha, adjust=False).mean()

    plus_di = 100 * plus_s / tr_s
    minus_di = 100 * minus_s / tr_s
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=alpha, adjust=False).mean()


HORIZON = 5  # trading days ahead the model predicts

# Every feature is scale-free (a ratio, return, or bounded oscillator) so a model
# trained when a stock traded at $50 still applies when it trades at $500.
_FEATURE_COLS = [
    "ret_1", "ret_2", "ret_3", "ret_4", "ret_5",
    "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "close_sma_7", "close_sma_21", "close_sma_50", "close_sma_200",
    "close_ema_12", "close_ema_26", "sma_50_200",
    "macd", "macd_signal", "macd_diff", "rsi",
    "bb_width", "bb_position",
    "volatility", "vol_ratio_5_20", "atr_pct", "range_pct",
    "volume_change_1", "volume_ratio", "obv_slope",
    "high_low_ratio", "gap",
    "vix", "vix_change_5", "vix_rel_1y", "adx",
    "stoch_k", "stoch_d", "williams_r",
    "dist_52w_high", "dist_52w_low",
    "mkt_ret_5d", "mkt_ret_20d", "mkt_close_sma_200", "rel_ret_20d",
]


def _build_feature_data(
    prices: pd.DataFrame, vix: pd.DataFrame, market: "pd.DataFrame | None" = None
) -> pd.DataFrame:
    data = prices.copy()
    close = data["Close"]
    high = data["High"]
    low = data["Low"]
    open_ = data["Open"]
    volume = data["Volume"]
    daily_ret = close.pct_change()

    for lag in range(1, 6):
        data[f"ret_{lag}"] = daily_ret.shift(lag - 1)
    for w in (5, 10, 20, 60):
        data[f"ret_{w}d"] = close.pct_change(w)

    sma_7 = close.rolling(7).mean()
    sma_21 = close.rolling(21).mean()
    sma_50 = close.rolling(50).mean()
    sma_200 = close.rolling(200).mean()
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    data["close_sma_7"] = close / sma_7 - 1
    data["close_sma_21"] = close / sma_21 - 1
    data["close_sma_50"] = close / sma_50 - 1
    data["close_sma_200"] = close / sma_200 - 1
    data["close_ema_12"] = close / ema_12 - 1
    data["close_ema_26"] = close / ema_26 - 1
    data["sma_50_200"] = sma_50 / sma_200 - 1

    macd = (ema_12 - ema_26) / close
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    data["macd"] = macd
    data["macd_signal"] = macd_signal
    data["macd_diff"] = macd - macd_signal

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    data["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    bb_middle = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_upper = bb_middle + 2 * bb_std
    bb_lower = bb_middle - 2 * bb_std
    data["bb_width"] = (bb_upper - bb_lower) / bb_middle
    data["bb_position"] = (close - bb_lower) / (bb_upper - bb_lower)

    data["volatility"] = daily_ret.rolling(20).std()
    data["vol_ratio_5_20"] = daily_ret.rolling(5).std() / data["volatility"]
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    data["atr_pct"] = true_range.rolling(14).mean() / close
    data["range_pct"] = (high - low) / close

    data["volume_change_1"] = volume.pct_change(1).replace([np.inf, -np.inf], np.nan)
    data["volume_ratio"] = volume / volume.rolling(20).mean()
    signed_vol = np.sign(close.diff()) * volume
    data["obv_slope"] = signed_vol.rolling(20).sum() / volume.rolling(20).sum()

    data["high_low_ratio"] = (close - low) / (high - low)
    data["gap"] = open_ / prev_close - 1

    vix_close = vix["Close"].reindex(data.index, method="ffill")
    data["vix"] = vix_close
    data["vix_change_5"] = vix_close.pct_change(5)
    data["vix_rel_1y"] = vix_close / vix_close.rolling(252, min_periods=60).median() - 1

    data["adx"] = _compute_adx(high, low, close)

    low_14 = low.rolling(14).min()
    high_14 = high.rolling(14).max()
    stoch_k = 100 * (close - low_14) / (high_14 - low_14)
    data["stoch_k"] = stoch_k
    data["stoch_d"] = stoch_k.rolling(3).mean()
    data["williams_r"] = -100 * (high_14 - close) / (high_14 - low_14)

    rolling_high = close.rolling(252, min_periods=126).max()
    rolling_low = close.rolling(252, min_periods=126).min()
    data["dist_52w_high"] = close / rolling_high - 1
    data["dist_52w_low"] = close / rolling_low - 1

    # Broad-market context (SPY by default). Falls back to the stock itself.
    mkt_close = (market["Close"] if market is not None else close).reindex(
        data.index, method="ffill"
    )
    data["mkt_ret_5d"] = mkt_close.pct_change(5)
    data["mkt_ret_20d"] = mkt_close.pct_change(20)
    data["mkt_close_sma_200"] = mkt_close / mkt_close.rolling(200).mean() - 1
    data["rel_ret_20d"] = data["ret_20d"] - data["mkt_ret_20d"]

    data[_FEATURE_COLS] = data[_FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    return data


def engineer_features(
    prices: pd.DataFrame, vix: pd.DataFrame, market: "pd.DataFrame | None" = None
) -> tuple[pd.DataFrame, pd.Series]:
    data = _build_feature_data(prices, vix, market)
    close = prices["Close"]
    fwd_close = close.shift(-HORIZON)
    data["target"] = fwd_close.gt(close).astype(float).where(fwd_close.notna())
    data = data.dropna()
    return data[_FEATURE_COLS], data["target"]


def engineer_features_inference(
    prices: pd.DataFrame, vix: pd.DataFrame, market: "pd.DataFrame | None" = None
) -> pd.DataFrame:
    """Return the single most-recent feature row for live prediction (no target needed)."""
    data = _build_feature_data(prices, vix, market)
    data = data.dropna(subset=_FEATURE_COLS)
    return data[_FEATURE_COLS].iloc[[-1]]
