"""Deterministic, strictly causal technical indicators and orderbook features.

All indicators are computed strictly from historical data up to and including bar ``t``
(zero look-ahead bias). Truncating any future bars ``t+1..N`` produces identical values
at bar ``t``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


def candles_to_dataframe(candles: pd.DataFrame | Sequence[Any]) -> pd.DataFrame:
    """Normalize a DataFrame or sequence of candle dicts/objects into an OHLCV DataFrame."""
    if isinstance(candles, pd.DataFrame):
        df = candles.copy()
    else:
        rows: list[dict[str, Any]] = []
        for item in candles:
            if isinstance(item, Mapping):
                rows.append(
                    {
                        "open": float(item["open"]),
                        "high": float(item["high"]),
                        "low": float(item["low"]),
                        "close": float(item["close"]),
                        "volume": float(item["volume"]),
                    }
                )
            else:
                rows.append(
                    {
                        "open": float(item.open),
                        "high": float(item.high),
                        "low": float(item.low),
                        "close": float(item.close),
                        "volume": float(item.volume),
                    }
                )
        df = pd.DataFrame(rows, columns=list(REQUIRED_OHLCV_COLUMNS))

    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"OHLCV data missing required columns: {missing}")

    for col in REQUIRED_OHLCV_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    return df.reset_index(drop=True)


def _causal_ema(series: pd.Series, span: int) -> pd.Series:
    """Compute strictly causal exponential moving average."""
    return series.ewm(span=span, adjust=False, min_periods=1).mean()


def _causal_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute strictly causal Wilder-smoothed RSI(period) in [0, 100]."""
    delta = close.diff()
    gains = delta.clip(lower=0.0).fillna(0.0)
    losses = (-delta.clip(upper=0.0)).fillna(0.0)

    alpha = 1.0 / float(period)
    avg_gain = gains.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
    avg_loss = losses.ewm(alpha=alpha, adjust=False, min_periods=1).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Handle zero-loss / zero-movement edge cases deterministically
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_loss_zero = (avg_gain > 0.0) & (avg_loss == 0.0)
    rsi = rsi.where(~only_loss_zero, 100.0)
    rsi = rsi.where(~both_zero, 50.0)
    return rsi.fillna(50.0).clip(0.0, 100.0)


def _causal_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Compute strictly causal Average True Range."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    alpha = 1.0 / float(period)
    return tr.ewm(alpha=alpha, adjust=False, min_periods=1).mean().fillna(0.0)


def compute_indicators_df(candles: pd.DataFrame | Sequence[Any]) -> pd.DataFrame:
    """Compute all causal technical indicator series for every bar in ``candles``.

    Returns a DataFrame indexed identically to ``candles`` with OHLCV columns plus:
    - ``ret_1``, ``ret_3``, ``ret_12``, ``ret_48`` (percent returns)
    - ``ema_9_dist_pct``, ``ema_21_dist_pct``, ``ema_50_dist_pct``
    - ``rsi_14``
    - ``macd_hist``
    - ``atr_14_pct``
    - ``bb_pos``
    - ``vol_zscore_20``
    - ``vol_rel_20``
    """
    df = candles_to_dataframe(candles)
    if df.empty:
        return df

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Rolling percentage returns (causal: uses shift(k) only)
    for bars in (1, 3, 12, 48):
        prev = close.shift(bars)
        ret = ((close - prev) / prev.replace(0.0, np.nan)) * 100.0
        df[f"ret_{bars}"] = ret.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # EMA distance percentages
    for span in (9, 21, 50):
        ema = _causal_ema(close, span)
        dist = ((close - ema) / ema.replace(0.0, np.nan)) * 100.0
        df[f"ema_{span}_dist_pct"] = dist.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # RSI(14)
    df["rsi_14"] = _causal_rsi(close, period=14)

    # MACD(12, 26, 9) histogram
    ema_12 = _causal_ema(close, 12)
    ema_26 = _causal_ema(close, 26)
    macd_line = ema_12 - ema_26
    macd_signal = _causal_ema(macd_line, 9)
    df["macd_hist"] = (macd_line - macd_signal).fillna(0.0)

    # ATR(14) as percentage of close
    atr = _causal_atr(high, low, close, period=14)
    atr_pct = (atr / close.replace(0.0, np.nan)) * 100.0
    df["atr_14_pct"] = atr_pct.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Bollinger Bands(20, 2) normalized position: 0 = lower band, 1 = upper band
    bb_mid = close.rolling(window=20, min_periods=1).mean()
    bb_std = close.rolling(window=20, min_periods=2).std(ddof=0).fillna(0.0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_width = (bb_upper - bb_lower).replace(0.0, np.nan)
    bb_pos = ((close - bb_lower) / bb_width).replace([np.inf, -np.inf], np.nan).fillna(0.5)
    df["bb_pos"] = bb_pos.clip(-0.5, 1.5)

    # Volume z-score and relative volume over causal 20-bar window
    vol_mean = volume.rolling(window=20, min_periods=1).mean()
    vol_std = volume.rolling(window=20, min_periods=2).std(ddof=0).fillna(0.0)
    vol_z = ((volume - vol_mean) / vol_std.replace(0.0, np.nan)).replace(
        [np.inf, -np.inf], np.nan
    )
    df["vol_zscore_20"] = vol_z.fillna(0.0).clip(-10.0, 10.0)
    vol_rel = (volume / vol_mean.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    df["vol_rel_20"] = vol_rel.fillna(1.0).clip(0.0, 25.0)

    return df


def _price_decimals(price: float) -> int:
    if price >= 1_000.0:
        return 1
    if price >= 10.0:
        return 2
    if price >= 1.0:
        return 3
    return 5


def compute_orderbook_features(
    bids: Sequence[Sequence[float]] | None,
    asks: Sequence[Sequence[float]] | None,
    top_n: int = 10,
) -> dict[str, float]:
    """Compute spread in basis points and top-N volume imbalance in [-1, 1]."""
    if not bids or not asks:
        return {"spread_bps": 0.0, "imbalance_top10": 0.0}

    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])
    mid = (best_bid + best_ask) / 2.0
    if mid > 0 and best_ask >= best_bid:
        spread_bps = ((best_ask - best_bid) / mid) * 10_000.0
    else:
        spread_bps = 0.0

    bid_vol = sum(max(0.0, float(level[1])) for level in bids[:top_n])
    ask_vol = sum(max(0.0, float(level[1])) for level in asks[:top_n])
    total_vol = bid_vol + ask_vol
    imbalance = ((bid_vol - ask_vol) / total_vol) if total_vol > 0 else 0.0

    return {
        "spread_bps": round(spread_bps, 1),
        "imbalance_top10": round(max(-1.0, min(1.0, imbalance)), 2),
    }


def extract_latest_features(
    candles: pd.DataFrame | Sequence[Any],
    recent_bars: int = 3,
) -> dict[str, Any]:
    """Compute indicator snapshot for the most recent bar plus compact recent candles."""
    ind_df = compute_indicators_df(candles)
    if ind_df.empty:
        raise ValueError("Cannot compute features from empty candle sequence.")

    last = ind_df.iloc[-1]
    price = float(last["close"])
    p_dec = _price_decimals(price)

    returns_pct = {
        "1bar": round(float(last["ret_1"]), 2),
        "3bar": round(float(last["ret_3"]), 2),
        "12bar": round(float(last["ret_12"]), 2),
        "48bar": round(float(last["ret_48"]), 2),
    }
    indicators = {
        "ema_9_dist_pct": round(float(last["ema_9_dist_pct"]), 2),
        "ema_21_dist_pct": round(float(last["ema_21_dist_pct"]), 2),
        "ema_50_dist_pct": round(float(last["ema_50_dist_pct"]), 2),
        "rsi_14": round(float(last["rsi_14"]), 1),
        "macd_hist": round(float(last["macd_hist"]), min(p_dec, 2)),
        "atr_14_pct": round(float(last["atr_14_pct"]), 2),
        "bb_pos": round(float(last["bb_pos"]), 2),
        "vol_zscore_20": round(float(last["vol_zscore_20"]), 2),
    }

    tail_n = max(1, min(int(recent_bars), 8))
    tail = ind_df.iloc[-tail_n:]
    bar_dec = 0 if price >= 10_000.0 else p_dec
    recent_candles = [
        {
            "o": round(float(row["open"]), bar_dec) if bar_dec > 0 else round(float(row["open"])),
            "h": round(float(row["high"]), bar_dec) if bar_dec > 0 else round(float(row["high"])),
            "l": round(float(row["low"]), bar_dec) if bar_dec > 0 else round(float(row["low"])),
            "c": round(float(row["close"]), bar_dec) if bar_dec > 0 else round(float(row["close"])),
            "v_rel": round(float(row["vol_rel_20"]), 1),
        }
        for _, row in tail.iterrows()
    ]

    return {
        "price": round(price, p_dec),
        "returns_pct": returns_pct,
        "indicators": indicators,
        "recent_candles": recent_candles,
    }
