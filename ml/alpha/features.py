"""Shared 33-feature parity extractor for offline training and live perpetual inference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ml.features.derivatives import (
    compute_derivatives_df,
    timeframe_to_minutes,
)
from ml.features.indicators import (
    candles_to_dataframe,
    compute_indicators_df,
    extract_latest_features,
)

ALPHA_FEATURE_COLUMNS: tuple[str, ...] = (
    # Indicators (12)
    "ret_1",
    "ret_3",
    "ret_12",
    "ret_48",
    "ema_9_dist_pct",
    "ema_21_dist_pct",
    "ema_50_dist_pct",
    "rsi_14",
    "macd_hist",
    "atr_14_pct",
    "bb_pos",
    "vol_zscore_20",
    # Orderflow (3)
    "taker_buy_ratio",
    "cvd_3bar_z",
    "cvd_12bar_z",
    # Positioning & Depth (13)
    "oi_chg_5m_pct",
    "oi_chg_15m_pct",
    "oi_chg_1h_pct",
    "funding_bps",
    "funding_chg_bps",
    "basis_bps",
    "global_ls_log",
    "top_acc_ls_log",
    "top_pos_ls_log",
    "whale_retail_div",
    "taker_ls_log",
    "depth_imb_1pct",
    "depth_imb_2pct",
    # Liquidation Map, HTF & Timeframe (5)
    "liq_above_pct",
    "liq_below_pct",
    "liq_skew",
    "htf_ema_dist_pct",
    "tf_min",
)


def extract_alpha_feature_frame(
    df: pd.DataFrame,
    timeframe: str = "5m",
    precomputed: bool = False,
) -> pd.DataFrame:
    """Extract the exact 33 symbol-invariant numeric features from an OHLCV+Futures DataFrame."""
    work = df if precomputed else compute_derivatives_df(compute_indicators_df(df), timeframe=timeframe)
    if work.empty:
        return pd.DataFrame(columns=list(ALPHA_FEATURE_COLUMNS))

    tf_min = float(timeframe_to_minutes(timeframe))
    close = pd.to_numeric(work["close"], errors="coerce").replace(0.0, np.nan)
    # Normalize macd_hist by close so BTC ($90k) and SOL ($150) share identical scale
    macd_norm = (
        pd.to_numeric(work["macd_hist"], errors="coerce") / close * 100.0
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    data: dict[str, Any] = {}
    for col in ALPHA_FEATURE_COLUMNS:
        if col == "tf_min":
            data[col] = np.full(len(work), tf_min, dtype=np.float64)
        elif col == "macd_hist":
            data[col] = macd_norm.to_numpy(dtype=np.float64)
        elif col in work.columns:
            arr = pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
            data[col] = arr.to_numpy(dtype=np.float64)
        else:
            data[col] = np.zeros(len(work), dtype=np.float64)

    return pd.DataFrame(data, columns=list(ALPHA_FEATURE_COLUMNS))


def _candles_with_meta_to_df(candles: pd.DataFrame | Sequence[Any]) -> pd.DataFrame:
    """Convert candles preserving optional open_time_ms / taker_buy_base_vol columns."""
    if isinstance(candles, pd.DataFrame):
        return candles.copy().reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    for item in candles:
        if isinstance(item, Mapping):
            row = {
                "open": float(item["open"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "close": float(item["close"]),
                "volume": float(item["volume"]),
            }
            if "open_time_ms" in item:
                row["open_time_ms"] = int(item["open_time_ms"])
            elif "open_time" in item:
                row["open_time_ms"] = int(item["open_time"])
            if "taker_buy_base_vol" in item and item["taker_buy_base_vol"] is not None:
                row["taker_buy_base_vol"] = float(item["taker_buy_base_vol"])
            rows.append(row)
        else:
            row = {
                "open": float(item.open),
                "high": float(item.high),
                "low": float(item.low),
                "close": float(item.close),
                "volume": float(item.volume),
            }
            ts = getattr(item, "open_time_ms", getattr(item, "open_time", None))
            if ts is not None:
                row["open_time_ms"] = int(ts)
            tbv = getattr(item, "taker_buy_base_vol", None)
            if tbv is not None:
                row["taker_buy_base_vol"] = float(tbv)
            rows.append(row)

    return pd.DataFrame(rows) if rows else candles_to_dataframe(candles)


def extract_live_alpha_row(
    candles: pd.DataFrame | Sequence[Any],
    timeframe: str = "5m",
    oi_history: Sequence[tuple[int, float]] | None = None,
    live_deriv: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Compute a 1-row live alpha feature frame + compact derivatives dict + latest indicators.

    Aligns rolling 5m OI history onto live candles via strictly causal backward merge_asof
    so live delta_oi liquidation clusters and OI % changes match offline training 1:1.
    """
    df = _candles_with_meta_to_df(candles)
    if df.empty:
        raise ValueError("Cannot extract live alpha features from empty candles.")

    # Align rolling 5m OI history onto candle timestamps when available
    if oi_history and "open_time_ms" in df.columns:
        oi_df = pd.DataFrame(oi_history, columns=["oi_ts_ms", "open_interest_usdt"])
        oi_df["oi_ts_ms"] = pd.to_numeric(oi_df["oi_ts_ms"], errors="coerce")
        oi_df["open_interest_usdt"] = pd.to_numeric(oi_df["open_interest_usdt"], errors="coerce")
        oi_df = (
            oi_df.dropna(subset=["oi_ts_ms", "open_interest_usdt"])
            .sort_values("oi_ts_ms")
            .drop_duplicates("oi_ts_ms", keep="last")
        )
        if not oi_df.empty:
            df["open_time_ms"] = pd.to_numeric(df["open_time_ms"], errors="coerce").astype("int64")
            df = df.sort_values("open_time_ms").reset_index(drop=True)
            oi_df["oi_ts_ms"] = oi_df["oi_ts_ms"].astype("int64")
            df = pd.merge_asof(
                df,
                oi_df,
                left_on="open_time_ms",
                right_on="oi_ts_ms",
                direction="backward",
                allow_exact_matches=True,
            ).drop(columns=["oi_ts_ms"])
            df["open_interest_usdt"] = df["open_interest_usdt"].ffill().fillna(0.0)

    # Inject live snapshot scalars on the latest bar (funding, basis, L/S ratios, depth)
    if live_deriv:
        for col, default_val in (
            ("funding_rate", 0.0),
            ("premium_close", 0.0),
            ("top_acc_ls_ratio", 1.0),
            ("top_pos_ls_ratio", 1.0),
            ("global_ls_ratio", 1.0),
            ("taker_ls_ratio", 1.0),
            ("depth_imb_1pct", 0.0),
            ("depth_imb_2pct", 0.0),
        ):
            if col in live_deriv and live_deriv[col] is not None:
                if col not in df.columns:
                    df[col] = float(default_val)
                df.iloc[-1, df.columns.get_loc(col)] = float(live_deriv[col])
        # Support pre-converted bps fields if provided instead of raw decimals
        if "funding_rate" not in live_deriv and "funding_bps" in live_deriv:
            if "funding_rate" not in df.columns:
                df["funding_rate"] = 0.0
            df.iloc[-1, df.columns.get_loc("funding_rate")] = float(live_deriv["funding_bps"]) / 10_000.0
        if "premium_close" not in live_deriv and "basis_bps" in live_deriv:
            if "premium_close" not in df.columns:
                df["premium_close"] = 0.0
            df.iloc[-1, df.columns.get_loc("premium_close")] = float(live_deriv["basis_bps"]) / 10_000.0

    ind_df = compute_indicators_df(df)
    full_df = compute_derivatives_df(ind_df, timeframe=timeframe)
    feat_frame = extract_alpha_feature_frame(full_df, timeframe=timeframe, precomputed=True)

    # Override funding_chg_bps if live snapshot supplied an explicit 8h funding delta
    if live_deriv and "funding_chg_bps" in live_deriv and live_deriv["funding_chg_bps"] is not None:
        feat_frame.iloc[-1, feat_frame.columns.get_loc("funding_chg_bps")] = float(
            live_deriv["funding_chg_bps"]
        )

    # Use full_df's already-computed latest row directly so rolling features aren't recomputed on 1 bar
    last = full_df.iloc[-1]
    latest_deriv = {
        "oi5": round(float(last["oi_chg_5m_pct"]), 2),
        "oi15": round(float(last["oi_chg_15m_pct"]), 2),
        "fnd": round(float(last["funding_bps"]), 1),
        "bas": round(float(last["basis_bps"]), 1),
        "cvd": round(float(last["cvd_3bar_z"]), 2),
        "wrd": round(float(last["whale_retail_div"]), 2),
        "db1": round(float(last["depth_imb_1pct"]), 2),
        "la": round(float(last["liq_above_pct"]), 1),
        "lb": round(float(last["liq_below_pct"]), 1),
        "ls": round(float(last["liq_skew"]), 2),
        "htf": round(float(last["htf_trend"])),
    }
    latest_ind = extract_latest_features(ind_df, recent_bars=1)
    return feat_frame.iloc[[-1]].reset_index(drop=True), latest_deriv, latest_ind
