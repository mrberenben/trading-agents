"""Strictly causal Futures derivatives, orderflow, depth, HTF trend, and liquidation-map features.

Every feature at bar ``t`` depends ONLY on information up to and including bar ``t``
(zero look-ahead leakage). Truncating future bars ``t+1..N`` produces identical values at ``t``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ml.features.indicators import _causal_ema, compute_indicators_df

DERIVATIVE_COLUMNS: tuple[str, ...] = (
    "taker_buy_ratio",
    "cvd_3bar_z",
    "cvd_12bar_z",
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
    "liq_above_pct",
    "liq_below_pct",
    "liq_skew",
    "htf_ema_dist_pct",
    "htf_trend",
)

_LIQ_TIERS: tuple[tuple[float, float], ...] = (
    (10.0, 0.20),
    (25.0, 0.35),
    (50.0, 0.30),
    (100.0, 0.15),
)
_MMR = 0.004
_LOG_BIN_STEP = 0.001  # ~0.10% price resolution
_POOL_DECAY = 0.985
_POOL_PRUNE_EPS = 1e-5


def timeframe_to_minutes(timeframe: str) -> int:
    """Convert Binance timeframe string (e.g. '1m', '5m', '1h') to integer minutes."""
    tf = str(timeframe or "5m").strip().lower()
    if tf.endswith("m") and tf[:-1].isdigit():
        return max(1, int(tf[:-1]))
    if tf.endswith("h") and tf[:-1].isdigit():
        return max(1, int(tf[:-1]) * 60)
    if tf.endswith("d") and tf[:-1].isdigit():
        return max(1, int(tf[:-1]) * 1440)
    return 5


def compute_causal_liquidation_clusters(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    vol_rel_20: np.ndarray,
    taker_buy_ratio: np.ndarray,
    open_interest_usdt: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causally track surviving multi-tier (10x/25x/50x/100x) liquidation pools.

    Returns three float64 arrays of length N:
      - ``liq_above_pct``: distance (%) to heaviest short-liq cluster in (+0.1%, +5.0%] (default 5.0)
      - ``liq_below_pct``: distance (%) to heaviest long-liq cluster in [-5.0%, -0.1%) (default 5.0)
      - ``liq_skew``: (above_mass_2.5pct - below_mass_2.5pct) / total in [-1.0, +1.0]
    """
    n = len(close)
    liq_above = np.full(n, 5.0, dtype=np.float64)
    liq_below = np.full(n, 5.0, dtype=np.float64)
    liq_skew = np.zeros(n, dtype=np.float64)
    if n == 0:
        return liq_above, liq_below, liq_skew

    has_oi = open_interest_usdt is not None and len(open_interest_usdt) == n
    long_pools: dict[int, float] = {}   # log-price bin -> surviving long-liquidation mass (below price)
    short_pools: dict[int, float] = {}  # log-price bin -> surviving short-liquidation mass (above price)

    # Precompute log offsets for each leverage tier
    long_offsets = [
        (round(math.log(max(1e-6, 1.0 - (1.0 / lev) + _MMR)) / _LOG_BIN_STEP), w)
        for lev, w in _LIQ_TIERS
    ]
    short_offsets = [
        (round(math.log(1.0 + (1.0 / lev) - _MMR) / _LOG_BIN_STEP), w)
        for lev, w in _LIQ_TIERS
    ]

    prev_oi = 0.0
    for t in range(n):
        c = float(close[t])
        h = float(high[t])
        lo = float(low[t])
        if c <= 0.0 or h <= 0.0 or lo <= 0.0:
            continue

        c_bin = round(math.log(c) / _LOG_BIN_STEP)
        h_bin = round(math.log(h) / _LOG_BIN_STEP)
        l_bin = round(math.log(lo) / _LOG_BIN_STEP)

        # 1. Decay & sweep existing pools hit by bar t's wick (strictly causal)
        if long_pools:
            next_long: dict[int, float] = {}
            for b, mass in long_pools.items():
                if b >= l_bin:
                    continue  # swept by downward wick
                decayed = mass * _POOL_DECAY
                if decayed >= _POOL_PRUNE_EPS and (c_bin - b) <= 120:
                    next_long[b] = decayed
            long_pools = next_long

        if short_pools:
            next_short: dict[int, float] = {}
            for b, mass in short_pools.items():
                if b <= h_bin:
                    continue  # swept by upward wick
                decayed = mass * _POOL_DECAY
                if decayed >= _POOL_PRUNE_EPS and (b - c_bin) <= 120:
                    next_short[b] = decayed
            short_pools = next_short

        # 2. Compute new positioning weight at bar t (OI increase when available, else relative volume)
        vr = max(0.0, min(10.0, float(vol_rel_20[t])))
        oi_now = float(open_interest_usdt[t]) if has_oi else 0.0
        if has_oi and oi_now > 0.0 and prev_oi > 0.0:
            oi_delta_pct = (oi_now - prev_oi) / prev_oi * 100.0
            if oi_delta_pct > 0.0:
                new_mass = min(20.0, oi_delta_pct * 4.0) + 0.15 * max(0.0, vr - 1.0)
            else:
                # Modest residual new positioning on high volume even during net OI unwind
                new_mass = 0.10 * max(0.0, vr - 1.5)
        else:
            new_mass = max(0.0, vr - 0.8) * 0.5
        if oi_now > 0.0:
            prev_oi = oi_now

        if new_mass > 0.0:
            tbr = max(0.05, min(0.95, float(taker_buy_ratio[t])))
            long_mass = new_mass * tbr
            short_mass = new_mass * (1.0 - tbr)
            for off, w in long_offsets:
                b = c_bin + off
                long_pools[b] = long_pools.get(b, 0.0) + long_mass * w
            for off, w in short_offsets:
                b = c_bin + off
                short_pools[b] = short_pools.get(b, 0.0) + short_mass * w

        # 3. Query heaviest nearby cluster within (0.1%, 5.0%] and skew within +-2.5%
        best_above_mass = 0.0
        best_above_bins = 50
        above_near_mass = 0.0
        for b, mass in short_pools.items():
            dist_bins = b - c_bin
            if 1 <= dist_bins <= 50:
                if mass > best_above_mass:
                    best_above_mass = mass
                    best_above_bins = dist_bins
                if dist_bins <= 25:
                    above_near_mass += mass

        best_below_mass = 0.0
        best_below_bins = 50
        below_near_mass = 0.0
        for b, mass in long_pools.items():
            dist_bins = c_bin - b
            if 1 <= dist_bins <= 50:
                if mass > best_below_mass:
                    best_below_mass = mass
                    best_below_bins = dist_bins
                if dist_bins <= 25:
                    below_near_mass += mass

        if best_above_mass > 0.0:
            liq_above[t] = min(5.0, (math.exp(best_above_bins * _LOG_BIN_STEP) - 1.0) * 100.0)
        if best_below_mass > 0.0:
            liq_below[t] = min(5.0, (1.0 - math.exp(-best_below_bins * _LOG_BIN_STEP)) * 100.0)
        denom = above_near_mass + below_near_mass
        if denom > 1e-9:
            liq_skew[t] = max(-1.0, min(1.0, (above_near_mass - below_near_mass) / denom))

    return liq_above, liq_below, liq_skew


def compute_derivatives_df(df: pd.DataFrame, timeframe: str = "5m") -> pd.DataFrame:
    """Compute all 21 strictly causal Futures derivatives, depth, HTF, and liquidation features.

    Accepts either raw OHLCV+Futures DataFrame or one already augmented with `compute_indicators_df`.
    Works gracefully on pure OHLCV DataFrames (missing Futures columns default to neutral values).
    """
    out = compute_indicators_df(df) if "ema_9_dist_pct" not in df.columns else df.copy().reset_index(drop=True)
    if out.empty:
        for col in DERIVATIVE_COLUMNS:
            out[col] = pd.Series(dtype="float64")
        return out

    tf_min = timeframe_to_minutes(timeframe)
    vol = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0).astype("float64")

    # 1. Orderflow / Taker CVD (strictly causal)
    if "taker_buy_base_vol" in out.columns:
        tbv = pd.to_numeric(out["taker_buy_base_vol"], errors="coerce").fillna(0.0).astype("float64")
        has_tbv = (tbv > 0.0) | (vol <= 0.0)
        raw_tbr = tbv / vol.replace(0.0, np.nan)
        tbr = raw_tbr.where(has_tbv, 0.5).fillna(0.5).clip(0.0, 1.0)
    else:
        tbr = pd.Series(0.5, index=out.index, dtype="float64")
    out["taker_buy_ratio"] = tbr

    bar_delta = (2.0 * tbr - 1.0) * vol
    delta_std = bar_delta.rolling(window=48, min_periods=2).std(ddof=0).replace(0.0, np.nan)
    cvd_3 = bar_delta.rolling(window=3, min_periods=1).sum()
    cvd_12 = bar_delta.rolling(window=12, min_periods=1).sum()
    out["cvd_3bar_z"] = (
        (cvd_3 / (delta_std * math.sqrt(3.0))).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-5.0, 5.0)
    )
    out["cvd_12bar_z"] = (
        (cvd_12 / (delta_std * math.sqrt(12.0))).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-5.0, 5.0)
    )

    # 2. Open Interest % changes (timeframe-normalized to exact 5m, 15m, 1h equivalents)
    if "open_interest_usdt" in out.columns:
        oi = pd.to_numeric(out["open_interest_usdt"], errors="coerce").fillna(0.0).astype("float64")
    else:
        oi = pd.Series(0.0, index=out.index, dtype="float64")

    for label, mins in (("5m", 5), ("15m", 15), ("1h", 60)):
        bars = max(1, round(mins / tf_min))
        prev_oi = oi.shift(bars)
        valid = (oi > 0.0) & (prev_oi > 0.0)
        chg = ((oi - prev_oi) / prev_oi.replace(0.0, np.nan)) * 100.0
        out[f"oi_chg_{label}_pct"] = (
            chg.where(valid, 0.0).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-10.0, 10.0)
        )

    # 3. Funding rate (bps + 8h delta) & Perp-Spot Basis (bps)
    if "funding_rate" in out.columns:
        fr = pd.to_numeric(out["funding_rate"], errors="coerce").fillna(0.0).astype("float64")
    else:
        fr = pd.Series(0.0, index=out.index, dtype="float64")
    funding_bps = (fr * 10_000.0).clip(-50.0, 50.0)
    bars_8h = max(1, round(480 / tf_min))
    out["funding_bps"] = funding_bps
    out["funding_chg_bps"] = (funding_bps - funding_bps.shift(bars_8h)).fillna(0.0).clip(-50.0, 50.0)

    if "premium_close" in out.columns:
        prem = pd.to_numeric(out["premium_close"], errors="coerce").fillna(0.0).astype("float64")
    else:
        prem = pd.Series(0.0, index=out.index, dtype="float64")
    out["basis_bps"] = (prem * 10_000.0).clip(-100.0, 100.0)

    # 4. All 3 Long/Short positioning ratios + Whale-vs-Retail divergence + Taker L/S
    def _log_ratio(col_name: str) -> pd.Series:
        if col_name not in out.columns:
            return pd.Series(0.0, index=out.index, dtype="float64")
        vals = pd.to_numeric(out[col_name], errors="coerce").fillna(1.0).astype("float64")
        vals = vals.where(vals > 0.0, 1.0).clip(0.1, 10.0)
        return pd.Series(np.log(vals.to_numpy(dtype=np.float64)), index=out.index, dtype="float64")

    out["global_ls_log"] = _log_ratio("global_ls_ratio")
    out["top_acc_ls_log"] = _log_ratio("top_acc_ls_ratio")
    out["top_pos_ls_log"] = _log_ratio("top_pos_ls_ratio")
    out["whale_retail_div"] = (out["top_pos_ls_log"] - out["global_ls_log"]).clip(-3.0, 3.0)
    out["taker_ls_log"] = _log_ratio("taker_ls_ratio")

    # 5. Historical / Live Order Book Depth Imbalance (+-1% / +-2%)
    for col in ("depth_imb_1pct", "depth_imb_2pct"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).clip(-1.0, 1.0).astype("float64")
        else:
            out[col] = 0.0

    # 6. Causal Multi-Tier Liquidation Clusters
    liq_above, liq_below, liq_skew = compute_causal_liquidation_clusters(
        close=out["close"].to_numpy(dtype=np.float64),
        high=out["high"].to_numpy(dtype=np.float64),
        low=out["low"].to_numpy(dtype=np.float64),
        vol_rel_20=out["vol_rel_20"].to_numpy(dtype=np.float64),
        taker_buy_ratio=out["taker_buy_ratio"].to_numpy(dtype=np.float64),
        open_interest_usdt=oi.to_numpy(dtype=np.float64) if "open_interest_usdt" in out.columns else None,
    )
    out["liq_above_pct"] = liq_above
    out["liq_below_pct"] = liq_below
    out["liq_skew"] = liq_skew

    # 7. Higher-Timeframe Trend & Regime (causal EMA on 15m-equivalent 21-bar span)
    htf_span = max(21, round((15.0 / max(tf_min, 1)) * 21.0)) if tf_min < 15 else 21
    htf_ema = _causal_ema(out["close"], span=htf_span)
    htf_dist = ((out["close"] - htf_ema) / htf_ema.replace(0.0, np.nan)) * 100.0
    out["htf_ema_dist_pct"] = htf_dist.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-20.0, 20.0)

    e9 = out["ema_9_dist_pct"]
    htf_trend = np.where(
        (out["htf_ema_dist_pct"] > 0.10) & (e9 > 0.0),
        1.0,
        np.where((out["htf_ema_dist_pct"] < -0.10) & (e9 < 0.0), -1.0, 0.0),
    )
    out["htf_trend"] = htf_trend.astype("float64")

    return out


def extract_latest_derivatives(df: pd.DataFrame, timeframe: str = "5m") -> dict[str, Any]:
    """Return compact derivatives snapshot dict for the latest bar (exact keys for compact perp prompt)."""
    deriv_df = compute_derivatives_df(df, timeframe=timeframe)
    if deriv_df.empty:
        return {
            "oi5": 0.0,
            "oi15": 0.0,
            "fnd": 0.0,
            "bas": 0.0,
            "cvd": 0.0,
            "wrd": 0.0,
            "db1": 0.0,
            "la": 5.0,
            "lb": 5.0,
            "ls": 0.0,
            "htf": 0,
        }
    last = deriv_df.iloc[-1]
    return {
        "oi5": round(float(last["oi_chg_5m_pct"]), 2),
        "oi15": round(float(last["oi_chg_15m_pct"]), 2),
        "fnd": round(float(last["funding_bps"]), 1),
        "bas": round(float(last["basis_bps"]), 1),
        "cvd": round(float(last["cvd_3bar_z"]), 2),
        "wrd": round(float(last["whale_retail_div"]), 2),
        "db1": round(float(last["depth_imb_1pct"]), 2),
        "la": round(float(last["liq_above_pct"]), 2),
        "lb": round(float(last["liq_below_pct"]), 2),
        "ls": round(float(last["liq_skew"]), 2),
        "htf": round(float(last["htf_trend"])),
    }
