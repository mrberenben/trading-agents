"""Tests for public Binance Futures downloader, causal merging, derivatives, and compact perp state."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.data.fetch_futures_data import (
    FUTURES_COLUMNS,
    merge_futures_features_causal,
    parse_book_depth_csv,
    parse_metrics_csv,
)


def test_parse_metrics_csv_extracts_all_ratios_and_oi() -> None:
    raw = (
        b"create_time,symbol,sum_open_interest,sum_open_interest_value,"
        b"count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        b"count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        b"2026-12-01 00:05:00,BTCUSDT,80000.5,7500000000.0,1.42,1.65,1.15,1.08\n"
        b"2026-12-01 00:10:00,BTCUSDT,80500.0,7560000000.0,1.40,1.60,1.20,0.94\n"
    )
    df = parse_metrics_csv(raw)
    assert list(df.columns) == [
        "create_time_ms",
        "open_interest_usdt",
        "top_acc_ls_ratio",
        "top_pos_ls_ratio",
        "global_ls_ratio",
        "taker_ls_ratio",
    ]
    assert len(df) == 2
    assert df["open_interest_usdt"].iloc[0] == 7500000000.0
    assert df["top_acc_ls_ratio"].iloc[0] == 1.42
    assert df["top_pos_ls_ratio"].iloc[0] == 1.65
    assert df["global_ls_ratio"].iloc[0] == 1.15
    assert df["taker_ls_ratio"].iloc[1] == 0.94
    assert df["create_time_ms"].iloc[1] - df["create_time_ms"].iloc[0] == 300_000


def test_parse_book_depth_csv_computes_exact_1pct_and_2pct_imbalance() -> None:
    raw = (
        b"timestamp,percentage,depth,notional\n"
        b"2026-12-01 00:05:00,-2,100,2000000\n"
        b"2026-12-01 00:05:00,-1,60,3000000\n"
        b"2026-12-01 00:05:00,1,40,1000000\n"
        b"2026-12-01 00:05:00,2,80,4000000\n"
    )
    df = parse_book_depth_csv(raw)
    assert list(df.columns) == ["timestamp_ms", "depth_imb_1pct", "depth_imb_2pct"]
    assert len(df) == 1
    assert int(df["timestamp_ms"].iloc[0]) > 1_700_000_000_000
    # 1%: bid=3M, ask=1M -> (3 - 1) / (3 + 1) = +0.5
    assert np.isclose(df["depth_imb_1pct"].iloc[0], 0.5, atol=1e-9)
    # 2%: bid=2M+3M=5M (cumulative or bucketed; Binance bookDepth is cumulative up to percentage)
    # Wait: Binance bookDepth rows at percentage=-2 are cumulative notional within -2%,
    # so -2 row (2M) or max? Let's verify: in Binance bookDepth, -2 has cumulative depth from 0% to -2%!
    # Using exact percentage == -1 / +1 for 1% and percentage == -2 / +2 for 2%:
    # bid_2=2M, ask_2=4M -> (2 - 4) / (2 + 4) = -1/3
    assert np.isclose(df["depth_imb_2pct"].iloc[0], -1.0 / 3.0, atol=1e-9)


def test_merge_futures_features_causal_blocks_future_timestamps() -> None:
    base_ts = 1_700_000_000_000
    klines = pd.DataFrame(
        {
            "open_time_ms": [base_ts, base_ts + 300_000, base_ts + 600_000],
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "volume": [10.0, 12.0, 15.0],
            "close_time_ms": [base_ts + 299_999, base_ts + 599_999, base_ts + 899_999],
            "quote_volume": [1000.0, 1200.0, 1500.0],
            "num_trades": [100, 120, 150],
            "taker_buy_base_vol": [6.0, 5.0, 9.0],
        }
    )
    # Metric row 0 is at base_ts + 1 (1ms AFTER bar 0 open_time_ms) -> MUST NOT leak into bar 0!
    metrics = pd.DataFrame(
        {
            "create_time_ms": [base_ts + 1, base_ts + 300_000],
            "open_interest_usdt": [1_000_000.0, 2_000_000.0],
            "top_acc_ls_ratio": [1.5, 1.8],
            "top_pos_ls_ratio": [1.6, 2.0],
            "global_ls_ratio": [1.1, 1.2],
            "taker_ls_ratio": [1.2, 0.9],
        }
    )
    depth = pd.DataFrame(
        {
            "timestamp_ms": [base_ts, base_ts + 300_001],
            "depth_imb_1pct": [0.25, -0.75],
            "depth_imb_2pct": [0.10, -0.50],
        }
    )
    merged = merge_futures_features_causal(klines, metrics_df=metrics, book_depth_df=depth)
    for col in FUTURES_COLUMNS:
        assert col in merged.columns

    # Bar 0 must NOT see metric stamped at base_ts + 1 -> gets neutral fallback (0.0 OI, 1.0 ratios)
    assert merged["open_interest_usdt"].iloc[0] == 0.0
    assert merged["top_pos_ls_ratio"].iloc[0] == 1.0
    # Bar 1 (base_ts + 300_000) sees exact match at base_ts + 300_000
    assert merged["open_interest_usdt"].iloc[1] == 2_000_000.0
    assert merged["top_pos_ls_ratio"].iloc[1] == 2.0
    # Bar 1 must NOT see depth stamped at base_ts + 300_001 -> keeps bar 0's 0.25
    assert np.isclose(merged["depth_imb_1pct"].iloc[0], 0.25)
    assert np.isclose(merged["depth_imb_1pct"].iloc[1], 0.25)
    # Bar 2 (base_ts + 600_000) sees depth stamped at base_ts + 300_001
    assert np.isclose(merged["depth_imb_1pct"].iloc[2], -0.75)


def _make_synthetic_futures_df(n: int = 200, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_ts = 1_700_000_000_000
    rets = rng.normal(0.0002, 0.003, size=n)
    close = 90_000.0 * np.cumprod(1.0 + rets)
    open_ = np.concatenate([[90_000.0], close[:-1]])
    spread = close * rng.uniform(0.0005, 0.004, size=n)
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    vol = rng.uniform(50.0, 400.0, size=n)
    tbr = rng.uniform(0.25, 0.75, size=n)
    oi = 5_000_000_000.0 + np.cumsum(rng.normal(2_000_000.0, 25_000_000.0, size=n))
    return pd.DataFrame(
        {
            "open_time_ms": [base_ts + i * 300_000 for i in range(n)],
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "taker_buy_base_vol": vol * tbr,
            "premium_close": rng.normal(0.0002, 0.0005, size=n),
            "funding_rate": rng.normal(0.0001, 0.00015, size=n),
            "open_interest_usdt": np.maximum(oi, 100_000_000.0),
            "top_acc_ls_ratio": rng.uniform(0.8, 1.8, size=n),
            "top_pos_ls_ratio": rng.uniform(0.8, 2.2, size=n),
            "global_ls_ratio": rng.uniform(0.7, 2.0, size=n),
            "taker_ls_ratio": rng.uniform(0.7, 1.5, size=n),
            "depth_imb_1pct": rng.uniform(-0.8, 0.8, size=n),
            "depth_imb_2pct": rng.uniform(-0.8, 0.8, size=n),
        }
    )


def test_derivatives_zero_lookahead() -> None:
    from ml.features.derivatives import DERIVATIVE_COLUMNS, compute_derivatives_df

    full_df = _make_synthetic_futures_df(200)
    full_out = compute_derivatives_df(full_df, timeframe="5m")
    trunc_out = compute_derivatives_df(full_df.iloc[:150].copy(), timeframe="5m")

    for col in DERIVATIVE_COLUMNS:
        assert col in full_out.columns, f"Missing column {col}"
        v_full = float(full_out[col].iloc[149])
        v_trunc = float(trunc_out[col].iloc[149])
        assert np.isfinite(v_full), f"Non-finite value in {col}"
        assert np.isclose(v_full, v_trunc, atol=1e-9), f"Lookahead detected in {col}: {v_full} vs {v_trunc}"


def test_liquidation_cluster_sweep_and_skew() -> None:
    from ml.features.derivatives import compute_derivatives_df

    n = 40
    base_ts = 1_700_000_000_000
    close = np.full(n, 100.0)
    high = np.full(n, 100.1)
    low = np.full(n, 99.9)
    vol = np.full(n, 100.0)
    tbr = np.full(n, 0.5)
    oi = np.full(n, 1_000_000.0)

    # Bar 20: massive OI surge with 95% taker buys -> creates heavy long liq pools BELOW 100
    # 50x long liq = 100 * (1 - 0.02 + 0.004) = 98.4; 100x long liq = 99.4; 25x = 96.4
    oi[20:] = 1_500_000.0
    tbr[20] = 0.95
    vol[20] = 500.0

    # Bar 25: sharp wick sweeping down to 95.0 -> sweeps 100x (99.4), 50x (98.4), 25x (96.4) long pools!
    low[25] = 95.0

    df = pd.DataFrame(
        {
            "open_time_ms": [base_ts + i * 300_000 for i in range(n)],
            "open": close,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "taker_buy_base_vol": vol * tbr,
            "open_interest_usdt": oi,
        }
    )
    out = compute_derivatives_df(df, timeframe="5m")
    # At bar 21 (before sweep): heavy long liq below price -> liq_below_pct < 5.0 and liq_skew < -0.3
    assert out["liq_below_pct"].iloc[21] < 5.0
    assert out["liq_skew"].iloc[21] < -0.3
    # At bar 26 (after wick down to 95.0): nearby long pools (99.4, 98.4, 96.4) were swept!
    assert out["liq_below_pct"].iloc[26] >= 4.9 or out["liq_skew"].iloc[26] > out["liq_skew"].iloc[21] + 0.4


def test_perp_prompt_token_budget_under_440() -> None:
    from ml.features.derivatives import extract_latest_derivatives
    from ml.features.state_builder import (
        PERP_SYSTEM_PROMPT,
        build_messages,
        build_perp_trading_state,
        estimate_token_count,
    )

    df = _make_synthetic_futures_df(120)
    deriv = extract_latest_derivatives(df, timeframe="5m")
    state = build_perp_trading_state(
        symbol="BTCUSDT",
        timeframe="5m",
        candles=df,
        portfolio={
            "side": "LONG",
            "cash_pct": 0.75,
            "margin_pct": 0.25,
            "roe_pct": 12.4,
            "peak_roe_pct": 18.2,
            "leverage": 25,
            "liq_dist_pct": 3.45,
            "bars_in_position": 4,
            "last_action": "OPEN_LONG",
        },
        risk_config={"managed": True, "profile": "BALANCED", "leverage": 25},
        derivatives=deriv,
        alpha_signal={"pl": 0.61, "ps": 0.16, "pf": 0.23, "eb": 14.5},
    )
    for k in ("sym", "tf", "px", "r", "ind", "d", "a", "p", "rk"):
        assert k in state, f"Missing compact state key {k}"
    assert state["p"]["pk"] == 18.2
    assert state["p"]["side"] == "LONG"

    msgs = build_messages(state, system_prompt=PERP_SYSTEM_PROMPT)
    full_text = msgs[0]["content"] + "\n" + msgs[1]["content"]
    assert estimate_token_count(full_text) <= 440

