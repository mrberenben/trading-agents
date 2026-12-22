"""Unit tests for causal technical indicators, orderbook stats, and compact state builder."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml.features.indicators import (
    compute_indicators_df,
    compute_orderbook_features,
    extract_latest_features,
)
from ml.features.state_builder import (
    build_messages,
    build_trading_state,
    estimate_token_count,
    serialize_state,
)


def _synthetic_ohlcv(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(loc=0.0005, scale=0.008, size=n)
    close = 84_000.0 * np.cumprod(1.0 + returns)
    open_ = np.concatenate([[84_000.0], close[:-1]])
    spread = np.abs(rng.normal(loc=0.002, scale=0.001, size=n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.uniform(5.0, 80.0, size=n)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def test_zero_lookahead_bias_truncation_and_future_perturbation() -> None:
    """Truncating or violently mutating future bars t+1..N must NEVER alter bar t indicators."""
    df = _synthetic_ohlcv(120, seed=7)
    full_ind = compute_indicators_df(df)

    indicator_cols = [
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
        "vol_rel_20",
    ]

    for cutoff in (1, 10, 35, 60, 99):
        # 1. Exact truncation at bar `cutoff`
        truncated_ind = compute_indicators_df(df.iloc[: cutoff + 1])

        # 2. Extreme perturbation of all future bars after `cutoff`
        perturbed = df.copy()
        perturbed.loc[cutoff + 1 :, ["open", "high", "low", "close"]] *= 5.0
        perturbed.loc[cutoff + 1 :, "volume"] *= 50.0
        perturbed_ind = compute_indicators_df(perturbed)

        for col in indicator_cols:
            v_full = float(full_ind.loc[cutoff, col])
            v_trunc = float(truncated_ind.loc[cutoff, col])
            v_pert = float(perturbed_ind.loc[cutoff, col])
            assert np.isfinite(v_full), f"{col} at bar {cutoff} is non-finite"
            assert v_full == pytest.approx(v_trunc, abs=1e-12, rel=0.0), (
                f"Look-ahead leak in {col} at bar {cutoff}: full={v_full} vs trunc={v_trunc}"
            )
            assert v_full == pytest.approx(v_pert, abs=1e-12, rel=0.0), (
                f"Future perturbation leaked into {col} at bar {cutoff}: "
                f"full={v_full} vs pert={v_pert}"
            )


def test_indicators_handle_flat_and_short_series() -> None:
    """Single-bar and zero-volatility flat series produce finite, sane fallback values."""
    one_bar = [{"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 10.0}]
    feats = extract_latest_features(one_bar)
    assert feats["price"] == 100.0
    assert feats["indicators"]["rsi_14"] == 50.0
    assert feats["indicators"]["bb_pos"] == 0.5
    assert feats["indicators"]["vol_zscore_20"] == 0.0
    assert len(feats["recent_candles"]) == 1

    flat = pd.DataFrame(
        {
            "open": [50.0] * 30,
            "high": [50.0] * 30,
            "low": [50.0] * 30,
            "close": [50.0] * 30,
            "volume": [25.0] * 30,
        }
    )
    flat_feats = extract_latest_features(flat)
    assert flat_feats["indicators"]["rsi_14"] == 50.0
    assert flat_feats["indicators"]["atr_14_pct"] == 0.0
    assert flat_feats["indicators"]["bb_pos"] == 0.5
    assert flat_feats["indicators"]["vol_zscore_20"] == 0.0


def test_orderbook_features_spread_and_imbalance() -> None:
    """Orderbook spread bps and top-10 imbalance compute deterministically."""
    empty = compute_orderbook_features([], [])
    assert empty == {"spread_bps": 0.0, "imbalance_top10": 0.0}

    bids = [[100.0 - i * 0.01, 3.0] for i in range(15)]
    asks = [[100.02 + i * 0.01, 1.0] for i in range(15)]
    ob = compute_orderbook_features(bids, asks, top_n=10)
    # Spread = 0.02 / 100.01 * 10000 ~= 2.00 bps; top10 bid=30, ask=10 -> imbalance=0.5
    assert ob["spread_bps"] == pytest.approx(2.0, abs=0.05)
    assert ob["imbalance_top10"] == pytest.approx(0.5, abs=1e-4)


def test_compact_state_schema_and_token_budget() -> None:
    """Compact JSON state matches ML_PIPELINE.md schema and stays under 350 tokens."""
    df = _synthetic_ohlcv(80, seed=123)
    bids = [[84249.5, 2.5], [84249.0, 4.1], [84248.5, 1.8]]
    asks = [[84250.5, 1.9], [84251.0, 2.2], [84251.5, 3.0]]
    portfolio = {
        "cash_pct": 0.65,
        "position_pct": 0.35,
        "unrealized_pnl_pct": 0.84,
        "bars_in_position": 6,
        "last_action": "BUY",
    }

    state = build_trading_state(
        symbol="btcusdt",
        timeframe="5m",
        candles=df,
        portfolio=portfolio,
        bids=bids,
        asks=asks,
        recent_bars=3,
    )
    assert state["symbol"] == "BTCUSDT"
    assert state["tf"] == "5m"
    assert set(state["returns_pct"].keys()) == {"1bar", "3bar", "12bar", "48bar"}
    assert set(state["indicators"].keys()) == {
        "ema_9_dist_pct",
        "ema_21_dist_pct",
        "ema_50_dist_pct",
        "rsi_14",
        "macd_hist",
        "atr_14_pct",
        "bb_pos",
        "vol_zscore_20",
    }
    assert set(state["orderbook"].keys()) == {"spread_bps", "imbalance_top10"}
    assert set(state["portfolio"].keys()) == {
        "cash_pct",
        "position_pct",
        "unrealized_pnl_pct",
        "bars_in_position",
        "last_action",
    }
    assert len(state["recent_candles"]) == 3

    raw_json = serialize_state(state)
    assert json.loads(raw_json) == state
    est_tokens = estimate_token_count(raw_json)
    assert est_tokens < 350, f"Compact state exceeded 350 token budget: {est_tokens}"

    messages = build_messages(state)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert raw_json in messages[1]["content"]


def test_build_trading_state_leveraged_portfolio_risk_and_optional_derivatives() -> None:
    """Leveraged portfolio, risk_config, and optional derivatives hook stay under 380 tokens."""
    df = _synthetic_ohlcv(80, seed=99)
    state = build_trading_state(
        symbol="BTCUSDT",
        timeframe="1m",
        candles=df,
        portfolio={
            "cash_pct": 0.75,
            "margin_pct": 0.25,
            "side": "LONG",
            "leverage": 25,
            "roe_pct": 8.5,
            "liq_dist_pct": 3.6,
            "bars_in_position": 2,
            "last_action": "OPEN_LONG",
        },
        risk_config={"managed": True, "profile": "BALANCED", "leverage": 25},
        derivatives=None,
    )
    assert "derivatives" not in state
    assert state["portfolio"]["side"] == "LONG"
    assert state["portfolio"]["leverage"] == 25
    assert state["portfolio"]["position_pct"] == 0.25
    assert state["portfolio"]["unrealized_pnl_pct"] == 8.5
    assert state["portfolio"]["liq_dist_pct"] == 3.6
    assert state["risk"]["managed"] is True
    assert state["risk"]["profile"] == "BALANCED"
    assert estimate_token_count(serialize_state(state)) < 380

    state_with_deriv = build_trading_state(
        symbol="BTCUSDT",
        timeframe="1m",
        candles=df,
        derivatives={"liq_heatmap_bias": 0.62, "open_interest_chg_pct": 1.4},
    )
    assert state_with_deriv["derivatives"]["liq_heatmap_bias"] == 0.62
