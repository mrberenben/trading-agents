"""Tests for the 33-feature LightGBM multi-class perpetual alpha model & leak-free OOF trainer."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ml.alpha.features import (
    ALPHA_FEATURE_COLUMNS,
    extract_alpha_feature_frame,
    extract_live_alpha_row,
)
from ml.alpha.lgbm_signal import (
    AlphaSignalPredictor,
    compute_perp_alpha_labels,
    train_alpha_model,
)


def _make_wave_futures_df(n: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_ts = 1_700_000_000_000
    t = np.arange(n, dtype=np.float64)
    # Periodic wave + noise so both LONG and SHORT triple-barrier setups appear reliably
    trend = 0.015 * np.sin(2.0 * np.pi * t / 40.0)
    close = 50_000.0 * np.exp(trend + np.cumsum(rng.normal(0.0, 0.0012, size=n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    wick = close * rng.uniform(0.0005, 0.0025, size=n)
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick
    vol = rng.uniform(50.0, 300.0, size=n)
    # Correlate taker flow & whale div lightly with wave slope so LightGBM has learnable signal
    slope = np.gradient(trend)
    tbr = np.clip(0.5 + slope * 120.0 + rng.normal(0.0, 0.08, size=n), 0.1, 0.9)
    oi = 4_000_000_000.0 * (1.0 + 0.02 * np.sin(2.0 * np.pi * t / 60.0))
    return pd.DataFrame(
        {
            "open_time_ms": [base_ts + i * 300_000 for i in range(n)],
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "close_time_ms": [base_ts + i * 300_000 + 299_999 for i in range(n)],
            "quote_volume": vol * close,
            "num_trades": rng.integers(100, 1000, size=n),
            "taker_buy_base_vol": vol * tbr,
            "premium_close": slope * 0.1 + rng.normal(0.0, 0.0002, size=n),
            "funding_rate": rng.normal(0.0001, 0.0001, size=n),
            "open_interest_usdt": oi,
            "top_acc_ls_ratio": np.clip(1.1 + slope * 80.0, 0.5, 2.5),
            "top_pos_ls_ratio": np.clip(1.2 + slope * 150.0, 0.5, 3.0),
            "global_ls_ratio": np.clip(1.1 - slope * 60.0, 0.5, 2.5),
            "taker_ls_ratio": np.clip(1.0 + slope * 100.0, 0.5, 2.5),
            "depth_imb_1pct": np.clip(slope * 200.0 + rng.normal(0.0, 0.1, size=n), -1.0, 1.0),
            "depth_imb_2pct": np.clip(slope * 180.0 + rng.normal(0.0, 0.1, size=n), -1.0, 1.0),
        }
    )


def test_alpha_feature_columns_exact_33_and_finite() -> None:
    assert len(ALPHA_FEATURE_COLUMNS) == 33
    df = _make_wave_futures_df(200)
    feats = extract_alpha_feature_frame(df, timeframe="5m")
    assert list(feats.columns) == list(ALPHA_FEATURE_COLUMNS)
    assert len(feats) == 200
    assert np.all(np.isfinite(feats.to_numpy(dtype=np.float64)))
    assert float(feats["tf_min"].iloc[-1]) == 5.0


def test_compute_perp_alpha_labels_balanced_and_zero_tail_leakage() -> None:
    df = _make_wave_futures_df(300)
    labels, move_bps = compute_perp_alpha_labels(df, timeframe="5m")
    assert len(labels) == 300
    assert len(move_bps) == 300
    # Last 12 bars (5m horizon) MUST be FLAT (0) -> zero future leakage
    assert np.all(labels[-12:] == 0)
    assert int((labels == 1).sum()) > 20
    assert int((labels == 2).sum()) > 20
    assert int((labels == 0).sum()) > 10


def test_train_alpha_model_oof_no_leakage_and_fast_live_parity(tmp_path: Path) -> None:
    futures_dir = tmp_path / "futures"
    out_dir = tmp_path / "alpha_model"
    futures_dir.mkdir(parents=True, exist_ok=True)

    df = _make_wave_futures_df(800)
    df.to_parquet(futures_dir / "BTCUSDT_5m.parquet", index=False)

    meta = train_alpha_model(
        futures_dir=futures_dir,
        output_dir=out_dir,
        symbols=["BTCUSDT"],
        intervals=["5m"],
        n_oof_blocks=4,
    )
    assert (out_dir / "model.txt").exists()
    assert (out_dir / "metadata.json").exists()
    oof_path = out_dir / "oof_predictions" / "BTCUSDT_5m.parquet"
    assert oof_path.exists()
    assert meta["n_features"] == 33

    oof_df = pd.read_parquet(oof_path)
    assert len(oof_df) == 800
    # Block 0 of train (first ~25% of 70% train = first 140 rows) MUST have oof_valid == False
    train_rows = oof_df[oof_df["split"] == "train"]
    assert not bool(train_rows["oof_valid"].iloc[0])
    assert bool(train_rows["oof_valid"].iloc[-1])
    valid_oof = oof_df[oof_df["oof_valid"]]
    prob_sum = valid_oof["p_flat"] + valid_oof["p_long"] + valid_oof["p_short"]
    assert np.allclose(prob_sum.to_numpy(), 1.0, atol=1e-4)

    # Predictor live parity & latency (< 10 ms)
    predictor = AlphaSignalPredictor(out_dir)
    predictor.load()
    assert predictor.is_loaded

    feats_full = extract_alpha_feature_frame(df, timeframe="5m")
    pred_df = predictor.predict_df(feats_full)

    # Live extraction using last 180 candles + live OI history + live snapshot
    tail = df.iloc[-180:].copy()
    oi_hist = list(zip(tail["open_time_ms"].astype(int).tolist(), tail["open_interest_usdt"].astype(float).tolist()))
    last_row = tail.iloc[-1]
    live_deriv = {
        "funding_rate": float(last_row["funding_rate"]),
        "premium_close": float(last_row["premium_close"]),
        "top_acc_ls_ratio": float(last_row["top_acc_ls_ratio"]),
        "top_pos_ls_ratio": float(last_row["top_pos_ls_ratio"]),
        "global_ls_ratio": float(last_row["global_ls_ratio"]),
        "taker_ls_ratio": float(last_row["taker_ls_ratio"]),
        "depth_imb_1pct": float(last_row["depth_imb_1pct"]),
        "depth_imb_2pct": float(last_row["depth_imb_2pct"]),
    }
    row_df, deriv_compact, _ind = extract_live_alpha_row(
        candles=tail[["open_time_ms", "open", "high", "low", "close", "volume", "taker_buy_base_vol"]],
        timeframe="5m",
        oi_history=oi_hist,
        live_deriv=live_deriv,
    )
    assert len(row_df) == 1
    assert "wrd" in deriv_compact and "db1" in deriv_compact

    t0 = time.perf_counter()
    sig = predictor.predict_row(row_df)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 25.0  # first call warmup; typically < 1ms
    assert set(sig.keys()) == {"pl", "ps", "pf", "eb"}
    assert abs((sig["pl"] + sig["ps"] + sig["pf"]) - 1.0) <= 0.03
    # Verify exact feature-row prediction matches batch predict_df on the same row
    sig_exact = predictor.predict_row(feats_full.iloc[[-1]])
    assert np.isclose(sig_exact["pl"], round(float(pred_df["p_long"].iloc[-1]), 2), atol=1e-6)
    assert np.isclose(sig_exact["ps"], round(float(pred_df["p_short"].iloc[-1]), 2), atol=1e-6)
    assert meta["oof_purge_ms"] >= 3_600_000

