"""Unit tests for historical OHLCV fetching and chronological SFT dataset building."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from ml.data.build_sft_dataset import (
    LabelingConfig,
    balance_examples,
    build_sft_dataset,
    compute_triple_barrier_signals,
    split_chronological,
)
from ml.data.fetch_ohlcv import (
    INTERVAL_MS,
    fetch_symbol_klines,
    parse_kline_rows,
    save_ohlcv_parquet,
)
from ml.eval.backtest import parse_decision_json
from ml.scripts.register_checkpoint import register_checkpoint


def _make_raw_kline(open_ms: int, close_ms: int, price: float) -> list[object]:
    return [
        open_ms,
        f"{price:.2f}",
        f"{price * 1.005:.2f}",
        f"{price * 0.995:.2f}",
        f"{price * 1.002:.2f}",
        "120.5",
        close_ms,
        f"{price * 120.5:.2f}",
        450,
        "65.0",
        f"{price * 65.0:.2f}",
        "0",
    ]


def _make_synthetic_ohlcv(n_bars: int = 400, interval: str = "15m") -> pd.DataFrame:
    step = INTERVAL_MS[interval]
    start_ms = 1_700_000_000_000
    t = np.arange(n_bars, dtype=np.float64)
    # Trending + cyclical waves so both BUY and SELL triple-barrier hits trigger cleanly
    base_price = 50_000.0 + 1_800.0 * np.sin(t / 12.0) + 12.0 * t
    noise = np.sin(t * 0.7) * 180.0
    closes = base_price + noise
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    highs = np.maximum(opens, closes) * 1.006
    lows = np.minimum(opens, closes) * 0.994
    volumes = 100.0 + 40.0 * np.abs(np.cos(t / 5.0))
    taker_buy = volumes * (0.5 + 0.25 * np.sin(t / 8.0))

    open_times = np.array([start_ms + i * step for i in range(n_bars)], dtype=np.int64)
    close_times = open_times + step - 1

    return pd.DataFrame(
        {
            "open_time_ms": open_times,
            "close_time_ms": close_times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "quote_volume": volumes * closes,
            "num_trades": np.full(n_bars, 200, dtype=np.int64),
            "taker_buy_base_vol": taker_buy,
            "taker_buy_quote_vol": taker_buy * closes,
        }
    )


def test_fetch_symbol_klines_paginates_and_handles_429_and_weight(tmp_path: Path) -> None:
    step = INTERVAL_MS["5m"]
    start_ms = 1_700_000_000_000
    end_ms = start_ms + 5 * step

    page1 = [_make_raw_kline(start_ms + i * step, start_ms + (i + 1) * step - 1, 50_000 + i * 10) for i in range(2)]
    page2 = [_make_raw_kline(start_ms + i * step, start_ms + (i + 1) * step - 1, 50_000 + i * 10) for i in range(2, 4)]

    calls: list[dict[str, str]] = []
    sleeps: list[float] = []
    attempt_state = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(dict(request.url.params))
        attempt_state["count"] += 1
        if attempt_state["count"] == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "2", "X-MBX-USED-WEIGHT-1M": "5900"},
                json={"code": -1003, "msg": "Too many requests"},
            )
        if attempt_state["count"] == 2:
            return httpx.Response(
                200,
                headers={"X-MBX-USED-WEIGHT-1M": "4900"},
                json=page1,
            )
        return httpx.Response(
            200,
            headers={"X-MBX-USED-WEIGHT-1M": "120"},
            json=page2,
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        df = fetch_symbol_klines(
            symbol="BTCUSDT",
            interval="5m",
            start_ms=start_ms,
            end_ms=end_ms,
            limit=2,
            client=client,
            sleep_fn=sleeps.append,
            request_pause_sec=0.0,
        )

    assert len(df) == 4
    assert list(df["open_time_ms"]) == [start_ms + i * step for i in range(4)]
    # Retried after 429 and throttled on X-MBX-USED-WEIGHT-1M >= 4800
    assert any(s >= 2.0 for s in sleeps)
    assert any(s == 5.0 for s in sleeps)

    # Parquet merge deduplicates overlapping rows cleanly
    pq_path = tmp_path / "BTCUSDT_5m.parquet"
    save_ohlcv_parquet(df.iloc[:3], pq_path, merge_existing=True)
    save_ohlcv_parquet(df.iloc[1:], pq_path, merge_existing=True)
    reloaded = pd.read_parquet(pq_path)
    assert len(reloaded) == 4
    assert reloaded["open_time_ms"].is_monotonic_increasing


def test_parse_kline_rows_empty() -> None:
    df = parse_kline_rows([])
    assert df.empty
    assert "taker_buy_base_vol" in df.columns


def test_chronological_split_strict_non_overlap() -> None:
    df = _make_synthetic_ohlcv(300)
    # Deliberately shuffle input to prove split_chronological enforces ascending time order
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    train_df, val_df, test_df = split_chronological(shuffled, train_ratio=0.70, val_ratio=0.15)

    assert len(train_df) == 210
    assert len(val_df) == 45
    assert len(test_df) == 45
    assert train_df["open_time_ms"].max() < val_df["open_time_ms"].min()
    assert val_df["open_time_ms"].max() < test_df["open_time_ms"].min()


def test_triple_barrier_respects_horizon_and_fees() -> None:
    # Price jumps +2% on bar 3 -> bullish (+1); flat bars -> 0; drops -2% -> bearish (-1)
    closes = [100.0] * 30
    highs = [100.1] * 30
    lows = [99.9] * 30
    highs[4] = 102.5  # > tp_pct (0.55%) + round_trip_cost (0.30%)
    lows[15] = 97.5   # < -(sl_pct (0.40%) + round_trip_cost (0.30%))

    df = pd.DataFrame(
        {
            "open": closes,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": [10.0] * 30,
            "atr_14_pct": [0.1] * 30,
        }
    )
    cfg = LabelingConfig(horizon_bars=6, tp_pct=0.0055, sl_pct=0.0040)
    signals, _ = compute_triple_barrier_signals(df, cfg)

    assert signals[1] == 1
    assert signals[12] == -1
    # Tail horizon bars must always be 0 (never inspect beyond split boundary)
    assert all(s == 0 for s in signals[-cfg.horizon_bars :])


def test_build_sft_dataset_end_to_end_and_strict_json_schema(tmp_path: Path) -> None:
    hist_dir = tmp_path / "historical"
    out_dir = tmp_path / "sft_v1"
    hist_dir.mkdir(parents=True)

    df = _make_synthetic_ohlcv(500, interval="15m")
    df.to_parquet(hist_dir / "BTCUSDT_15m.parquet", index=False)

    cfg = LabelingConfig(horizon_bars=10, warmup_bars=50, max_hold_ratio=1.2)
    meta = build_sft_dataset(
        historical_dir=hist_dir,
        output_dir=out_dir,
        cfg=cfg,
        max_train_samples=500,
        max_val_samples=200,
        max_test_samples=200,
    )

    assert meta["counts"]["train"] > 0
    assert meta["counts"]["val"] > 0
    assert meta["counts"]["test"] > 0

    split_info = meta["splits"]["BTCUSDT_15m"]
    assert split_info["train_end_ms"] < split_info["val_start_ms"]
    assert split_info["val_end_ms"] < split_info["test_start_ms"]

    # Every generated assistant output must parse cleanly under strict decision JSON schema
    # and obey spot-only rules (no SELL when position_pct == 0, size_pct == 0 for HOLD)
    for split_name in ("train", "val", "test"):
        path = out_dir / f"{split_name}.jsonl"
        assert path.exists()
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        assert len(rows) == meta["counts"][split_name]
        for row in rows:
            msgs = row["messages"]
            assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
            parsed, ok, err = parse_decision_json(msgs[2]["content"])
            assert ok, f"Invalid JSON in {split_name}: {err}"
            assert parsed is not None
            assert parsed["action"] == row["action"]
            if parsed["action"] == "HOLD":
                assert parsed["size_pct"] == 0.0
            else:
                assert 0.10 <= parsed["size_pct"] <= 0.50

            # Verify spot-only rule: never SELL when position_pct == 0
            user_content = msgs[1]["content"]
            state_json = user_content.split("STATE:", 1)[1].split("\n", 1)[0]
            state = json.loads(state_json)
            if parsed["action"] == "SELL":
                assert state["portfolio"]["position_pct"] > 0.0

    # Verify timestamps in train.jsonl strictly precede val.jsonl which strictly precede test.jsonl
    train_ts = [json.loads(ln)["open_time_ms"] for ln in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    val_ts = [json.loads(ln)["open_time_ms"] for ln in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    test_ts = [json.loads(ln)["open_time_ms"] for ln in (out_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    assert max(train_ts) < min(val_ts) < min(test_ts)


def test_balance_examples_caps_hold_majority() -> None:
    examples = (
        [{"action": "BUY", "id": i} for i in range(10)]
        + [{"action": "SELL", "id": i} for i in range(8)]
        + [{"action": "HOLD", "id": i} for i in range(200)]
    )
    balanced = balance_examples(examples, max_hold_ratio=1.2, seed=42)
    counts = {a: sum(1 for x in balanced if x["action"] == a) for a in ("BUY", "SELL", "HOLD")}
    assert counts["BUY"] == 10
    assert counts["SELL"] == 8
    assert counts["HOLD"] == 12


def test_register_checkpoint_upserts_and_activates(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    adapter_dir = tmp_path / "adapters" / "qwen3-0.6b-sft-v1"
    adapter_dir.mkdir(parents=True)
    report_path = tmp_path / "eval_report.json"
    report_path.write_text(json.dumps({"summary": {"valid_json_rate_pct": 99.5}}), encoding="utf-8")

    res = register_checkpoint(
        db_path=db_path,
        name="qwen3-0.6b-sft-v1",
        base_model="Qwen/Qwen3-0.6B",
        adapter_path=adapter_dir,
        training_type="sft",
        eval_report_path=report_path,
        activate=True,
    )
    assert res["name"] == "qwen3-0.6b-sft-v1"
    assert res["has_metrics"] is True

    # Verify SQLite contents directly
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT name, base_model, training_type, is_active, metrics_json FROM model_versions WHERE name = ?",
        ("qwen3-0.6b-sft-v1",),
    ).fetchone()
    conn.close()
    assert row is not None
    assert row[0] == "qwen3-0.6b-sft-v1"
    assert row[1] == "Qwen/Qwen3-0.6B"
    assert row[2] == "sft"
    assert row[3] == 1
    assert json.loads(row[4])["summary"]["valid_json_rate_pct"] == 99.5
