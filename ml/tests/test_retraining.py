"""Unit tests for M5 sim-log exporter, DPO formatting, and retrain CLI validation."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from ml.data.export_sim_logs import (
    ExportConfig,
    build_retraining_datasets,
    export_sim_logs,
    load_and_score_decisions,
)
from ml.eval.backtest import parse_decision_json
from ml.training.retrain_from_logs import sanitize_checkpoint_name
from ml.training.train_dpo import format_dpo_preference_rows, load_dpo_config


def _make_state(price: float, cash_pct: float = 1.0, pos_pct: float = 0.0) -> dict[str, Any]:
    return {
        "symbol": "BTCUSDT",
        "tf": "5m",
        "price": price,
        "returns_pct": {"1bar": 0.12, "3bar": 0.35, "12bar": 0.8, "48bar": 1.2},
        "indicators": {
            "ema_9_dist_pct": 0.15,
            "ema_21_dist_pct": 0.25,
            "ema_50_dist_pct": 0.40,
            "rsi_14": 54.0,
            "macd_hist": 12.5,
            "atr_14_pct": 0.28,
            "bb_pos": 0.58,
            "vol_zscore_20": 0.9,
        },
        "orderbook": {"spread_bps": 0.8, "imbalance_top10": 0.18},
        "portfolio": {
            "cash_pct": cash_pct,
            "position_pct": pos_pct,
            "unrealized_pnl_pct": 0.0,
            "bars_in_position": 0 if pos_pct == 0.0 else 2,
            "last_action": "HOLD",
        },
        "recent_candles": [
            {"o": price - 50, "h": price + 20, "l": price - 80, "c": price, "v_rel": 1.1}
        ],
    }


def _seed_sim_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            state_json TEXT NOT NULL,
            prompt_text TEXT NOT NULL,
            thinking_text TEXT,
            raw_output TEXT NOT NULL,
            action TEXT NOT NULL,
            size_pct REAL NOT NULL,
            confidence REAL NOT NULL,
            valid_json INTEGER NOT NULL,
            latency_ms REAL NOT NULL,
            executed_order_id INTEGER
        );
        CREATE TABLE trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            order_id INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            qty REAL NOT NULL,
            price REAL NOT NULL,
            fee_usdt REAL NOT NULL,
            realized_pnl REAL NOT NULL,
            executed_at TEXT NOT NULL
        );
        """
    )

    # Run 1:
    # d1: BUY at 50,000 -> price rallies to 51,000 (+2%) -> profitable BUY
    # d2: BUY at 51,000 -> price drops to 49,000 (-3.9%) -> losing BUY (should become DPO pair)
    # d3: Invalid JSON while flat -> reward=-1.0 (must become DPO pair, never raw SFT)
    # d4: HOLD at 49,000 while flat -> price drops further to 48,500 -> good HOLD (avoided loss)
    # d5: SELL at 49,500 while holding -> profitable realized PnL
    rows = [
        (
            1,
            "BTCUSDT",
            "2026-12-20T00:00:00Z",
            json.dumps(_make_state(50000.0, 1.0, 0.0)),
            "p1",
            None,
            json.dumps(
                {"action": "BUY", "size_pct": 0.30, "confidence": 0.78, "reason": "Bullish EMA."}
            ),
            "BUY",
            0.30,
            0.78,
            1,
            120.0,
            101,
        ),
        (
            1,
            "BTCUSDT",
            "2026-12-20T00:05:00Z",
            json.dumps(_make_state(51000.0, 0.70, 0.30)),
            "p2",
            None,
            json.dumps(
                {"action": "BUY", "size_pct": 0.30, "confidence": 0.65, "reason": "Chasing top."}
            ),
            "BUY",
            0.30,
            0.65,
            1,
            115.0,
            102,
        ),
        (
            1,
            "BTCUSDT",
            "2026-12-20T00:10:00Z",
            json.dumps(_make_state(49000.0, 1.0, 0.0)),
            "p3",
            None,
            "NOT VALID JSON AT ALL",
            "HOLD",
            0.0,
            0.0,
            0,
            150.0,
            None,
        ),
        (
            1,
            "BTCUSDT",
            "2026-12-20T00:15:00Z",
            json.dumps(_make_state(49000.0, 1.0, 0.0)),
            "p4",
            None,
            json.dumps(
                {"action": "HOLD", "size_pct": 0.0, "confidence": 0.70, "reason": "Downtrend."}
            ),
            "HOLD",
            0.0,
            0.70,
            1,
            110.0,
            None,
        ),
        (
            1,
            "BTCUSDT",
            "2026-12-20T00:20:00Z",
            json.dumps(_make_state(48500.0, 0.50, 0.50)),
            "p5",
            None,
            json.dumps(
                {"action": "SELL", "size_pct": 0.50, "confidence": 0.80, "reason": "Cut risk."}
            ),
            "SELL",
            0.50,
            0.80,
            1,
            105.0,
            103,
        ),
    ]
    conn.executemany(
        """
        INSERT INTO decisions
            (run_id, symbol, timestamp, state_json, prompt_text, thinking_text,
             raw_output, action, size_pct, confidence, valid_json, latency_ms, executed_order_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.executemany(
        """
        INSERT INTO trades
            (run_id, order_id, symbol, side, qty, price, fee_usdt, realized_pnl, executed_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (1, 101, "BTCUSDT", "BUY", 0.06, 50000.0, 3.0, 0.0, "2026-12-20T00:00:00Z"),
            (1, 102, "BTCUSDT", "BUY", 0.04, 51000.0, 2.04, 0.0, "2026-12-20T00:05:00Z"),
            (1, 103, "BTCUSDT", "SELL", 0.05, 51500.0, 2.57, 72.43, "2026-12-20T00:20:00Z"),
        ],
    )
    conn.commit()
    conn.close()


def test_load_and_score_decisions_attribution_and_spot_rules(tmp_path: Path) -> None:
    db_path = tmp_path / "sim.db"
    _seed_sim_db(db_path)

    scored = load_and_score_decisions(db_path=db_path, run_ids=[1], cfg=ExportConfig(horizon_steps=2))
    assert len(scored) == 5

    # d1: BUY at 50k realized at 51.5k sell -> positive reward
    assert scored[0].actual_action == "BUY"
    assert scored[0].valid_json is True
    assert scored[0].reward > 0.0

    # d3: invalid JSON must always receive -1.0 reward and spot-legal hindsight action (never SELL when flat)
    assert scored[2].valid_json is False
    assert scored[2].reward == -1.0
    assert scored[2].hindsight_action in ("BUY", "HOLD")

    # Every flat decision must never pick SELL as hindsight action
    for item in scored:
        if item.state["portfolio"]["position_pct"] < 0.01:
            assert item.hindsight_action != "SELL"


def test_export_sim_logs_builds_sft_replay_and_dpo_pairs(tmp_path: Path) -> None:
    db_path = tmp_path / "sim.db"
    _seed_sim_db(db_path)

    # Create a tiny synthetic replay pool mimicking data/datasets/sft_v1/train.jsonl
    replay_train = tmp_path / "replay_train.jsonl"
    replay_val = tmp_path / "replay_val.jsonl"
    sample_state = _make_state(60000.0, 1.0, 0.0)
    replay_row = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": json.dumps(sample_state)},
            {
                "role": "assistant",
                "content": json.dumps(
                    {"action": "BUY", "size_pct": 0.25, "confidence": 0.75, "reason": "Trend up."}
                ),
            },
        ]
    }
    replay_train.write_text("\n".join(json.dumps(replay_row) for _ in range(30)), encoding="utf-8")
    replay_val.write_text("\n".join(json.dumps(replay_row) for _ in range(8)), encoding="utf-8")

    out_dir = tmp_path / "retrain_v2"
    summary = export_sim_logs(
        db_path=db_path,
        output_dir=out_dir,
        run_ids=[1],
        replay_train_path=replay_train,
        replay_val_path=replay_val,
        cfg=ExportConfig(horizon_steps=2, replay_ratio=0.40, min_dpo_pairs=8),
    )

    assert summary["scored_decisions"] == 5
    assert summary["sft_train_total"] > 0
    assert summary["replay_sft_train_examples"] > 0
    assert summary["dpo_train_total"] > 0
    assert (out_dir / "sft_train.jsonl").exists()
    assert (out_dir / "dpo_train.jsonl").exists()
    assert (out_dir / "metadata.json").exists()

    # Validate every DPO chosen completion is strict valid JSON and differs from rejected
    dpo_lines = [
        json.loads(line)
        for line in (out_dir / "dpo_train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(dpo_lines) >= 1
    for pair in dpo_lines:
        parsed, ok, err = parse_decision_json(pair["chosen"])
        assert ok is True, f"Chosen completion must be valid JSON, got error: {err}"
        assert parsed is not None
        assert pair["chosen"] != pair["rejected"]


def test_format_dpo_preference_rows_and_config() -> None:
    class _StubTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            return f"PROMPT({len(messages)},think={enable_thinking})"

    rows = [
        {
            "prompt_messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "{}"},
            ],
            "chosen": '{"action":"HOLD","size_pct":0.0,"confidence":0.7,"reason":"Flat."}',
            "rejected": "BROKEN",
        },
        # Identical chosen/rejected must be skipped
        {
            "prompt_messages": [{"role": "user", "content": "{}"}],
            "chosen": "same",
            "rejected": "same",
        },
    ]
    formatted = format_dpo_preference_rows(rows, _StubTokenizer(), enable_thinking=False)
    assert len(formatted) == 1
    assert formatted[0]["prompt"] == "PROMPT(2,think=False)"
    assert formatted[0]["rejected"] == "BROKEN"

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "qwen3_0.6b_dpo.yaml"
    cfg = load_dpo_config(cfg_path)
    assert cfg["training_type"] == "dpo"
    assert cfg["training"]["beta"] == pytest.approx(0.1)


def test_sanitize_checkpoint_name() -> None:
    assert sanitize_checkpoint_name("qwen3-0.6b-sft-v2") == "qwen3-0.6b-sft-v2"
    with pytest.raises(ValueError):
        sanitize_checkpoint_name("../escape")
    with pytest.raises(ValueError):
        sanitize_checkpoint_name("bad name with spaces")


def test_build_retraining_datasets_handles_empty_sim_gracefully(tmp_path: Path) -> None:
    out_dir = tmp_path / "empty_retrain"
    summary = build_retraining_datasets(scored=[], output_dir=out_dir)
    assert summary["scored_decisions"] == 0
    assert summary["sft_train_total"] == 0
    assert summary["dpo_train_total"] == 0
