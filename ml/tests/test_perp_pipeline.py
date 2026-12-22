"""Tests for 4-class leveraged perp dataset builder, mixed-thinking SFT/DPO formatting, PerpBacktestEngine, and perp log retraining."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.alpha.lgbm_signal import train_alpha_model
from ml.training.train_dpo import format_dpo_preference_rows
from ml.training.train_sft import format_prompt_completion_rows


def _make_wave_futures(n: int = 800, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_ts = 1_700_000_000_000
    t = np.arange(n, dtype=np.float64)
    trend = 0.018 * np.sin(2.0 * np.pi * t / 36.0)
    close = 60_000.0 * np.exp(trend + np.cumsum(rng.normal(0.0, 0.001, size=n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    wick = close * rng.uniform(0.0005, 0.0025, size=n)
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick
    vol = rng.uniform(80.0, 350.0, size=n)
    slope = np.gradient(trend)
    tbr = np.clip(0.5 + slope * 130.0 + rng.normal(0.0, 0.06, size=n), 0.1, 0.9)
    oi = 4_000_000_000.0 * (1.0 + 0.025 * np.sin(2.0 * np.pi * t / 50.0))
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
            "premium_close": slope * 0.1,
            "funding_rate": rng.normal(0.0001, 0.0001, size=n),
            "open_interest_usdt": oi,
            "top_acc_ls_ratio": np.clip(1.1 + slope * 80.0, 0.5, 2.5),
            "top_pos_ls_ratio": np.clip(1.2 + slope * 150.0, 0.5, 3.0),
            "global_ls_ratio": np.clip(1.1 - slope * 60.0, 0.5, 2.5),
            "taker_ls_ratio": np.clip(1.0 + slope * 100.0, 0.5, 2.5),
            "depth_imb_1pct": np.clip(slope * 200.0, -1.0, 1.0),
            "depth_imb_2pct": np.clip(slope * 180.0, -1.0, 1.0),
        }
    )


def _extract_json_from_completion(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return json.loads(cleaned)


def test_build_perp_dataset_4class_balanced_no_pyramid_and_dpo(tmp_path: Path) -> None:
    from ml.data.build_perp_dataset import build_perp_dataset

    futures_dir = tmp_path / "futures"
    alpha_dir = tmp_path / "alpha"
    out_dir = tmp_path / "perp_sft_v1"
    futures_dir.mkdir(parents=True, exist_ok=True)
    _make_wave_futures(900).to_parquet(futures_dir / "BTCUSDT_5m.parquet", index=False)

    train_alpha_model(futures_dir, alpha_dir, symbols=["BTCUSDT"], intervals=["5m"], n_oof_blocks=4)
    meta = build_perp_dataset(
        futures_dir=futures_dir,
        oof_dir=alpha_dir / "oof_predictions",
        output_dir=out_dir,
        symbols=["BTCUSDT"],
        intervals=["5m"],
        max_train_samples=400,
        max_val_samples=100,
        thinking_ratio=0.40,
        seed=42,
    )

    for fname in ("train.jsonl", "val.jsonl", "test.jsonl", "dpo_train.jsonl", "dpo_val.jsonl", "metadata.json"):
        assert (out_dir / fname).exists(), f"Missing {fname}"

    train_rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(train_rows) >= 60

    actions: set[str] = set()
    think_count = 0
    fast_count = 0
    for row in train_rows:
        assert "enable_thinking" in row
        user_msg = row["messages"][1]["content"]
        state_json = user_msg.split("STATE:", 1)[1].split("\n", 1)[0]
        state = json.loads(state_json)
        side = state["p"]["side"]

        completion = row["messages"][2]["content"]
        dec = _extract_json_from_completion(completion)
        act = dec["action"]
        actions.add(act)

        # Zero same-side pyramiding targets
        if side == "LONG":
            assert act != "OPEN_LONG"
        if side == "SHORT":
            assert act != "OPEN_SHORT"
        if side == "FLAT":
            assert act != "CLOSE"

        # Slim JSON on HOLD/CLOSE (no leverage/tp_pct/sl_pct)
        if act in ("HOLD", "CLOSE"):
            assert "leverage" not in dec
            assert "tp_pct" not in dec
            assert "sl_pct" not in dec
            if act == "HOLD":
                assert dec["size_pct"] == 0.0

        # Mixed thinking ratio checks
        if row["enable_thinking"]:
            think_count += 1
            m = re.match(r"^<think>(.*?)</think>\n\n\{", completion, flags=re.DOTALL)
            assert m is not None, f"Expected <think>...</think>\\n\\nJSON, got: {completion}"
            assert len(m.group(1).split()) <= 32
        else:
            fast_count += 1
            assert "<think>" not in completion

    assert actions == {"OPEN_LONG", "OPEN_SHORT", "CLOSE", "HOLD"}
    assert think_count > 0 and fast_count > 0
    assert meta["train_action_counts"]["OPEN_LONG"] > 0
    assert meta["train_action_counts"]["OPEN_SHORT"] > 0
    assert meta["train_action_counts"]["CLOSE"] > 0
    assert meta["train_action_counts"]["HOLD"] > 0

    dpo_rows = [json.loads(line) for line in (out_dir / "dpo_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(dpo_rows) >= 20
    for r in dpo_rows:
        assert r["chosen"] != r["rejected"]
        assert isinstance(r["prompt_messages"], list)


def test_per_row_enable_thinking_in_sft_and_dpo_formatters() -> None:
    class _StubTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            return f"THINK={int(enable_thinking)}|" + messages[-1]["content"]

    tok = _StubTokenizer()
    sft_rows = [
        {
            "enable_thinking": True,
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "<think>ok</think>\n\n{}"},
            ],
        },
        {
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "U2"},
                {"role": "assistant", "content": "{}"},
            ],
        },
        {
            # Legacy row without enable_thinking falls back to global default
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "U3"},
                {"role": "assistant", "content": "{}"},
            ],
        },
    ]
    out_sft = format_prompt_completion_rows(sft_rows, tok, enable_thinking=False)
    assert out_sft[0]["prompt"].startswith("THINK=1|")
    assert out_sft[1]["prompt"].startswith("THINK=0|")
    assert out_sft[2]["prompt"].startswith("THINK=0|")

    dpo_rows = [
        {
            "enable_thinking": True,
            "prompt_messages": [{"role": "user", "content": "D1"}],
            "chosen": "A",
            "rejected": "B",
        },
        {
            "enable_thinking": False,
            "prompt_messages": [{"role": "user", "content": "D2"}],
            "chosen": "A",
            "rejected": "B",
        },
    ]
    out_dpo = format_dpo_preference_rows(dpo_rows, tok, enable_thinking=False)
    assert out_dpo[0]["prompt"].startswith("THINK=1|")
    assert out_dpo[1]["prompt"].startswith("THINK=0|")


def test_perp_backtest_long_short_tp_sl_liquidation_and_no_pyramid() -> None:
    from ml.eval.perp_backtest import PerpBacktestConfig, PerpBacktestEngine

    cfg = PerpBacktestConfig(initial_capital=10_000.0, risk_managed=False, allow_pyramiding=False)
    eng = PerpBacktestEngine(cfg)

    # 1. Open LONG 25x at 100.0 with TP=1.0% (101.0), SL=0.5% (99.5)
    act1 = eng.apply_decision(
        price=100.0,
        high=100.2,
        low=99.8,
        action="OPEN_LONG",
        size_pct=0.25,
        leverage=25,
        tp_pct=1.0,
        sl_pct=0.5,
    )
    assert act1 == "OPEN_LONG"
    assert eng.side == "LONG"

    # 2. Same-side OPEN_LONG while already LONG must be converted to HOLD (no pyramiding!)
    act2 = eng.apply_decision(
        price=100.3,
        high=100.5,
        low=100.1,
        action="OPEN_LONG",
        size_pct=0.25,
        leverage=25,
    )
    assert act2 == "HOLD"
    assert eng.side == "LONG"

    # 3. TP hit on next bar wick (high=101.2 >= 101.0) -> closes profitably!
    eng.check_triggers(high=101.2, low=100.2)
    assert eng.side == "FLAT"
    assert eng.realized_pnl > 0.0
    assert eng.win_count == 1

    # 4. Open SHORT 20x at 100.0, then price drops to 98.0 -> manual CLOSE profits!
    eq_before_short = eng.cash_usdt
    act3 = eng.apply_decision(
        price=100.0,
        high=100.1,
        low=99.9,
        action="OPEN_SHORT",
        size_pct=0.25,
        leverage=20,
        tp_pct=3.0,
        sl_pct=1.5,
    )
    assert act3 == "OPEN_SHORT"
    assert eng.side == "SHORT"
    act4 = eng.apply_decision(price=98.0, high=98.5, low=97.8, action="CLOSE", size_pct=1.0)
    assert act4 == "CLOSE"
    assert eng.side == "FLAT"
    assert eng.cash_usdt > eq_before_short

    # 5. Liquidation priority over SL on extreme wick: 50x LONG at 100 -> liq ~98.4, SL=1.0% (99.0)
    # Extreme crash wick low=95.0 triggers LIQUIDATION before SL
    eng.apply_decision(
        price=100.0,
        high=100.1,
        low=99.9,
        action="OPEN_LONG",
        size_pct=0.20,
        leverage=50,
        tp_pct=2.0,
        sl_pct=1.0,
    )
    trig = eng.check_triggers(high=100.1, low=95.0)
    assert trig == "LIQUIDATION"
    assert eng.side == "FLAT"
    assert eng.liquidations == 1


def test_export_sim_logs_perp_scoring(tmp_path: Path) -> None:
    import sqlite3

    from ml.data.export_sim_logs import ExportConfig, export_sim_logs

    db_path = tmp_path / "sim_perp.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER, symbol TEXT, timestamp TEXT,
            state_json TEXT, raw_output TEXT, action TEXT,
            size_pct REAL, confidence REAL, valid_json INTEGER, executed_order_id INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER, order_id INTEGER, symbol TEXT, side TEXT,
            qty REAL, price REAL, fee_usdt REAL, realized_pnl REAL, executed_at TEXT
        )
        """
    )

    def _state(px: float, side: str, roe: float = 0.0, pk: float = 0.0) -> str:
        return json.dumps(
            {
                "sym": "BTCUSDT",
                "tf": "5m",
                "px": px,
                "r": {"1": 0.1, "3": 0.2, "12": -0.1},
                "ind": {"e9": 0.1, "e21": 0.2, "rsi": 55.0, "atr": 0.3, "bb": 0.5, "vz": 0.4},
                "d": {"oi5": 0.2, "oi15": 0.3, "fnd": 1.0, "bas": 1.0, "cvd": -1.2, "wrd": -0.2, "db1": -0.2, "la": 2.0, "lb": 1.0, "ls": -0.3, "htf": -1},
                "a": {"pl": 0.20, "ps": 0.62, "eb": -12.0},
                "p": {"side": side, "c": 0.75 if side != "FLAT" else 1.0, "m": 0.25 if side != "FLAT" else 0.0, "roe": roe, "pk": pk, "lev": 25, "b": 3, "la": "OPEN_LONG"},
                "rk": {"m": 1, "pr": "BALA", "lv": 25},
            }
        )

    # Row 1: FLAT at 100.0, price drops to 98.0 -> model wrongly opened LONG (should be OPEN_SHORT!)
    # Row 2: LONG at 99.5, price drops to 98.0 -> model spammed OPEN_LONG again (pyramid! should be CLOSE!)
    # Row 3: LONG at 99.0 with roe=14%, pk=18%, price drops to 98.0 -> model HELD (should be CLOSE!)
    # Row 4: FLAT at 98.0 -> model opened SHORT, price drops to 96.5 -> great OPEN_SHORT!
    # Row 5: SHORT at 96.5 -> tail mark
    rows = [
        (1, "BTCUSDT", "2026-12-22T00:00:00Z", _state(100.0, "FLAT"), '{"action":"OPEN_LONG","size_pct":0.25,"leverage":25,"confidence":0.7,"reason":"buying"}', "OPEN_LONG", 0.25, 0.7, 1, None),
        (1, "BTCUSDT", "2026-12-22T00:05:00Z", _state(99.5, "LONG", roe=-12.0, pk=2.0), '{"action":"OPEN_LONG","size_pct":0.25,"leverage":25,"confidence":0.7,"reason":"pyramid"}', "OPEN_LONG", 0.25, 0.7, 1, None),
        (1, "BTCUSDT", "2026-12-22T00:10:00Z", _state(99.0, "LONG", roe=10.0, pk=18.0), '{"action":"HOLD","size_pct":0.0,"confidence":0.6,"reason":"waiting"}', "HOLD", 0.0, 0.6, 1, None),
        (1, "BTCUSDT", "2026-12-22T00:15:00Z", _state(98.0, "FLAT"), '{"action":"OPEN_SHORT","size_pct":0.25,"leverage":25,"confidence":0.8,"reason":"shorting breakdown"}', "OPEN_SHORT", 0.25, 0.8, 1, None),
        (1, "BTCUSDT", "2026-12-22T00:20:00Z", _state(96.5, "SHORT", roe=35.0, pk=35.0), '{"action":"CLOSE","size_pct":1.0,"confidence":0.85,"reason":"lock profit"}', "CLOSE", 1.0, 0.85, 1, None),
    ]
    conn.executemany(
        "INSERT INTO decisions (run_id, symbol, timestamp, state_json, raw_output, action, size_pct, confidence, valid_json, executed_order_id) VALUES (?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()

    out_dir = tmp_path / "exported_perp"
    summary = export_sim_logs(
        db_path=db_path,
        output_dir=out_dir,
        cfg=ExportConfig(trading_mode="auto", horizon_steps=2, min_dpo_pairs=1),
    )
    assert summary["trading_mode"] == "perp"
    assert summary["scored_decisions"] == 5
    assert summary["sim_dpo_pairs"] >= 2

    dpo_rows = [json.loads(line) for line in (out_dir / "dpo_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    # Same-side pyramid (decision 2) must be rejected in favor of CLOSE
    pyr_pairs = [r for r in dpo_rows if r.get("meta", {}).get("decision_id") == 2]
    assert pyr_pairs and pyr_pairs[0]["meta"]["chosen_action"] == "CLOSE"
    assert pyr_pairs[0]["meta"]["rejected_action"] == "OPEN_LONG"


def test_review_fixes_symmetric_dpo_aligned_profiles_and_contrastive_replay(tmp_path: Path) -> None:
    """Regression tests for Critical #3, Important #4, and Important #5."""
    from ml.data.build_perp_dataset import _RISK_PROFILES, build_perp_dataset
    from ml.data.export_sim_logs import ExportConfig, build_retraining_datasets
    from ml.eval.perp_backtest import PerpBacktestConfig

    # Important #4: Risk profile codes & BALANCED TP/SL match backend RISK_PROFILES
    profile_codes = {p["profile"] for p in _RISK_PROFILES}
    assert profile_codes == {"SAFE", "MODE", "BALA", "HIGH", "EXTR"}
    pb_cfg = PerpBacktestConfig()
    assert pb_cfg.default_tp_pct == 0.40
    assert pb_cfg.default_sl_pct == 0.24

    # Critical #3: Symmetric DPO includes anti_pyramid_short and balanced rejected OPEN_LONG/OPEN_SHORT
    futures_dir = tmp_path / "futures"
    alpha_dir = tmp_path / "alpha"
    out_dir = tmp_path / "perp_sft_v1"
    futures_dir.mkdir(parents=True, exist_ok=True)
    _make_wave_futures(900, seed=11).to_parquet(futures_dir / "BTCUSDT_5m.parquet", index=False)
    train_alpha_model(futures_dir, alpha_dir, symbols=["BTCUSDT"], intervals=["5m"], n_oof_blocks=4)
    meta = build_perp_dataset(
        futures_dir=futures_dir,
        oof_dir=alpha_dir / "oof_predictions",
        output_dir=out_dir,
        symbols=["BTCUSDT"],
        intervals=["5m"],
        max_train_samples=400,
        max_val_samples=100,
        max_dpo_train=300,
        seed=42,
    )
    cats = meta["dpo_train_categories"]
    assert "anti_pyramid_short" in cats or "anti_pyramid_long" in cats
    dpo_rows = [json.loads(line) for line in (out_dir / "dpo_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rej_long = sum(1 for r in dpo_rows if json.loads(r["rejected"])["action"] == "OPEN_LONG")
    rej_short = sum(1 for r in dpo_rows if json.loads(r["rejected"])["action"] == "OPEN_SHORT")
    # Neither direction should be suppressed > 2x the other
    assert rej_short > 0 and rej_long > 0
    assert max(rej_long, rej_short) / max(1, min(rej_long, rej_short)) <= 2.2

    # Important #5: Contrastive replay in export_sim_logs strips STATE: and works on perp replay files
    replay_out = tmp_path / "retrain_replay"
    summary = build_retraining_datasets(
        scored=[],
        output_dir=replay_out,
        replay_train_path=out_dir / "train.jsonl",
        replay_val_path=out_dir / "val.jsonl",
        cfg=ExportConfig(trading_mode="perp", min_dpo_pairs=8),
    )
    assert summary["replay_dpo_pairs"] >= 8


