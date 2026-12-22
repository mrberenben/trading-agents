"""Unit tests for deterministic offline backtester, baselines, and SFT trainer helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml.eval.backtest import (
    BacktestConfig,
    SpotBacktestEngine,
    compute_metrics,
    parse_decision_json,
    resolve_test_slice_indices,
    run_buy_and_hold_baseline,
    run_ema_crossover_baseline,
    run_llm_backtest,
)
from ml.features.indicators import compute_indicators_df
from ml.models.base import BaseTradingModel, ModelOutput
from ml.training.train_sft import (
    build_lora_config,
    format_prompt_completion_rows,
    load_sft_config,
)


class _DummyTradingModel(BaseTradingModel):
    """Deterministic stub model emitting a programmed sequence of raw outputs."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._idx = 0
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def base_model_id(self) -> str | None:
        return "dummy-base"

    @property
    def adapter_path(self) -> str | None:
        return None

    @property
    def device(self) -> str:
        return "cpu"

    def load(self, base_model: str, adapter_path: str | None = None) -> None:
        self._loaded = True

    def predict(
        self,
        state_prompt: str | list[dict[str, str]],
        enable_thinking: bool = False,
        max_new_tokens: int | None = None,
    ) -> ModelOutput:
        raw = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        return ModelOutput(
            raw_output=raw,
            thinking_text=None,
            content_text=raw,
            latency_ms=12.5,
            tokens_generated=24,
            prompt_text="",
            model_name="dummy",
            adapter_path=None,
        )

    def unload(self) -> None:
        self._loaded = False


def _make_price_df(prices: list[float]) -> pd.DataFrame:
    n = len(prices)
    arr = np.asarray(prices, dtype=np.float64)
    open_times = np.arange(n, dtype=np.int64) * 900_000 + 1_700_000_000_000
    raw = pd.DataFrame(
        {
            "open_time_ms": open_times,
            "close_time_ms": open_times + 899_999,
            "open": arr,
            "high": arr * 1.005,
            "low": arr * 0.995,
            "close": arr,
            "volume": np.full(n, 50.0),
            "taker_buy_base_vol": np.full(n, 28.0),
        }
    )
    ind = compute_indicators_df(raw)
    ind["open_time_ms"] = raw["open_time_ms"].to_numpy()
    ind["taker_buy_base_vol"] = raw["taker_buy_base_vol"].to_numpy()
    return ind


def test_parse_decision_json_variants() -> None:
    valid_raw = '<think>check rsi</think>\n{"action":"buy","size_pct":0.3,"confidence":0.8,"reason":"Momentum"}'
    parsed, ok, err = parse_decision_json(valid_raw)
    assert ok and err is None
    assert parsed is not None
    assert parsed["action"] == "BUY"
    assert parsed["size_pct"] == pytest.approx(0.3)

    fenced = '```json\n{"action":"HOLD","size_pct":0.0,"confidence":0.6,"reason":"Wait"}\n```'
    parsed2, ok2, _ = parse_decision_json(fenced)
    assert ok2 and parsed2 is not None and parsed2["action"] == "HOLD"

    _, ok3, err3 = parse_decision_json("not json at all")
    assert not ok3 and err3 == "no_json_object_found"

    _, ok4, err4 = parse_decision_json('{"action":"SHORT","size_pct":0.5,"confidence":0.5,"reason":"x"}')
    assert not ok4 and err4 is not None and "invalid_action" in err4


def test_spot_backtest_engine_exact_pnl_and_guardrails() -> None:
    cfg = BacktestConfig(
        initial_capital=10_000.0,
        fee_rate=0.001,
        slippage_bps=0.0,
        half_spread_bps=0.0,
        cooldown_bars=1,
    )
    engine = SpotBacktestEngine(cfg)

    # SELL when flat is blocked -> HOLD
    assert engine.apply_decision(price=100.0, action="SELL", size_pct=0.5) == "HOLD"
    assert engine.cash_usdt == pytest.approx(10_000.0)

    # BUY 50% -> spend 5000, fee = 5, qty = 4995 / 100 = 49.95
    assert engine.apply_decision(price=100.0, action="BUY", size_pct=0.5) == "BUY"
    assert engine.cash_usdt == pytest.approx(5_000.0)
    assert engine.pos_qty == pytest.approx(49.95)
    assert engine.avg_entry_price == pytest.approx(100.0)

    # Immediate flip SELL on next bar blocked by cooldown_bars=1
    assert engine.apply_decision(price=120.0, action="SELL", size_pct=0.5) == "HOLD"

    # After 1 HOLD bar, SELL 50% at 120.0
    assert engine.apply_decision(price=120.0, action="SELL", size_pct=0.5) == "SELL"
    sold_qty = 49.95 * 0.5
    gross = sold_qty * 120.0
    fee = gross * 0.001
    expected_rpnl = (120.0 - 100.0) * sold_qty - fee
    assert engine.realized_pnl == pytest.approx(expected_rpnl)
    assert engine.win_count == 1
    assert engine.closed_trade_count == 1

    metrics = compute_metrics(engine, timeframe="15m", buy_and_hold_return_pct=20.0)
    assert metrics["win_rate_pct"] == 100.0
    assert metrics["trade_count"] == 2
    assert metrics["valid_json_rate_pct"] == 100.0
    assert metrics["final_equity"] > 10_000.0


def test_baselines_and_llm_backtest_with_invalid_json_fallback() -> None:
    # Construct a price wave that crosses EMA9/21 both up and down
    t = np.arange(160, dtype=np.float64)
    prices = list(100.0 + 15.0 * np.sin(t / 10.0) + 0.15 * t)
    ind_df = _make_price_df(prices)

    start_idx, end_idx = resolve_test_slice_indices(ind_df, test_ratio=0.25)
    assert start_idx == 120 and end_idx == 160

    bh = run_buy_and_hold_baseline(ind_df, start_idx, end_idx, timeframe="15m")
    assert bh["trade_count"] == 1
    assert bh["valid_json_rate_pct"] == 100.0

    ema = run_ema_crossover_baseline(
        ind_df,
        start_idx,
        end_idx,
        timeframe="15m",
        buy_and_hold_return_pct=bh["total_return_pct"],
    )
    assert ema["valid_json_rate_pct"] == 100.0

    # 3 valid JSON responses + 1 malformed response -> 75% valid JSON rate, zero crash
    stub = _DummyTradingModel(
        responses=[
            json.dumps({"action": "BUY", "size_pct": 0.3, "confidence": 0.8, "reason": "Up"}),
            json.dumps({"action": "HOLD", "size_pct": 0.0, "confidence": 0.6, "reason": "Hold"}),
            json.dumps({"action": "SELL", "size_pct": 0.5, "confidence": 0.75, "reason": "Trim"}),
            "MALFORMED NON-JSON OUTPUT",
        ]
    )
    llm_metrics = run_llm_backtest(
        model=stub,
        ind_df=ind_df,
        symbol="BTCUSDT",
        timeframe="15m",
        test_start_idx=start_idx,
        test_end_idx=end_idx,
        buy_and_hold_return_pct=bh["total_return_pct"],
        decision_stride=2,
    )
    assert llm_metrics["decision_count"] == 20
    assert llm_metrics["valid_json_rate_pct"] == pytest.approx(75.0)
    assert llm_metrics["trade_count"] >= 2
    assert llm_metrics["avg_latency_ms"] == pytest.approx(12.5)


def test_sft_config_and_prompt_completion_formatter() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "qwen3_0.6b_sft.yaml"
    cfg = load_sft_config(cfg_path)
    assert cfg["base_model"] == "Qwen/Qwen3-0.6B"
    assert cfg["checkpoint_name"] == "qwen3-0.6b-sft-v1"

    lora = build_lora_config(cfg["lora"])
    assert lora.r == 16
    assert lora.lora_alpha == 32

    class _FakeTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            parts = [f"<{m['role']}>{m['content']}" for m in messages]
            suffix = "<assistant><think>\n\n</think>\n\n" if not enable_thinking else "<assistant>"
            return "".join(parts) + suffix

    rows: list[dict[str, Any]] = [
        {
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "STATE:{}"},
                {"role": "assistant", "content": '{"action":"HOLD","size_pct":0.0}'},
            ]
        }
    ]
    formatted = format_prompt_completion_rows(rows, _FakeTokenizer(), enable_thinking=False)
    assert len(formatted) == 1
    assert formatted[0]["prompt"].endswith("<think>\n\n</think>\n\n")
    assert formatted[0]["completion"] == '{"action":"HOLD","size_pct":0.0}'


def test_parse_decision_json_accepts_futures_and_legacy_actions() -> None:
    parsed, valid, err = parse_decision_json(
        '{"action":"OPEN_SHORT","size_pct":0.25,"leverage":50,"tp_pct":0.3,"sl_pct":0.2,"confidence":0.8,"reason":"rejection"}'
    )
    assert valid is True and err is None and parsed is not None
    assert parsed["action"] == "OPEN_SHORT"
    assert parsed["leverage"] == 50
    assert parsed["tp_pct"] == pytest.approx(0.3)
    assert parsed["sl_pct"] == pytest.approx(0.2)

    legacy, l_valid, l_err = parse_decision_json(
        '{"action":"BUY","size_pct":0.2,"confidence":0.7,"reason":"dip"}'
    )
    assert l_valid is True and l_err is None and legacy is not None
    assert legacy["action"] == "BUY"


def test_spot_backtest_engine_executes_leveraged_action_aliases() -> None:
    """Important #6: SpotBacktestEngine maps OPEN_LONG->BUY and CLOSE/OPEN_SHORT->SELL cleanly."""
    eng = SpotBacktestEngine(BacktestConfig(cooldown_bars=0))
    res_open = eng.apply_decision(price=100.0, action="OPEN_LONG", size_pct=0.30, valid_json=True)
    assert res_open == "BUY"
    qty_after_open = eng.pos_qty
    assert qty_after_open > 0
    res_close = eng.apply_decision(price=105.0, action="CLOSE", size_pct=1.0, valid_json=True)
    assert res_close == "SELL"
    assert eng.pos_qty < qty_after_open
    assert eng.closed_trade_count == 1
