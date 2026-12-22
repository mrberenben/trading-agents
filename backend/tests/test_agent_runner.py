"""Unit & integration tests for AgentRunner decision loop, guardrails, and concurrency lock."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from ml.models.base import BaseTradingModel, ModelOutput
from ml.models.qwen3 import extract_thinking

from app.api.ws import WebSocketHub
from app.db.database import create_engine_and_sessionmaker, init_db
from app.db.models import Run
from app.engine.runner import AgentRunner
from app.main import create_app
from app.market.replay import ParquetReplayProvider
from app.runtime import AppRuntime
from app.schemas.market import Candle


class ScriptedMockModel(BaseTradingModel):
    """Deterministic in-memory model returning scripted outputs for runner tests."""

    def __init__(self, outputs: list[str], delay_sec: float = 0.0) -> None:
        self._outputs = list(outputs)
        self._delay_sec = delay_sec
        self._loaded = False
        self._base_model: str | None = None
        self._adapter_path: str | None = None
        self.call_count = 0
        self.active_calls = 0
        self.max_concurrent_calls = 0
        self._thread_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def base_model_id(self) -> str | None:
        return self._base_model

    @property
    def adapter_path(self) -> str | None:
        return self._adapter_path

    @property
    def device(self) -> str:
        return "cpu-mock"

    def load(self, base_model: str, adapter_path: str | None = None) -> None:
        self._base_model = base_model
        self._adapter_path = adapter_path
        self._loaded = True

    def predict(
        self,
        state_prompt: str | list[dict[str, str]],
        enable_thinking: bool = False,
        max_new_tokens: int | None = None,
    ) -> ModelOutput:
        with self._thread_lock:
            self.active_calls += 1
            self.max_concurrent_calls = max(self.max_concurrent_calls, self.active_calls)
            idx = min(self.call_count, len(self._outputs) - 1)
            self.call_count += 1
        try:
            if self._delay_sec > 0:
                time.sleep(self._delay_sec)
            raw = self._outputs[idx]
            thinking, content = extract_thinking(raw)
            prompt_str = (
                state_prompt if isinstance(state_prompt, str) else str(state_prompt[-1]["content"])
            )
            return ModelOutput(
                raw_output=raw,
                thinking_text=thinking if enable_thinking else None,
                content_text=content,
                latency_ms=12.5,
                tokens_generated=18,
                prompt_text=prompt_str,
                model_name=self._base_model or "mock",
                adapter_path=self._adapter_path,
            )
        finally:
            with self._thread_lock:
                self.active_calls -= 1

    def unload(self) -> None:
        self._loaded = False


def _sample_candles(symbol: str = "BTCUSDT", n: int = 40) -> list[Candle]:
    return [
        Candle(
            symbol=symbol,
            interval="1m",
            open_time_ms=1730000000000 + i * 60_000,
            close_time_ms=1730000059999 + i * 60_000,
            open=80_000.0 + i * 25.0,
            high=80_060.0 + i * 25.0,
            low=79_960.0 + i * 25.0,
            close=80_040.0 + i * 25.0,
            volume=15.0 + (i % 5),
            quote_volume=1_200_000.0,
            taker_buy_base_vol=8.0,
            is_closed=True,
        )
        for i in range(n)
    ]


@pytest.mark.asyncio
async def test_runner_executes_buy_logs_think_and_handles_malformed_json(tmp_path: Path) -> None:
    """Runner executes valid BUY, stores <think>, and falls back to HOLD on malformed JSON."""
    db_url = f"sqlite+aiosqlite:///{(tmp_path / 'runner.db').as_posix()}"
    engine, session_factory = create_engine_and_sessionmaker(db_url)
    await init_db(engine, session_factory)

    replay = ParquetReplayProvider(
        historical_dir=tmp_path,
        symbols=["BTCUSDT"],
        interval="1m",
        preloaded_candles={"BTCUSDT": _sample_candles("BTCUSDT", 40)},
    )
    runtime = AppRuntime(market_provider=replay)
    ws_hub = WebSocketHub()

    mock_model = ScriptedMockModel(
        outputs=[
            # 1. Valid BUY with <think> reasoning trace
            (
                "<think>EMA9 above EMA21 with healthy RSI 58.</think>\n"
                '{"action":"BUY","size_pct":0.25,"confidence":0.82,"reason":"Bullish momentum"}'
            ),
            # 2. Malformed garbage output -> MUST fall back to HOLD without crashing
            "I think maybe buy? oops not json {{{",
            # 3. Truncated <think> with no JSON -> MUST fall back to HOLD
            "<think>Still thinking about volatility and spread...",
            # 4. Valid SELL after cooldown -> executes cleanly
            '{"action":"SELL","size_pct":0.50,"confidence":0.75,"reason":"Take partial profit"}',
        ]
    )

    runner = AgentRunner(
        runtime=runtime,
        ws_hub=ws_hub,
        session_factory_getter=lambda: session_factory,
        model_factory=lambda _base, _adapter: mock_model,
    )

    async with session_factory() as session:
        run = Run(
            symbol="BTCUSDT",
            timeframe="1m",
            thinking_enabled=True,
            initial_capital=10_000.0,
            status="RUNNING",
            feed_mode="replay",
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    # Step 1: BUY normalized to OPEN_LONG with <think>
    d1 = await runner.run_once(run_id)
    assert d1 is not None
    assert d1.action == "OPEN_LONG"
    assert d1.valid_json is True
    assert d1.leverage == 25
    assert d1.thinking_text == "EMA9 above EMA21 with healthy RSI 58."
    assert d1.executed_order_id is not None

    # Step 2: Malformed JSON -> HOLD fallback, loop continues cleanly
    d2 = await runner.run_once(run_id)
    assert d2 is not None
    assert d2.action == "HOLD"
    assert d2.valid_json is False
    assert d2.size_pct == 0.0
    assert d2.executed_order_id is None

    # Step 3: Truncated <think> -> HOLD fallback, captures thinking trace
    d3 = await runner.run_once(run_id)
    assert d3 is not None
    assert d3.action == "HOLD"
    assert d3.valid_json is False
    assert d3.thinking_text == "Still thinking about volatility and spread..."
    assert d3.executed_order_id is None

    # Step 4: SELL while LONG normalizes cleanly to CLOSE
    d4 = await runner.run_once(run_id)
    assert d4 is not None
    assert d4.action == "CLOSE"
    assert d4.valid_json is True
    assert d4.executed_order_id is not None

    await runner.stop(unload_model=True)
    assert mock_model.is_loaded is False
    await engine.dispose()


@pytest.mark.asyncio
async def test_runner_single_inference_lock_serializes_calls(tmp_path: Path) -> None:
    """ADR-06: Concurrent run_once invocations never overlap model inference."""
    db_url = f"sqlite+aiosqlite:///{(tmp_path / 'lock.db').as_posix()}"
    engine, session_factory = create_engine_and_sessionmaker(db_url)
    await init_db(engine, session_factory)

    replay = ParquetReplayProvider(
        historical_dir=tmp_path,
        symbols=["BTCUSDT"],
        interval="1m",
        preloaded_candles={"BTCUSDT": _sample_candles("BTCUSDT", 30)},
    )
    runtime = AppRuntime(market_provider=replay)
    ws_hub = WebSocketHub()

    mock_model = ScriptedMockModel(
        outputs=['{"action":"HOLD","size_pct":0.0,"confidence":0.5,"reason":"Flat"}'],
        delay_sec=0.05,
    )
    runner = AgentRunner(
        runtime=runtime,
        ws_hub=ws_hub,
        session_factory_getter=lambda: session_factory,
        model_factory=lambda _base, _adapter: mock_model,
    )

    async with session_factory() as session:
        run = Run(
            symbol="BTCUSDT",
            timeframe="1m",
            thinking_enabled=False,
            initial_capital=10_000.0,
            status="RUNNING",
            feed_mode="replay",
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    res_a, res_b = await asyncio.gather(runner.run_once(run_id), runner.run_once(run_id))
    assert res_a is not None and res_b is not None
    assert mock_model.call_count == 2
    assert mock_model.max_concurrent_calls == 1

    await runner.stop(unload_model=True)
    await engine.dispose()


def test_agent_start_streams_autonomous_decisions_via_api_and_ws(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Starting an agent via REST triggers autonomous decisions persisted to DB and WS."""
    from app import config, main
    from app.db import database

    db_path = tmp_path / "runner_api.db"
    db_url = f"sqlite+aiosqlite:///{db_path.as_posix()}"
    test_engine, test_sessions = create_engine_and_sessionmaker(db_url)

    monkeypatch.setattr(config.settings, "database_url", db_url)
    monkeypatch.setattr(database, "engine", test_engine)
    monkeypatch.setattr(database, "async_session_factory", test_sessions)
    monkeypatch.setattr(main, "init_db", lambda: init_db(test_engine, test_sessions))

    async def override_get_db():
        async with test_sessions() as session:
            yield session

    replay = ParquetReplayProvider(
        historical_dir=tmp_path,
        symbols=["BTCUSDT"],
        interval="1m",
        speed_multiplier=20.0,
        base_step_interval_sec=0.5,
        preloaded_candles={"BTCUSDT": _sample_candles("BTCUSDT", 30)},
    )
    mock_model = ScriptedMockModel(
        outputs=[
            (
                "<think>Testing live autonomous tick.</think>"
                '{"action":"BUY","size_pct":0.20,"confidence":0.77,"reason":"Live tick entry"}'
            )
        ]
    )

    app = create_app(
        market_provider=replay,
        start_market_stream=True,
        model_factory=lambda _b, _a: mock_model,
        enable_agent_runner=True,
    )
    app.dependency_overrides[database.get_db] = override_get_db

    with TestClient(app) as client:
        start_resp = client.post(
            "/api/v1/agent/start",
            json={
                "symbol": "BTCUSDT",
                "timeframe": "1m",
                "decision_interval_sec": 30,
                "thinking_enabled": True,
                "initial_capital": 10000.0,
            },
        )
        assert start_resp.status_code == 200
        body = start_resp.json()
        assert body["mode"] == "autonomous"
        run_id = body["run"]["id"]

        # Wait briefly for the immediate background tick to persist its decision
        decisions: list[dict[str, Any]] = []
        for _ in range(30):
            dec_resp = client.get(f"/api/v1/runs/{run_id}/decisions")
            assert dec_resp.status_code == 200
            decisions = dec_resp.json()["items"]
            if decisions:
                break
            time.sleep(0.05)

        assert len(decisions) >= 1
        assert decisions[0]["action"] == "OPEN_LONG"
        assert decisions[0]["valid_json"] is True
        assert decisions[0]["leverage"] == 25
        assert decisions[0]["thinking_text"] == "Testing live autonomous tick."
        assert decisions[0]["executed_order_id"] is not None

        # Live config update applies interval, thinking, risk toggle, and slider immediately
        cfg_resp = client.patch(
            "/api/v1/agent/config",
            json={
                "decision_interval_sec": 15,
                "thinking_enabled": False,
                "risk_profile": "HIGH_RISK",
                "leverage": 50,
            },
        )
        assert cfg_resp.status_code == 200
        cfg_body = cfg_resp.json()
        assert cfg_body["decision_interval_sec"] == 15
        assert cfg_body["run"]["id"] == run_id
        assert cfg_body["run"]["thinking_enabled"] is False
        assert cfg_body["run"]["risk_profile"] == "HIGH_RISK"
        assert cfg_body["run"]["leverage"] == 50

        # Toggle Risk Control OFF (AI Full Control) live
        off_resp = client.patch(
            "/api/v1/agent/config",
            json={"risk_control_enabled": False},
        )
        assert off_resp.status_code == 200
        assert off_resp.json()["run"]["risk_control_enabled"] is False

        stop_resp = client.post("/api/v1/agent/stop")
        assert stop_resp.status_code == 200
        assert stop_resp.json()["status"] == "STOPPED"
