"""Tests for public FuturesContextProvider, no-pyramiding guardrail, hybrid alpha runner, and replay isolation."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from ml.models.base import BaseTradingModel, ModelOutput
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.ws import WebSocketHub
from app.db.database import Base
from app.db.models import Run
from app.engine.guardrails import evaluate_guardrails
from app.engine.runner import AgentRunner
from app.market.base import MarketDataProvider
from app.market.replay import ParquetReplayProvider
from app.runtime import AppRuntime
from app.schemas.market import Candle, OrderBookSnapshot, SymbolFilters, TickerData
from app.schemas.trading import (
    Action,
    GuardrailConfig,
    PortfolioSummary,
    PositionSide,
    RetrainRequest,
    RiskProfile,
)


def _portfolio(
    side: PositionSide = PositionSide.FLAT,
    cash: float = 10_000.0,
    used_margin: float = 0.0,
    qty: float = 0.0,
    entry: float = 50_000.0,
    mark: float = 50_000.0,
) -> PortfolioSummary:
    direction = 1.0 if side == PositionSide.LONG else (-1.0 if side == PositionSide.SHORT else 0.0)
    upnl = direction * (mark - entry) * qty if qty > 0 else 0.0
    holdings = max(0.0, used_margin + upnl) if qty > 0 else 0.0
    total = cash + holdings
    return PortfolioSummary(
        run_id=1,
        symbol="BTCUSDT",
        cash_usdt=cash,
        available_cash_usdt=cash,
        used_margin_usdt=used_margin,
        total_notional_usdt=qty * mark,
        position_side=side if qty > 0 else PositionSide.FLAT,
        position_leverage=25 if qty > 0 else 1,
        position_qty=qty,
        avg_entry_price=entry,
        mark_price=mark,
        holdings_value=holdings,
        unrealized_pnl=upnl,
        unrealized_pnl_pct=(upnl / used_margin * 100.0) if used_margin > 0 else 0.0,
        realized_pnl=0.0,
        all_time_pnl=total - 10_000.0,
        all_time_pnl_pct=(total - 10_000.0) / 100.0,
        total_equity=total,
        initial_capital=10_000.0,
        benchmark_equity=10_000.0,
        cash_pct=cash / total if total > 0 else 0.0,
        position_pct=used_margin / total if total > 0 else 0.0,
    )


def test_no_pyramiding_guardrail_blocks_same_side_but_allows_close_and_flip() -> None:
    cfg = GuardrailConfig(risk_control_enabled=True, risk_profile=RiskProfile.BALANCED)
    assert cfg.allow_pyramiding is False

    in_long = _portfolio(
        side=PositionSide.LONG,
        cash=7_500.0,
        used_margin=2_500.0,
        qty=1.25,
        entry=50_000.0,
        mark=50_200.0,
    )
    # Same-side OPEN_LONG while LONG -> blocked with already_in_position
    d_pyr = evaluate_guardrails(
        '{"action":"OPEN_LONG","size_pct":0.25,"leverage":25,"confidence":0.8,"reason":"add"}',
        in_long,
        config=cfg,
    )
    assert d_pyr.action == Action.HOLD
    assert d_pyr.reject_reason == "already_in_position"

    # Opposite-side OPEN_SHORT while LONG -> translates to 100% CLOSE
    d_flip = evaluate_guardrails(
        '{"action":"OPEN_SHORT","size_pct":0.25,"leverage":25,"confidence":0.8,"reason":"flip"}',
        in_long,
        config=cfg,
    )
    assert d_flip.action == Action.CLOSE
    assert d_flip.size_pct == pytest.approx(1.0)
    assert d_flip.reject_reason is None

    # Explicit CLOSE while LONG -> allowed
    d_close = evaluate_guardrails(
        '{"action":"CLOSE","size_pct":1.0,"confidence":0.85,"reason":"tp"}',
        in_long,
        config=cfg,
    )
    assert d_close.action == Action.CLOSE
    assert d_close.reject_reason is None


@pytest.mark.asyncio
async def test_futures_context_provider_parses_rest_and_computes_depth_imbalance() -> None:
    from app.market.futures_context import FuturesContextProvider

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/fapi/v1/premiumIndex":
            return httpx.Response(
                200,
                json={
                    "symbol": "BTCUSDT",
                    "markPrice": "50050.0",
                    "indexPrice": "50000.0",
                    "lastFundingRate": "0.00015",
                },
            )
        if path == "/futures/data/openInterestHist":
            return httpx.Response(
                200,
                json=[
                    {"symbol": "BTCUSDT", "sumOpenInterestValue": "4000000000", "timestamp": 1700000000000},
                    {"symbol": "BTCUSDT", "sumOpenInterestValue": "4050000000", "timestamp": 1700000300000},
                ],
            )
        if path == "/futures/data/topLongShortPositionRatio":
            return httpx.Response(200, json=[{"longShortRatio": "1.75"}])
        if path == "/futures/data/topLongShortAccountRatio":
            return httpx.Response(200, json=[{"longShortRatio": "1.45"}])
        if path == "/futures/data/globalLongShortAccountRatio":
            return httpx.Response(200, json=[{"longShortRatio": "1.10"}])
        if path == "/futures/data/takerlongshortRatio":
            return httpx.Response(200, json=[{"buySellRatio": "1.22"}])
        if path == "/fapi/v1/depth":
            assert request.url.params.get("limit") == "1000"
            # Mid = 50000.0; bids at 49700 (-0.6%, 60 BTC -> ~2.982M) & 49200 (-1.6%, 40 BTC -> ~1.968M)
            # asks at 50300 (+0.6%, 20 BTC -> ~1.006M) & 50800 (+1.6%, 20 BTC -> ~1.016M)
            return httpx.Response(
                200,
                json={
                    "bids": [["49700.0", "60.0"], ["49200.0", "40.0"]],
                    "asks": [["50300.0", "20.0"], ["50800.0", "20.0"]],
                },
            )
        if path == "/fapi/v1/fundingRate":
            return httpx.Response(
                200,
                json=[
                    {"symbol": "BTCUSDT", "fundingRate": "0.00010", "fundingTime": 1700000000000},
                    {"symbol": "BTCUSDT", "fundingRate": "0.00015", "fundingTime": 1700028800000},
                ],
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    client = httpx.AsyncClient(base_url="https://fapi.binance.com", transport=transport)
    provider = FuturesContextProvider(
        symbols=["BTCUSDT"],
        rest_client=client,
        enable_liq_recorder=False,
    )
    await provider.poll_symbol_once("BTCUSDT")
    await client.aclose()

    snap = provider.get_snapshot("BTCUSDT")
    assert snap["funding_rate"] == pytest.approx(0.00015)
    assert snap["funding_chg_bps"] == pytest.approx(0.5)
    assert snap["premium_close"] == pytest.approx(50.0 / 50000.0)
    assert snap["top_pos_ls_ratio"] == pytest.approx(1.75)
    assert snap["top_acc_ls_ratio"] == pytest.approx(1.45)
    assert snap["global_ls_ratio"] == pytest.approx(1.10)
    assert snap["taker_ls_ratio"] == pytest.approx(1.22)
    assert snap["depth_imb_1pct"] > 0.4
    assert snap["depth_imb_2pct"] > 0.3

    oi_hist = provider.get_oi_history("BTCUSDT")
    assert oi_hist == [(1700000000000, 4000000000.0), (1700000300000, 4050000000.0)]


class _FakeProvider(MarketDataProvider):
    def __init__(self, price: float = 50_000.0) -> None:
        self._price = price

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def subscribe(self, callback):
        return lambda: None

    def get_latest_ticker(self, symbol: str) -> TickerData | None:
        return TickerData(
            symbol=symbol,
            price=self._price,
            bid=self._price - 1.0,
            ask=self._price + 1.0,
            volume_24h=1000.0,
            change_24h_pct=1.2,
            high_24h=self._price + 500.0,
            low_24h=self._price - 500.0,
            timestamp_ms=1700000300000,
        )

    async def get_candles(self, symbol: str, interval: str = "5m", limit: int = 120) -> list[Candle]:
        base = 1700000000000 - limit * 300_000
        return [
            Candle(
                symbol=symbol,
                interval=interval,
                open_time_ms=base + i * 300_000,
                open=self._price * (1.0 - 0.001 + i * 0.00001),
                high=self._price * 1.002,
                low=self._price * 0.998,
                close=self._price * (1.0 - 0.0005 + i * 0.00001),
                volume=100.0 + i,
                close_time_ms=base + (i + 1) * 300_000 - 1,
                is_closed=True,
            )
            for i in range(limit)
        ]

    async def get_orderbook(self, symbol: str, depth: int = 10) -> OrderBookSnapshot:
        return OrderBookSnapshot(
            symbol=symbol,
            bids=[(self._price - 1.0, 5.0)],
            asks=[(self._price + 1.0, 5.0)],
            timestamp_ms=1700000300000,
        )

    def get_symbol_filters(self, symbol: str) -> SymbolFilters | None:
        return SymbolFilters(symbol=symbol)


class _CapturingModel(BaseTradingModel):
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._loaded = False
        self.captured_states: list[dict[str, Any]] = []

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def base_model_id(self) -> str | None:
        return "Qwen/Qwen3-0.6B"

    @property
    def adapter_path(self) -> str | None:
        return None

    @property
    def device(self) -> str:
        return "cpu"

    def load(self, base_model: str, adapter_path: str | None = None) -> None:
        self._loaded = True

    def predict(self, state_prompt, enable_thinking: bool = False, max_new_tokens=None) -> ModelOutput:
        user_msg = state_prompt[-1]["content"] if isinstance(state_prompt, list) else str(state_prompt)
        s_json = user_msg.split("STATE:", 1)[1].split("\n", 1)[0]
        self.captured_states.append(json.loads(s_json))
        raw = self._responses.pop(0) if self._responses else '{"action":"HOLD","size_pct":0.0,"confidence":0.5,"reason":"ok"}'
        return ModelOutput(
            raw_output=raw,
            thinking_text=None,
            content_text=raw,
            latency_ms=120.0,
            tokens_generated=18,
            tokens_per_sec=150.0,
        )

    def unload(self) -> None:
        self._loaded = False


class _StubFuturesContext:
    def __init__(self) -> None:
        self.called = 0

    def get_snapshot(self, symbol: str) -> dict[str, float]:
        self.called += 1
        return {
            "funding_rate": 0.0002,
            "premium_close": 0.0005,
            "top_pos_ls_ratio": 1.8,
            "top_acc_ls_ratio": 1.5,
            "global_ls_ratio": 1.0,
            "taker_ls_ratio": 1.3,
            "depth_imb_1pct": 0.35,
            "depth_imb_2pct": 0.25,
        }

    def get_oi_history(self, symbol: str) -> list[tuple[int, float]]:
        return [(1700000000000 - i * 300_000, 4_000_000_000.0 + i * 10_000_000.0) for i in range(10, -1, -1)]


class _StubAlphaPredictor:
    is_loaded = True

    def predict_row(self, row: Any) -> dict[str, float]:
        return {"pl": 0.64, "ps": 0.14, "pf": 0.22, "eb": 16.5}


@pytest.mark.asyncio
async def test_agent_runner_injects_derivatives_alpha_peak_roe_and_isolates_replay(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    async with session_factory() as session:
        run = Run(
            symbol="BTCUSDT",
            timeframe="5m",
            initial_capital=10_000.0,
            status="RUNNING",
            feed_mode="live",
            leverage=25,
            risk_control_enabled=True,
            risk_profile="BALANCED",
            started_at=datetime.now(UTC),
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    provider = _FakeProvider(price=50_000.0)
    stub_fc = _StubFuturesContext()
    runtime = AppRuntime(
        market_provider=provider,
        futures_context=stub_fc,
        alpha_predictor=_StubAlphaPredictor(),
    )
    model = _CapturingModel(
        [
            '{"action":"OPEN_LONG","size_pct":0.25,"leverage":25,"confidence":0.8,"reason":"alpha long"}',
            '{"action":"HOLD","size_pct":0.0,"confidence":0.6,"reason":"holding winner"}',
            '{"action":"HOLD","size_pct":0.0,"confidence":0.6,"reason":"holding pullback"}',
        ]
    )
    runner = AgentRunner(
        runtime=runtime,
        ws_hub=WebSocketHub(),
        session_factory_getter=lambda: session_factory,
        model_factory=lambda _b, _a: model,
    )

    # Tick 1: opens LONG at 50_000
    d1 = await runner.run_once(run_id)
    assert d1 is not None and d1.action == "OPEN_LONG"
    assert stub_fc.called == 1
    st1 = model.captured_states[0]
    assert st1["a"]["pl"] == pytest.approx(0.64)
    assert st1["d"]["db1"] == pytest.approx(0.35)
    assert st1["d"]["wrd"] > 0.4

    # Tick 2: price rises to 50_400 (+20% ROE at 25x) -> peak_roe tracked!
    provider._price = 50_400.0
    await runner.run_once(run_id)
    st2 = model.captured_states[1]
    assert st2["p"]["side"] == "LONG"
    assert st2["p"]["pk"] > 10.0

    # Tick 3: price pulls back to 50_100 -> peak_roe (pk) MUST stay at Tick 2's higher peak!
    provider._price = 50_100.0
    await runner.run_once(run_id)
    st3 = model.captured_states[2]
    assert st3["p"]["pk"] >= st2["p"]["pk"] - 0.1
    assert st3["p"]["roe"] < st3["p"]["pk"]

    # Replay mode isolation: when market_mode == "replay", futures_context MUST NOT be queried!
    calls_before_replay = stub_fc.called
    async with session_factory() as session:
        run_rep = Run(
            symbol="BTCUSDT",
            timeframe="5m",
            initial_capital=10_000.0,
            status="RUNNING",
            feed_mode="replay",
            leverage=25,
            risk_control_enabled=True,
            risk_profile="BALANCED",
            started_at=datetime.now(UTC),
        )
        session.add(run_rep)
        await session.commit()
        await session.refresh(run_rep)
        rep_id = run_rep.id

    class _FakeReplayProvider(ParquetReplayProvider):
        def __init__(self) -> None:
            self._inner = _FakeProvider(price=40_000.0)

        def get_latest_ticker(self, symbol: str):
            return self._inner.get_latest_ticker(symbol)

        async def get_candles(self, symbol: str, interval: str = "5m", limit: int = 120):
            return await self._inner.get_candles(symbol, interval, limit)

        async def get_orderbook(self, symbol: str, depth: int = 10):
            return await self._inner.get_orderbook(symbol, depth)

        def get_symbol_filters(self, symbol: str):
            return self._inner.get_symbol_filters(symbol)

    runtime.market_provider = _FakeReplayProvider()
    assert runtime.market_mode == "replay"
    await runner.run_once(rep_id)
    assert stub_fc.called == calls_before_replay  # ZERO live futures calls in replay mode!

    await engine.dispose()


def test_retrain_request_default_timeframe_is_5m() -> None:
    req = RetrainRequest(version_name="perp-v2")
    assert req.eval_timeframe == "5m"


@pytest.mark.asyncio
async def test_futures_context_atomic_async_liquidation_flush(tmp_path: Path) -> None:
    from app.market.futures_context import FuturesContextProvider

    out_pq = tmp_path / "liquidations_live.parquet"
    provider = FuturesContextProvider(
        symbols=["BTCUSDT"],
        liq_output_path=out_pq,
        enable_liq_recorder=False,
    )
    provider._liq_buffer.append(
        {
            "timestamp_ms": 1700000000000,
            "symbol": "BTCUSDT",
            "side": "LONG_LIQ",
            "price": 50000.0,
            "notional_usd": 125000.0,
        }
    )
    await provider._flush_liquidations_async()
    assert out_pq.exists()
    assert not out_pq.with_suffix(".parquet.tmp").exists()
    assert len(provider._liq_buffer) == 0


class _RecordingWSHub(WebSocketHub):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast_sim_event(self, event_type: str, data: dict[str, Any]) -> None:
        self.events.append((event_type, data))


class _FailingModel(BaseTradingModel):
    def __init__(self) -> None:
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def base_model_id(self) -> str:
        return "Qwen/Qwen3-0.6B"

    @property
    def adapter_path(self) -> str | None:
        return None

    def load(self, base_model: str, adapter_path: str | None = None) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def predict(
        self,
        messages: list[dict[str, str]],
        *,
        enable_thinking: bool = False,
        max_new_tokens: int | None = None,
    ) -> ModelOutput:
        raise RuntimeError("boom")


@pytest.mark.asyncio
async def test_agent_runner_broadcasts_live_status_phases_in_order(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'status.db').as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    async with session_factory() as session:
        run = Run(
            symbol="BTCUSDT",
            timeframe="5m",
            initial_capital=10_000.0,
            status="RUNNING",
            feed_mode="live",
            leverage=25,
            risk_control_enabled=True,
            risk_profile="BALANCED",
            thinking_enabled=True,
            started_at=datetime.now(UTC),
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    ws_hub = _RecordingWSHub()
    runtime = AppRuntime(
        market_provider=_FakeProvider(price=50_000.0),
        futures_context=_StubFuturesContext(),
        alpha_predictor=_StubAlphaPredictor(),
    )
    model = _CapturingModel(
        ['{"action":"HOLD","size_pct":0.0,"confidence":0.6,"reason":"waiting for setup"}']
    )
    runner = AgentRunner(
        runtime=runtime,
        ws_hub=ws_hub,
        session_factory_getter=lambda: session_factory,
        model_factory=lambda _b, _a: model,
    )
    runner._interval_sec = 15

    await runner.run_once(run_id)

    status_events = [data for ev_type, data in ws_hub.events if ev_type == "agent.status"]
    assert [e["phase"] for e in status_events] == ["analyzing", "inferring", "idle"]
    assert [e["is_inferring"] for e in status_events] == [True, True, False]
    assert status_events[0]["run_id"] == run_id
    assert status_events[0]["symbol"] == "BTCUSDT"
    assert status_events[1]["mark_price"] == pytest.approx(50_000.0)
    assert status_events[1]["alpha_signal"]["pl"] == pytest.approx(0.64)
    assert status_events[1]["signal_bias"] in {"BULL", "BEAR", "NEUT"}
    assert status_events[1]["thinking_enabled"] is True
    assert status_events[2]["next_cycle_sec"] == 15

    await engine.dispose()


@pytest.mark.asyncio
async def test_agent_runner_emits_idle_status_even_when_predict_fails(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'status_err.db').as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    async with session_factory() as session:
        run = Run(
            symbol="ETHUSDT",
            timeframe="5m",
            initial_capital=10_000.0,
            status="RUNNING",
            feed_mode="live",
            leverage=25,
            risk_control_enabled=True,
            risk_profile="BALANCED",
            started_at=datetime.now(UTC),
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    ws_hub = _RecordingWSHub()
    runtime = AppRuntime(
        market_provider=_FakeProvider(price=3_000.0),
        futures_context=_StubFuturesContext(),
        alpha_predictor=_StubAlphaPredictor(),
    )
    runner = AgentRunner(
        runtime=runtime,
        ws_hub=ws_hub,
        session_factory_getter=lambda: session_factory,
        model_factory=lambda _b, _a: _FailingModel(),
    )

    with pytest.raises(RuntimeError, match="boom"):
        await runner.run_once(run_id)

    status_events = [data for ev_type, data in ws_hub.events if ev_type == "agent.status"]
    assert len(status_events) >= 2
    assert status_events[-1]["phase"] == "idle"
    assert status_events[-1]["is_inferring"] is False
    assert status_events[-1]["symbol"] == "ETHUSDT"

    await engine.dispose()


@pytest.mark.asyncio
async def test_agent_runner_emits_idle_status_when_candles_missing(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'status_empty.db').as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    async with session_factory() as session:
        run = Run(
            symbol="SOLUSDT",
            timeframe="5m",
            initial_capital=10_000.0,
            status="RUNNING",
            feed_mode="live",
            leverage=25,
            risk_control_enabled=True,
            risk_profile="BALANCED",
            started_at=datetime.now(UTC),
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        run_id = run.id

    class _EmptyCandleProvider(_FakeProvider):
        async def get_candles(self, symbol: str, interval: str = "5m", limit: int = 120):
            return []

    ws_hub = _RecordingWSHub()
    runtime = AppRuntime(market_provider=_EmptyCandleProvider(price=100.0))
    runner = AgentRunner(
        runtime=runtime,
        ws_hub=ws_hub,
        session_factory_getter=lambda: session_factory,
        model_factory=lambda _b, _a: _CapturingModel([]),
    )

    out = await runner.run_once(run_id)
    assert out is None
    status_events = [data for ev_type, data in ws_hub.events if ev_type == "agent.status"]
    assert [e["phase"] for e in status_events] == ["analyzing", "idle"]
    assert status_events[-1]["is_inferring"] is False

    await engine.dispose()



