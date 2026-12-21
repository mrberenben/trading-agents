"""Scheduled async AI agent decision loop with single-inference lock and guardrails."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from ml.features.state_builder import build_messages, build_trading_state, serialize_state
from ml.models.base import BaseTradingModel
from ml.models.registry import create_model
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.ws import WebSocketHub
from app.config import settings
from app.db import database
from app.db.models import Decision, ModelVersion, Order, Run, Trade
from app.engine.guardrails import evaluate_guardrails
from app.engine.simulator import persist_fill
from app.runtime import AppRuntime
from app.schemas.trading import (
    Action,
    DecisionOut,
    GuardrailConfig,
    OrderOut,
    OrderStatus,
    TradeOut,
)

logger = logging.getLogger(__name__)

ModelFactory = Callable[[str, str | None], BaseTradingModel]
SessionFactoryGetter = Callable[[], async_sessionmaker[AsyncSession]]


def _default_model_factory(base_model: str, adapter_path: str | None) -> BaseTradingModel:
    return create_model(base_model=base_model, adapter_path=adapter_path, auto_load=False)


class AgentRunner:
    """Autonomous paper-trading decision loop guarded by a single-inference asyncio.Lock.

    Per ADR-06, at most one model load/inference executes at a time, always offloaded to
    a worker thread via ``asyncio.to_thread`` so FastAPI REST and WebSocket market streams
    never stall.
    """

    def __init__(
        self,
        runtime: AppRuntime,
        ws_hub: WebSocketHub,
        session_factory_getter: SessionFactoryGetter | None = None,
        model_factory: ModelFactory | None = None,
        guardrail_config: GuardrailConfig | None = None,
        enabled: bool = True,
    ) -> None:
        self.runtime = runtime
        self.ws_hub = ws_hub
        self._get_session_factory: SessionFactoryGetter = (
            session_factory_getter or (lambda: database.async_session_factory)
        )
        self._model_factory: ModelFactory = model_factory or _default_model_factory
        self.guardrail_config = guardrail_config or GuardrailConfig()
        self.enabled = enabled

        self._inference_lock = asyncio.Lock()
        self._model: BaseTradingModel | None = None
        self._loaded_key: tuple[str, str | None] | None = None

        self._loop_task: asyncio.Task[None] | None = None
        self._wake_event = asyncio.Event()
        self._active_run_id: int | None = None
        self._interval_sec: int = 60
        self._stop_requested: bool = False

        self._is_inferring: bool = False
        self._last_error: str | None = None

        self._bars_in_position: dict[int, int] = {}
        self._bars_since_last_trade: dict[int, int] = {}
        self._last_trade_action: dict[int, Action] = {}

    @property
    def is_running_loop(self) -> bool:
        return self._loop_task is not None and not self._loop_task.done()

    def get_status_info(self) -> dict[str, Any]:
        """Return lightweight runtime telemetry for /api/v1/agent/status."""
        model_loaded = bool(self._model is not None and self._model.is_loaded)
        device = self._model.device if self._model is not None else None
        return {
            "mode": "autonomous" if self.enabled else "manual",
            "model_loaded": model_loaded,
            "is_inferring": self._is_inferring,
            "device": device,
            "last_error": self._last_error,
        }

    async def start_run(self, run_id: int, interval_sec: int) -> None:
        """Activate or update the scheduled autonomous loop for ``run_id``."""
        if not self.enabled:
            return
        self._active_run_id = run_id
        self._interval_sec = max(5, int(interval_sec))
        self._stop_requested = False
        self._last_error = None

        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._run_loop(), name="agent-runner-loop")
        self._wake_event.set()

    async def pause(self) -> None:
        """Pause scheduled decisions while keeping loaded weights warm in memory/VRAM."""
        self._active_run_id = None
        self._wake_event.set()

    async def stop(self, unload_model: bool = False) -> None:
        """Stop the background loop cleanly and optionally release GPU VRAM."""
        self._active_run_id = None
        self._stop_requested = True
        self._wake_event.set()

        task = self._loop_task
        self._loop_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        if unload_model:
            await self.unload_model()

    async def unload_model(self) -> None:
        """Unload active model weights under the inference lock."""
        async with self._inference_lock:
            if self._model is not None:
                model = self._model
                self._model = None
                self._loaded_key = None
                await asyncio.to_thread(model.unload)

    async def switch_model(self, base_model: str, adapter_path: str | None = None) -> None:
        """Invalidate cached weights when the user activates a different checkpoint."""
        target_key = (base_model, adapter_path)
        if self._loaded_key is not None and self._loaded_key != target_key:
            await self.unload_model()

    async def _ensure_model_loaded(
        self,
        base_model: str,
        adapter_path: str | None,
    ) -> BaseTradingModel:
        """Ensure the requested base model + optional LoRA adapter is loaded (lock held)."""
        target_key = (base_model, adapter_path)
        if self._model is not None and self._model.is_loaded and self._loaded_key == target_key:
            return self._model

        if self._model is not None:
            old_model = self._model
            self._model = None
            self._loaded_key = None
            await asyncio.to_thread(old_model.unload)

        model = self._model_factory(base_model, adapter_path)
        await asyncio.to_thread(model.load, base_model, adapter_path)
        self._model = model
        self._loaded_key = target_key
        return model

    async def _run_loop(self) -> None:
        """Background scheduler running ``run_once`` at ``_interval_sec`` cadence."""
        try:
            while not self._stop_requested:
                run_id = self._active_run_id
                if run_id is None:
                    self._wake_event.clear()
                    await self._wake_event.wait()
                    continue

                try:
                    await self.run_once(run_id)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    logger.exception("AgentRunner decision tick failed for run %s", run_id)

                # Wait for next interval or an immediate lifecycle wake event
                self._wake_event.clear()
                try:
                    await asyncio.wait_for(
                        self._wake_event.wait(),
                        timeout=float(self._interval_sec),
                    )
                except TimeoutError:
                    continue
        except asyncio.CancelledError:
            logger.debug("AgentRunner loop cancelled cleanly.")
            raise

    async def _resolve_model_spec(
        self,
        session: AsyncSession,
        run: Run,
    ) -> tuple[str, str | None]:
        model_ver: ModelVersion | None = None
        if run.model_version_id is not None:
            model_ver = await session.get(ModelVersion, run.model_version_id)
        if model_ver is None:
            model_ver = await session.scalar(
                select(ModelVersion).where(ModelVersion.is_active.is_(True)).limit(1)
            )
        if model_ver is not None:
            return model_ver.base_model, model_ver.adapter_path
        return settings.default_base_model, None

    async def run_once(self, run_id: int) -> DecisionOut | None:
        """Execute one deterministic end-to-end decision step for ``run_id``."""
        async with self._inference_lock:
            self._is_inferring = True
            try:
                return await self._run_once_locked(run_id)
            finally:
                self._is_inferring = False

    async def _run_once_locked(self, run_id: int) -> DecisionOut | None:
        session_factory = self._get_session_factory()
        async with session_factory() as session:
            run = await session.get(Run, run_id)
            if run is None or run.status != "RUNNING":
                if self._active_run_id == run_id:
                    self._active_run_id = None
                return None

            symbol = run.symbol.upper()
            provider = self.runtime.market_provider

            candles = await provider.get_candles(symbol, interval=run.timeframe, limit=120)
            if not candles:
                self._last_error = f"No candles available for {symbol} ({run.timeframe})"
                logger.warning("Skipping decision for run %s: %s", run_id, self._last_error)
                return None

            try:
                orderbook = await provider.get_orderbook(symbol, depth=10)
                bids = orderbook.bids
                asks = orderbook.asks
            except (RuntimeError, ValueError, KeyError, OSError):
                bids, asks = [], []

            ticker = provider.get_latest_ticker(symbol)
            last_close = float(candles[-1].close)
            mark_price = float(ticker.price) if (ticker and ticker.price > 0) else last_close
            best_bid = (
                float(ticker.bid)
                if (ticker and ticker.bid > 0)
                else (float(bids[0][0]) if bids else mark_price)
            )
            best_ask = (
                float(ticker.ask)
                if (ticker and ticker.ask > 0)
                else (float(asks[0][0]) if asks else mark_price)
            )
            filters = provider.get_symbol_filters(symbol)

            sim = await self.runtime.get_or_load_simulator(session, run)
            portfolio = sim.get_portfolio_summary(symbol=symbol, mark_price=mark_price)

            bars_in_pos = self._bars_in_position.get(run.id, 0)
            last_action = self._last_trade_action.get(run.id)
            portfolio_context = {
                "cash_pct": portfolio.cash_pct,
                "position_pct": portfolio.position_pct,
                "unrealized_pnl_pct": portfolio.unrealized_pnl_pct,
                "bars_in_position": bars_in_pos,
                "last_action": last_action.value if last_action else "HOLD",
            }

            state = build_trading_state(
                symbol=symbol,
                timeframe=run.timeframe,
                candles=candles,
                portfolio=portfolio_context,
                bids=bids,
                asks=asks,
                recent_bars=3,
                current_price=mark_price,
            )
            state_json = serialize_state(state)
            messages = build_messages(state)

            base_model, adapter_path = await self._resolve_model_spec(session, run)
            model = await self._ensure_model_loaded(base_model, adapter_path)

            output = await asyncio.to_thread(
                model.predict,
                messages,
                enable_thinking=bool(run.thinking_enabled),
            )

            # Evaluate deterministic Python guardrails (unclosed/malformed output -> HOLD)
            guardrail = evaluate_guardrails(
                raw_output=output.content_text,
                portfolio=portfolio,
                config=self.guardrail_config,
                bars_since_last_trade=self._bars_since_last_trade.get(run.id),
                last_trade_action=self._last_trade_action.get(run.id),
                symbol_filters=filters,
            )

            now = datetime.now(UTC)
            executed_order: Order | None = None
            executed_trade: Trade | None = None

            if guardrail.action in (Action.BUY, Action.SELL):
                fill = sim.execute_action(
                    action=guardrail.action,
                    size_pct=guardrail.size_pct,
                    bid_price=best_bid,
                    ask_price=best_ask,
                    symbol=symbol,
                    filters=filters,
                    timestamp=now,
                )
                if fill is not None:
                    executed_order, executed_trade, _snap = await persist_fill(
                        session=session,
                        simulator=sim,
                        result=fill,
                        mark_price=mark_price,
                    )
                    if fill.status == OrderStatus.FILLED:
                        self._bars_since_last_trade[run.id] = 0
                        self._last_trade_action[run.id] = guardrail.action
            else:
                if run.id in self._bars_since_last_trade:
                    self._bars_since_last_trade[run.id] += 1
                snapshot = sim.build_equity_snapshot(mark_price=mark_price, timestamp=now)
                session.add(snapshot)

            # Track bars spent holding a position for state context
            if sim.get_position(symbol).qty > 0:
                self._bars_in_position[run.id] = bars_in_pos + 1
            else:
                self._bars_in_position[run.id] = 0

            decision_row = Decision(
                run_id=run.id,
                symbol=symbol,
                timestamp=now,
                state_json=state_json,
                prompt_text=output.prompt_text or state_json,
                thinking_text=output.thinking_text,
                raw_output=output.raw_output,
                action=guardrail.action.value,
                size_pct=guardrail.size_pct,
                confidence=guardrail.confidence,
                valid_json=guardrail.valid_json,
                latency_ms=output.latency_ms,
                executed_order_id=executed_order.id if executed_order else None,
            )
            session.add(decision_row)
            await session.commit()
            await session.refresh(decision_row)

            self._last_error = None
            decision_out = DecisionOut.model_validate(decision_row)
            updated_portfolio = sim.get_portfolio_summary(symbol=symbol, mark_price=mark_price)

            await self.ws_hub.broadcast_sim_event(
                "agent.decision",
                decision_out.model_dump(mode="json"),
            )
            if executed_order is not None:
                order_out = OrderOut.model_validate(executed_order)
                await self.ws_hub.broadcast_sim_event(
                    "sim.order_update",
                    order_out.model_dump(mode="json"),
                )
            if executed_trade is not None:
                trade_out = TradeOut.model_validate(executed_trade)
                await self.ws_hub.broadcast_sim_event(
                    "sim.trade",
                    trade_out.model_dump(mode="json"),
                )
            await self.ws_hub.broadcast_sim_event(
                "sim.portfolio",
                updated_portfolio.model_dump(mode="json"),
            )

            logger.info(
                "Run %s [%s %s] action=%s size=%.2f conf=%.2f valid_json=%s latency=%.0fms",
                run.id,
                symbol,
                run.timeframe,
                decision_out.action,
                decision_out.size_pct,
                decision_out.confidence,
                decision_out.valid_json,
                decision_out.latency_ms,
            )
            return decision_out
