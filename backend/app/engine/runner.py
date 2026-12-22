"""Scheduled async AI agent decision loop with single-inference lock and guardrails."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from ml.alpha.features import extract_live_alpha_row
from ml.features.state_builder import (
    PERP_SYSTEM_PROMPT,
    build_messages,
    build_perp_trading_state,
    serialize_state,
)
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
    RiskProfile,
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
        self._peak_roe_pct: dict[int, float] = {}
        self._last_position_side: dict[int, str] = {}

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
        self._interval_sec = max(2, int(interval_sec))
        self._stop_requested = False
        self._last_error = None

        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._run_loop(), name="agent-runner-loop")
        self._wake_event.set()

    def update_interval(self, interval_sec: int) -> None:
        """Update the live decision cadence and wake any active sleep timer."""
        self._interval_sec = max(2, int(interval_sec))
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
        """Background scheduler running ``run_once`` at fixed-rate ``_interval_sec`` cadence."""
        try:
            while not self._stop_requested:
                run_id = self._active_run_id
                if run_id is None:
                    self._wake_event.clear()
                    await self._wake_event.wait()
                    continue

                tick_start = time.monotonic()
                try:
                    await self.run_once(run_id)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    logger.exception("AgentRunner decision tick failed for run %s", run_id)

                # Fixed-rate cadence: sleep only the remaining time until tick_start + interval,
                # waking early if paused/stopped/restarted or if the live interval changes.
                elapsed = time.monotonic() - tick_start
                if elapsed >= float(self._interval_sec):
                    # Yield briefly so event loop never tight-loops if inference exceeded interval
                    await asyncio.sleep(0.25)
                    continue

                while not self._stop_requested and self._active_run_id == run_id:
                    remaining = (tick_start + float(self._interval_sec)) - time.monotonic()
                    if remaining <= 0.0:
                        break
                    self._wake_event.clear()
                    try:
                        await asyncio.wait_for(
                            self._wake_event.wait(),
                            timeout=max(0.05, remaining),
                        )
                    except TimeoutError:
                        break
        except asyncio.CancelledError:
            logger.debug("AgentRunner loop cancelled cleanly.")
            raise

    async def _resolve_model_spec(
        self,
        session: AsyncSession,
        run: Run,
    ) -> tuple[str, str | None, str]:
        model_ver: ModelVersion | None = None
        if run.model_version_id is not None:
            model_ver = await session.get(ModelVersion, run.model_version_id)
        if model_ver is None:
            model_ver = await session.scalar(
                select(ModelVersion).where(ModelVersion.is_active.is_(True)).limit(1)
            )
        if model_ver is not None:
            return model_ver.base_model, model_ver.adapter_path, model_ver.name
        return settings.default_base_model, None, settings.default_base_model

    async def _broadcast_agent_status(
        self,
        *,
        run_id: int,
        symbol: str,
        timeframe: str,
        phase: str,
        is_inferring: bool,
        model_name: str | None = None,
        thinking_enabled: bool = False,
        mark_price: float | None = None,
        alpha_signal: dict[str, float] | None = None,
        signal_bias: str | None = None,
        started_at_ms: int | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "run_id": run_id,
            "symbol": symbol,
            "timeframe": timeframe,
            "phase": phase,
            "is_inferring": is_inferring,
            "model_name": model_name,
            "thinking_enabled": thinking_enabled,
            "mark_price": mark_price,
            "alpha_signal": alpha_signal,
            "signal_bias": signal_bias,
            "next_cycle_sec": self._interval_sec,
            "started_at_ms": started_at_ms if started_at_ms is not None else int(time.time() * 1000),
        }
        try:
            await self.ws_hub.broadcast_sim_event("agent.status", payload)
        except Exception:
            logger.debug("Non-fatal error broadcasting agent.status", exc_info=True)

    async def run_once(self, run_id: int) -> DecisionOut | None:
        """Execute one deterministic end-to-end decision step for ``run_id``."""
        async with self._inference_lock:
            self._is_inferring = True
            status_ctx: dict[str, Any] = {
                "emitted": False,
                "symbol": "",
                "timeframe": "",
                "model_name": None,
                "thinking_enabled": False,
                "started_at_ms": int(time.time() * 1000),
            }
            try:
                return await self._run_once_locked(run_id, status_ctx)
            finally:
                self._is_inferring = False
                if status_ctx["emitted"]:
                    await self._broadcast_agent_status(
                        run_id=run_id,
                        symbol=str(status_ctx["symbol"]),
                        timeframe=str(status_ctx["timeframe"]),
                        phase="idle",
                        is_inferring=False,
                        model_name=status_ctx["model_name"],
                        thinking_enabled=bool(status_ctx["thinking_enabled"]),
                        started_at_ms=int(status_ctx["started_at_ms"]),
                    )

    async def _run_once_locked(
        self,
        run_id: int,
        status_ctx: dict[str, Any],
    ) -> DecisionOut | None:
        session_factory = self._get_session_factory()
        async with session_factory() as session:
            run = await session.get(Run, run_id)
            if run is None or run.status != "RUNNING":
                if self._active_run_id == run_id:
                    self._active_run_id = None
                return None

            run_feed_mode = getattr(run, "feed_mode", None) or "live"
            if run_feed_mode != self.runtime.market_mode:
                logger.debug(
                    "Skipping decision for run %s: run feed_mode=%s != active market_mode=%s",
                    run_id,
                    run_feed_mode,
                    self.runtime.market_mode,
                )
                return None

            symbol = run.symbol.upper()
            base_model, adapter_path, model_name = await self._resolve_model_spec(session, run)
            started_at_ms = int(time.time() * 1000)
            status_ctx.update(
                {
                    "emitted": True,
                    "symbol": symbol,
                    "timeframe": run.timeframe,
                    "model_name": model_name,
                    "thinking_enabled": bool(run.thinking_enabled),
                    "started_at_ms": started_at_ms,
                }
            )
            await self._broadcast_agent_status(
                run_id=run.id,
                symbol=symbol,
                timeframe=run.timeframe,
                phase="analyzing",
                is_inferring=True,
                model_name=model_name,
                thinking_enabled=bool(run.thinking_enabled),
                started_at_ms=started_at_ms,
            )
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
            liq_dist_pct: float | None = None
            if portfolio.liquidation_price and mark_price > 0:
                liq_dist_pct = abs(mark_price - portfolio.liquidation_price) / mark_price * 100.0

            cur_side = portfolio.position_side.value
            if cur_side == "FLAT" or portfolio.position_qty <= 0:
                peak_roe = 0.0
                self._peak_roe_pct[run.id] = 0.0
            else:
                if self._last_position_side.get(run.id) != cur_side:
                    self._peak_roe_pct[run.id] = float(portfolio.unrealized_pnl_pct)
                else:
                    self._peak_roe_pct[run.id] = max(
                        self._peak_roe_pct.get(run.id, float(portfolio.unrealized_pnl_pct)),
                        float(portfolio.unrealized_pnl_pct),
                    )
                peak_roe = self._peak_roe_pct[run.id]
            self._last_position_side[run.id] = cur_side

            portfolio_context = {
                "cash_pct": portfolio.cash_pct,
                "margin_pct": portfolio.position_pct,
                "position_pct": portfolio.position_pct,
                "roe_pct": portfolio.unrealized_pnl_pct,
                "unrealized_pnl_pct": portfolio.unrealized_pnl_pct,
                "peak_roe_pct": peak_roe,
                "side": cur_side,
                "leverage": portfolio.position_leverage,
                "liq_dist_pct": liq_dist_pct,
                "bars_in_position": bars_in_pos,
                "last_action": last_action.value if last_action else "HOLD",
            }
            risk_profile_str = str(getattr(run, "risk_profile", "BALANCED") or "BALANCED").upper()
            try:
                resolved_profile = RiskProfile(risk_profile_str)
            except ValueError:
                resolved_profile = RiskProfile.BALANCED
            run_leverage = max(5, min(100, int(getattr(run, "leverage", 25) or 25)))
            run_risk_managed = bool(getattr(run, "risk_control_enabled", True))
            risk_context = {
                "managed": run_risk_managed,
                "profile": resolved_profile.value,
                "leverage": run_leverage,
            }

            # Strictly isolate Historical Replay from live Binance Futures context
            live_deriv: dict[str, float] | None = None
            oi_history: list[tuple[int, float]] | None = None
            if self.runtime.market_mode == "live" and self.runtime.futures_context is not None:
                live_deriv = self.runtime.futures_context.get_snapshot(symbol)
                oi_history = self.runtime.futures_context.get_oi_history(symbol)

            feat_row, deriv_compact, latest_ind = extract_live_alpha_row(
                candles=candles,
                timeframe=run.timeframe,
                oi_history=oi_history,
                live_deriv=live_deriv,
            )
            alpha_signal: dict[str, float] = {"pl": 0.33, "ps": 0.33, "pf": 0.34, "eb": 0.0}
            alpha_predictor = self.runtime.get_alpha_predictor()
            if alpha_predictor is not None:
                try:
                    alpha_signal = alpha_predictor.predict_row(feat_row)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("LightGBM alpha prediction skipped: %s", exc)

            state = build_perp_trading_state(
                symbol=symbol,
                timeframe=run.timeframe,
                portfolio=portfolio_context,
                risk_config=risk_context,
                derivatives=deriv_compact,
                alpha_signal=alpha_signal,
                current_price=mark_price,
                precomputed_features=latest_ind,
            )
            state_json = serialize_state(state)
            messages = build_messages(state, system_prompt=PERP_SYSTEM_PROMPT)

            model = await self._ensure_model_loaded(base_model, adapter_path)

            sig_block = state.get("sig") if isinstance(state, dict) else None
            signal_bias = str(sig_block.get("b")) if isinstance(sig_block, dict) and "b" in sig_block else None
            await self._broadcast_agent_status(
                run_id=run.id,
                symbol=symbol,
                timeframe=run.timeframe,
                phase="inferring",
                is_inferring=True,
                model_name=model_name,
                thinking_enabled=bool(run.thinking_enabled),
                mark_price=mark_price,
                alpha_signal=alpha_signal,
                signal_bias=signal_bias,
                started_at_ms=started_at_ms,
            )

            output = await asyncio.to_thread(
                model.predict,
                messages,
                enable_thinking=bool(run.thinking_enabled),
            )

            run_guardrail_cfg = self.guardrail_config.model_copy(
                update={
                    "risk_control_enabled": run_risk_managed,
                    "risk_profile": resolved_profile,
                    "leverage": run_leverage,
                    "tp_price_pct": getattr(run, "tp_price_pct", None),
                    "sl_price_pct": getattr(run, "sl_price_pct", None),
                    "maintenance_margin_rate": settings.default_maintenance_margin_rate,
                }
            )

            # Re-read live quote & fresh portfolio under sim_lock after inference finishes
            # so concurrent manual orders or tick SL/TP/liquidation never cause TOCTOU stale execution.
            async with self.runtime.sim_lock:
                fresh_ticker = provider.get_latest_ticker(symbol)
                if fresh_ticker and fresh_ticker.price > 0:
                    mark_price = float(fresh_ticker.price)
                    best_bid = float(fresh_ticker.bid) if fresh_ticker.bid > 0 else mark_price
                    best_ask = float(fresh_ticker.ask) if fresh_ticker.ask > 0 else mark_price
                fresh_portfolio = sim.get_portfolio_summary(symbol=symbol, mark_price=mark_price)

                guardrail = evaluate_guardrails(
                    raw_output=output.content_text,
                    portfolio=fresh_portfolio,
                    config=run_guardrail_cfg,
                    bars_since_last_trade=self._bars_since_last_trade.get(run.id),
                    last_trade_action=self._last_trade_action.get(run.id),
                    symbol_filters=filters,
                )

                now = datetime.now(UTC)
                executed_order: Order | None = None
                executed_trade: Trade | None = None

                if guardrail.action in (Action.OPEN_LONG, Action.OPEN_SHORT, Action.CLOSE):
                    fill = sim.execute_action(
                        action=guardrail.action,
                        size_pct=guardrail.size_pct,
                        bid_price=best_bid,
                        ask_price=best_ask,
                        symbol=symbol,
                        leverage=guardrail.leverage,
                        tp_price_pct=guardrail.tp_price_pct,
                        sl_price_pct=guardrail.sl_price_pct,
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

                # Track bars spent holding a position & reset peak_roe on flat
                pos_after = sim.get_position(symbol)
                if pos_after.qty > 0:
                    self._bars_in_position[run.id] = bars_in_pos + 1
                    if pos_after.side.value != self._last_position_side.get(run.id):
                        self._peak_roe_pct[run.id] = 0.0
                    self._last_position_side[run.id] = pos_after.side.value
                else:
                    self._bars_in_position[run.id] = 0
                    self._peak_roe_pct[run.id] = 0.0
                    self._last_position_side[run.id] = "FLAT"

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
                    leverage=guardrail.leverage if guardrail.action != Action.HOLD else None,
                    tp_pct=guardrail.tp_price_pct,
                    sl_pct=guardrail.sl_price_pct,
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
                "Run %s [%s %s] action=%s size=%.2f conf=%.2f valid_json=%s latency=%.0fms tps=%.1f",
                run.id,
                symbol,
                run.timeframe,
                decision_out.action,
                decision_out.size_pct,
                decision_out.confidence,
                decision_out.valid_json,
                decision_out.latency_ms,
                output.tokens_per_sec,
            )
            return decision_out
