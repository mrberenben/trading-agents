"""FastAPI application entrypoint, lifespan hooks, market data wiring, and routers."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import (
    WebSocketHub,
    agent_router,
    markets_router,
    models_router,
    runs_router,
    training_router,
    ws_router,
)
from app.config import settings
from app.db import database
from app.db.database import init_db
from app.engine.runner import AgentRunner, ModelFactory
from app.engine.simulator import persist_fill, persist_limit_fill
from app.engine.trainer import CommandBuilder, TrainingManager
from app.market.base import MarketDataProvider, MarketEvent
from app.market.futures_context import FuturesContextProvider
from app.runtime import AppRuntime, build_default_market_provider
from app.schemas.trading import OrderOut, TradeOut

logger = logging.getLogger(__name__)


def create_app(
    market_provider: MarketDataProvider | None = None,
    start_market_stream: bool = True,
    model_factory: ModelFactory | None = None,
    enable_agent_runner: bool = True,
    training_command_builder: CommandBuilder | None = None,
) -> FastAPI:
    """Application factory supporting custom market providers and model factories for tests."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        await init_db()

        provider = market_provider or build_default_market_provider()
        ws_hub = WebSocketHub()
        futures_ctx = (
            FuturesContextProvider(
                symbols=settings.watched_symbols,
                rest_base_url=settings.futures_rest_base_url,
                ws_base_url=settings.futures_ws_base_url,
                liq_output_path=settings.data_dir / "futures" / "liquidations_live.parquet",
            )
            if start_market_stream
            else None
        )
        runtime = AppRuntime(market_provider=provider, futures_context=futures_ctx)
        agent_runner = AgentRunner(
            runtime=runtime,
            ws_hub=ws_hub,
            model_factory=model_factory,
            enabled=enable_agent_runner,
        )
        training_manager = TrainingManager(
            agent_runner=agent_runner,
            command_builder=training_command_builder,
        )

        fastapi_app.state.ws_hub = ws_hub
        fastapi_app.state.runtime = runtime
        fastapi_app.state.agent_runner = agent_runner
        fastapi_app.state.training_manager = training_manager

        last_portfolio_emit: dict[int, float] = {}
        last_snapshot_write: dict[int, float] = {}

        async def _on_market_event(event: MarketEvent) -> None:
            await ws_hub.broadcast_market_event(event)
            if event.event_type not in ("market.ticker", "market.kline"):
                return

            if event.event_type == "market.ticker":
                price = float(event.data.get("price") or 0.0)
                bid = float(event.data.get("bid") or price)
                ask = float(event.data.get("ask") or price)
                low_px: float | None = None
                high_px: float | None = None
            else:
                price = float(event.data.get("close") or 0.0)
                bid = price
                ask = price
                # In live mode, open klines carry historical wicks from before a position opened;
                # only use candle low/high wicks for discrete historical Replay bars.
                if runtime.market_mode == "replay":
                    low_px = float(event.data.get("low") or 0.0) or None
                    high_px = float(event.data.get("high") or 0.0) or None
                else:
                    low_px = None
                    high_px = None

            if price <= 0:
                return

            now_mono = time.monotonic()
            event_dt = (
                datetime.fromtimestamp(event.ts_ms / 1000.0, tz=UTC)
                if event.ts_ms > 0
                else datetime.now(UTC)
            )
            snapshot_interval = 2.5 if runtime.market_mode == "replay" else 15.0

            for sim in list(runtime.simulators.values()):
                # Never tick STOPPED runs or runs belonging to the opposite feed mode
                if runtime.run_statuses.get(sim.run_id) not in ("RUNNING", "PAUSED"):
                    continue
                if sim.feed_mode != runtime.market_mode:
                    continue

                skip_triggers = False
                if sim.run_id in runtime.skip_triggers_for_ts:
                    bound_ts = runtime.skip_triggers_for_ts[sim.run_id]
                    if bound_ts is None:
                        runtime.skip_triggers_for_ts[sim.run_id] = event.ts_ms
                        skip_triggers = True
                    elif bound_ts == event.ts_ms:
                        skip_triggers = True
                    else:
                        runtime.skip_triggers_for_ts.pop(sim.run_id, None)

                has_pos = (
                    event.symbol in sim.positions
                    and sim.positions[event.symbol].qty > 0
                )
                if has_pos and not skip_triggers:
                    async with runtime.sim_lock:
                        triggered = sim.check_position_triggers(
                            symbol=event.symbol,
                            mark_price=price,
                            low_price=low_px,
                            high_price=high_px,
                            timestamp=event_dt,
                        )
                        if triggered:
                            async with database.async_session_factory() as session:
                                from app.db.models import Order as OrderModel

                                for trig_res in triggered:
                                    order_row, trade_row, _snap = await persist_fill(
                                        session=session,
                                        simulator=sim,
                                        result=trig_res,
                                        mark_price=price,
                                    )
                                    await ws_hub.broadcast_sim_event(
                                        "sim.order_update",
                                        OrderOut.model_validate(order_row).model_dump(
                                            mode="json"
                                        ),
                                        ts_ms=event.ts_ms,
                                    )
                                    for c_id in trig_res.cancelled_order_ids:
                                        c_row = await session.get(OrderModel, c_id)
                                        if c_row is not None:
                                            await ws_hub.broadcast_sim_event(
                                                "sim.order_update",
                                                OrderOut.model_validate(c_row).model_dump(
                                                    mode="json"
                                                ),
                                                ts_ms=event.ts_ms,
                                            )
                                    if trade_row is not None:
                                        await ws_hub.broadcast_sim_event(
                                            "sim.trade",
                                            TradeOut.model_validate(trade_row).model_dump(
                                                mode="json"
                                            ),
                                            ts_ms=event.ts_ms,
                                        )
                            summary = sim.update_mark_price(event.symbol, price)
                            last_portfolio_emit[sim.run_id] = now_mono
                            last_snapshot_write[sim.run_id] = now_mono
                            await ws_hub.broadcast_sim_event(
                                "sim.portfolio",
                                summary.model_dump(mode="json"),
                                ts_ms=event.ts_ms,
                            )

                has_open = any(
                    o.symbol == event.symbol for o in sim.open_orders.values()
                )
                if has_open and not skip_triggers:
                    async with runtime.sim_lock:
                        matched = sim.match_open_orders(
                            symbol=event.symbol,
                            bid_price=bid,
                            ask_price=ask,
                            low_price=low_px,
                            high_price=high_px,
                            timestamp=event_dt,
                        )
                        if matched:
                            async with database.async_session_factory() as session:
                                for order_id, fill_res in matched:
                                    order_row, trade_row, _snap = await persist_limit_fill(
                                        session=session,
                                        simulator=sim,
                                        order_id=order_id,
                                        result=fill_res,
                                        mark_price=price,
                                    )
                                    if order_row is not None:
                                        await ws_hub.broadcast_sim_event(
                                            "sim.order_update",
                                            OrderOut.model_validate(order_row).model_dump(
                                                mode="json"
                                            ),
                                            ts_ms=event.ts_ms,
                                        )
                                    if trade_row is not None:
                                        await ws_hub.broadcast_sim_event(
                                            "sim.trade",
                                            TradeOut.model_validate(trade_row).model_dump(
                                                mode="json"
                                            ),
                                            ts_ms=event.ts_ms,
                                        )
                            summary = sim.update_mark_price(event.symbol, price)
                            last_portfolio_emit[sim.run_id] = now_mono
                            last_snapshot_write[sim.run_id] = now_mono
                            await ws_hub.broadcast_sim_event(
                                "sim.portfolio",
                                summary.model_dump(mode="json"),
                                ts_ms=event.ts_ms,
                            )

                if event.event_type == "market.ticker" and (
                    sim.symbol == event.symbol or event.symbol in sim.positions
                ):
                    summary = sim.update_mark_price(event.symbol, price)
                    last_ts = last_portfolio_emit.get(sim.run_id, 0.0)
                    if (now_mono - last_ts) >= 0.25:
                        last_portfolio_emit[sim.run_id] = now_mono
                        await ws_hub.broadcast_sim_event(
                            "sim.portfolio",
                            summary.model_dump(mode="json"),
                            ts_ms=event.ts_ms,
                        )

                    # Periodically persist equity snapshots for smooth Equity Curve charts
                    last_snap_ts = last_snapshot_write.get(sim.run_id, 0.0)
                    if (
                        runtime.active_run_id == sim.run_id
                        and (now_mono - last_snap_ts) >= snapshot_interval
                    ):
                        last_snapshot_write[sim.run_id] = now_mono
                        try:
                            async with database.async_session_factory() as session:
                                snap = sim.build_equity_snapshot(
                                    mark_price=price, timestamp=event_dt
                                )
                                session.add(snap)
                                await session.commit()
                        except Exception as exc:  # noqa: BLE001
                            logger.debug("Periodic equity snapshot skipped: %s", exc)

        runtime.attach_market_listener(_on_market_event, manage_stream=start_market_stream)
        if start_market_stream:
            await runtime.market_provider.start()
            if runtime.futures_context is not None:
                await runtime.futures_context.start()

        try:
            yield
        finally:
            await training_manager.stop()
            await agent_runner.stop(unload_model=True)
            runtime.detach_market_listener()
            if start_market_stream:
                if runtime.futures_context is not None:
                    await runtime.futures_context.stop()
                await runtime.market_provider.stop()
            await ws_hub.close_all()
            await database.engine.dispose()

    fastapi_app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    fastapi_app.include_router(markets_router, prefix=settings.api_v1_prefix)
    fastapi_app.include_router(runs_router, prefix=settings.api_v1_prefix)
    fastapi_app.include_router(models_router, prefix=settings.api_v1_prefix)
    fastapi_app.include_router(agent_router, prefix=settings.api_v1_prefix)
    fastapi_app.include_router(training_router, prefix=settings.api_v1_prefix)
    fastapi_app.include_router(ws_router)

    @fastapi_app.get("/health")
    @fastapi_app.get(f"{settings.api_v1_prefix}/health")
    async def health_check() -> dict[str, str]:
        """Return basic service liveness status."""
        return {"status": "ok"}

    return fastapi_app


app = create_app()
