"""FastAPI application entrypoint, lifespan hooks, market data wiring, and routers."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import (
    WebSocketHub,
    agent_router,
    markets_router,
    models_router,
    runs_router,
    ws_router,
)
from app.config import settings
from app.db import database
from app.db.database import init_db
from app.engine.runner import AgentRunner, ModelFactory
from app.market.base import MarketDataProvider, MarketEvent
from app.runtime import AppRuntime, build_default_market_provider

logger = logging.getLogger(__name__)


def create_app(
    market_provider: MarketDataProvider | None = None,
    start_market_stream: bool = True,
    model_factory: ModelFactory | None = None,
    enable_agent_runner: bool = True,
) -> FastAPI:
    """Application factory supporting custom market providers and model factories for tests."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        await init_db()

        provider = market_provider or build_default_market_provider()
        ws_hub = WebSocketHub()
        runtime = AppRuntime(market_provider=provider)
        agent_runner = AgentRunner(
            runtime=runtime,
            ws_hub=ws_hub,
            model_factory=model_factory,
            enabled=enable_agent_runner,
        )

        fastapi_app.state.ws_hub = ws_hub
        fastapi_app.state.runtime = runtime
        fastapi_app.state.agent_runner = agent_runner

        last_portfolio_emit: dict[int, float] = {}

        async def _on_market_event(event: MarketEvent) -> None:
            await ws_hub.broadcast_market_event(event)
            if event.event_type == "market.ticker":
                price = float(event.data.get("price") or 0.0)
                if price > 0:
                    now_mono = time.monotonic()
                    for sim in list(runtime.simulators.values()):
                        if sim.symbol == event.symbol or event.symbol in sim.positions:
                            summary = sim.update_mark_price(event.symbol, price)
                            last_ts = last_portfolio_emit.get(sim.run_id, 0.0)
                            if (now_mono - last_ts) >= 0.25:
                                last_portfolio_emit[sim.run_id] = now_mono
                                await ws_hub.broadcast_sim_event(
                                    "sim.portfolio",
                                    summary.model_dump(mode="json"),
                                    ts_ms=event.ts_ms,
                                )

        unsubscribe = provider.subscribe(_on_market_event)
        if start_market_stream:
            await provider.start()

        try:
            yield
        finally:
            await agent_runner.stop(unload_model=True)
            unsubscribe()
            if start_market_stream:
                await provider.stop()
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
    fastapi_app.include_router(ws_router)

    @fastapi_app.get("/health")
    @fastapi_app.get(f"{settings.api_v1_prefix}/health")
    async def health_check() -> dict[str, str]:
        """Return basic service liveness status."""
        return {"status": "ok"}

    return fastapi_app


app = create_app()
