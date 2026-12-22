"""REST endpoints for public crypto market data (/api/v1/markets)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.api.ws import WebSocketHub
from app.market.base import SUPPORTED_INTERVALS
from app.market.binance import BinanceRateLimitError
from app.runtime import AppRuntime, get_runtime
from app.schemas.market import (
    Candle,
    MarketModeStatus,
    MarketSummary,
    OrderBookSnapshot,
    ReplayControlRequest,
    SwitchMarketModeRequest,
    SymbolFilters,
)

router = APIRouter(prefix="/markets", tags=["markets"])
RuntimeDep = Annotated[AppRuntime, Depends(get_runtime)]


@router.get("", response_model=list[MarketSummary])
async def list_markets(runtime: RuntimeDep) -> list[MarketSummary]:
    """Return supported crypto assets with live price, bid/ask, 24h change %, and volume."""
    try:
        return await runtime.market_provider.get_markets()
    except BinanceRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(int(exc.retry_after_sec))},
        ) from exc


@router.get("/mode", response_model=MarketModeStatus)
async def get_market_mode(
    runtime: RuntimeDep,
    symbol: str = Query(default="BTCUSDT"),
) -> MarketModeStatus:
    """Return current feed mode (live Binance vs historical Parquet replay) and replay status."""
    return runtime.get_market_mode_status(focus_symbol=symbol)


@router.post("/mode", response_model=MarketModeStatus)
async def switch_market_mode(
    payload: SwitchMarketModeRequest,
    request: Request,
    runtime: RuntimeDep,
) -> MarketModeStatus:
    """Hot-swap the market data feed between Live Binance and Historical Parquet Replay."""
    if payload.interval not in SUPPORTED_INTERVALS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported interval '{payload.interval}'.",
        )
    try:
        status = await runtime.switch_market_mode(
            mode=payload.mode,
            interval=payload.interval,
            speed_multiplier=payload.speed_multiplier,
            preset=payload.preset,
            focus_symbol=payload.focus_symbol,
            paused=payload.paused,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ws_hub: WebSocketHub | None = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None:
        await ws_hub.broadcast_sim_event("market.mode", status.model_dump(mode="json"))
    return status


@router.post("/replay/control", response_model=MarketModeStatus)
async def control_market_replay(
    payload: ReplayControlRequest,
    request: Request,
    runtime: RuntimeDep,
) -> MarketModeStatus:
    """Pause, resume, adjust playback speed (10x-60x), or seek while Replay Mode is active."""
    try:
        status = await runtime.control_replay(
            action=payload.action,
            speed_multiplier=payload.speed_multiplier,
            preset=payload.preset,
            focus_symbol=payload.focus_symbol,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ws_hub: WebSocketHub | None = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None:
        await ws_hub.broadcast_sim_event("market.mode", status.model_dump(mode="json"))
    return status


@router.get("/{symbol}/candles", response_model=list[Candle])
async def get_symbol_candles(
    symbol: str,
    runtime: RuntimeDep,
    interval: str = Query(default="1m"),
    limit: int = Query(default=300, ge=1, le=1000),
) -> list[Candle]:
    """Return historical + latest OHLCV klines for chart initialization."""
    if interval not in SUPPORTED_INTERVALS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported interval '{interval}'. Allowed: {sorted(SUPPORTED_INTERVALS)}",
        )
    try:
        return await runtime.market_provider.get_candles(
            symbol=symbol.upper(), interval=interval, limit=limit
        )
    except BinanceRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(int(exc.retry_after_sec))},
        ) from exc


@router.get("/{symbol}/orderbook", response_model=OrderBookSnapshot)
async def get_symbol_orderbook(
    symbol: str,
    runtime: RuntimeDep,
    depth: int = Query(default=20, ge=1, le=100),
) -> OrderBookSnapshot:
    """Return top-N order book depth snapshot and spread for a symbol."""
    try:
        return await runtime.market_provider.get_orderbook(symbol=symbol.upper(), depth=depth)
    except BinanceRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(int(exc.retry_after_sec))},
        ) from exc


@router.get("/{symbol}/filters", response_model=SymbolFilters)
async def get_symbol_filters(
    symbol: str,
    runtime: RuntimeDep,
) -> SymbolFilters:
    """Return cached Binance exchangeInfo filters (tickSize, stepSize, minNotional)."""
    sym = symbol.upper()
    cached = runtime.market_provider.get_symbol_filters(sym)
    if cached is not None:
        return cached
    try:
        info = await runtime.market_provider.get_exchange_info([sym])
    except BinanceRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(int(exc.retry_after_sec))},
        ) from exc
    if sym not in info:
        raise HTTPException(status_code=404, detail=f"Exchange filters not found for {sym}")
    return info[sym]
