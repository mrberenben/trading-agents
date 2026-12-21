"""REST endpoints for simulation runs, orders, trades, decisions, and equity snapshots."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.ws import WebSocketHub
from app.config import settings
from app.db.database import get_db
from app.db.models import Decision, EquitySnapshot, Order, Run, Trade
from app.engine.simulator import PaperSimulator, persist_fill
from app.runtime import AppRuntime, get_runtime
from app.schemas.trading import (
    CreateRunRequest,
    DecisionOut,
    EquitySnapshotOut,
    OrderOut,
    OrderSide,
    OrderType,
    PaginatedDecisions,
    PaginatedEquity,
    PaginatedOrders,
    PaginatedTrades,
    PlaceOrderRequest,
    RunDetailOut,
    RunOut,
    TradeOut,
)

router = APIRouter(prefix="/runs", tags=["runs"])
SessionDep = Annotated[AsyncSession, Depends(get_db)]
RuntimeDep = Annotated[AppRuntime, Depends(get_runtime)]


async def _get_run_or_404(session: AsyncSession, run_id: int) -> Run:
    run = await session.get(Run, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return run


@router.get("", response_model=list[RunOut])
async def list_runs(
    session: SessionDep,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[RunOut]:
    """List simulation runs ordered from newest to oldest."""
    rows = (
        await session.scalars(
            select(Run).order_by(Run.id.desc()).offset(offset).limit(limit)
        )
    ).all()
    return [RunOut.model_validate(r) for r in rows]


@router.post("", response_model=RunDetailOut, status_code=201)
async def create_run(
    payload: CreateRunRequest,
    session: SessionDep,
    runtime: RuntimeDep,
) -> RunDetailOut:
    """Create a new paper-trading run and initialize its simulator and starting snapshot."""
    sym = payload.symbol.upper()
    run = Run(
        symbol=sym,
        timeframe=payload.timeframe,
        model_version_id=payload.model_version_id,
        thinking_enabled=payload.thinking_enabled,
        initial_capital=payload.initial_capital,
        status="RUNNING",
    )
    session.add(run)
    await session.flush()

    ticker = runtime.market_provider.get_latest_ticker(sym)
    mark_price = ticker.price if ticker else None

    sim = PaperSimulator(
        run_id=run.id,
        symbol=sym,
        initial_capital=run.initial_capital,
        fee_rate=settings.default_fee_rate,
        slippage_bps=settings.default_slippage_bps,
        benchmark_entry_price=mark_price,
    )
    if mark_price is not None:
        sim.update_mark_price(sym, mark_price)

    runtime.simulators[run.id] = sim

    snapshot = sim.build_equity_snapshot(mark_price=mark_price)
    session.add(snapshot)
    await session.commit()
    await session.refresh(run)

    return RunDetailOut(
        run=RunOut.model_validate(run),
        portfolio=sim.get_portfolio_summary(symbol=sym, mark_price=mark_price),
    )


@router.get("/{run_id}", response_model=RunDetailOut)
async def get_run_detail(
    run_id: int,
    session: SessionDep,
    runtime: RuntimeDep,
) -> RunDetailOut:
    """Fetch a run and its current live mark-to-market portfolio summary."""
    run = await _get_run_or_404(session, run_id)
    sim = await runtime.get_or_load_simulator(session, run)
    ticker = runtime.market_provider.get_latest_ticker(run.symbol)
    mark_price = ticker.price if ticker else None
    return RunDetailOut(
        run=RunOut.model_validate(run),
        portfolio=sim.get_portfolio_summary(symbol=run.symbol, mark_price=mark_price),
    )


@router.post("/{run_id}/orders", response_model=OrderOut, status_code=201)
async def place_simulated_order(
    run_id: int,
    payload: PlaceOrderRequest,
    request: Request,
    session: SessionDep,
    runtime: RuntimeDep,
) -> OrderOut:
    """Execute a simulated market order against live best bid/ask and broadcast WS updates."""
    if payload.order_type != OrderType.MARKET:
        raise HTTPException(
            status_code=400, detail="Only MARKET simulated orders are supported in M1."
        )

    run = await _get_run_or_404(session, run_id)
    sim = await runtime.get_or_load_simulator(session, run)
    sym = (payload.symbol or run.symbol).upper()

    ticker = runtime.market_provider.get_latest_ticker(sym)
    if ticker is None:
        markets = await runtime.market_provider.get_markets()
        matched = next((m for m in markets if m.symbol == sym), None)
        if matched is None:
            raise HTTPException(
                status_code=503,
                detail=f"No live market quote available for {sym}",
            )
        bid_price, ask_price, mark_price = matched.bid, matched.ask, matched.price
    else:
        bid_price, ask_price, mark_price = ticker.bid, ticker.ask, ticker.price

    filters = runtime.market_provider.get_symbol_filters(sym)

    if payload.side == OrderSide.BUY:
        if payload.notional_usdt is not None:
            notional = payload.notional_usdt
        elif payload.size_pct is not None:
            notional = sim.cash_usdt * payload.size_pct
        elif payload.qty is not None:
            notional = payload.qty * ask_price / (1.0 - sim.fee_rate)
        else:
            raise HTTPException(
                status_code=400,
                detail="BUY order requires one of notional_usdt, size_pct, or qty.",
            )
        result = sim.execute_market_buy(
            symbol=sym, ask_price=ask_price, notional_usdt=notional, filters=filters
        )
    else:
        if payload.qty is not None:
            result = sim.execute_market_sell(
                symbol=sym, bid_price=bid_price, qty=payload.qty, filters=filters
            )
        elif payload.size_pct is not None:
            result = sim.execute_market_sell(
                symbol=sym, bid_price=bid_price, size_pct=payload.size_pct, filters=filters
            )
        elif payload.notional_usdt is not None:
            qty = payload.notional_usdt / bid_price if bid_price > 0 else 0.0
            result = sim.execute_market_sell(
                symbol=sym, bid_price=bid_price, qty=qty, filters=filters
            )
        else:
            raise HTTPException(
                status_code=400,
                detail="SELL order requires one of qty, size_pct, or notional_usdt.",
            )

    order, trade, _snapshot = await persist_fill(
        session=session, simulator=sim, result=result, mark_price=mark_price
    )
    order_out = OrderOut.model_validate(order)
    portfolio = sim.get_portfolio_summary(symbol=run.symbol, mark_price=mark_price)

    ws_hub: WebSocketHub | None = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None:
        await ws_hub.broadcast_sim_event("sim.order_update", order_out.model_dump(mode="json"))
        if trade is not None:
            trade_out = TradeOut.model_validate(trade)
            await ws_hub.broadcast_sim_event("sim.trade", trade_out.model_dump(mode="json"))
        await ws_hub.broadcast_sim_event("sim.portfolio", portfolio.model_dump(mode="json"))

    return order_out


@router.get("/{run_id}/orders", response_model=PaginatedOrders)
async def list_run_orders(
    run_id: int,
    session: SessionDep,
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> PaginatedOrders:
    """Return paginated simulated orders for a run."""
    await _get_run_or_404(session, run_id)
    base_query = select(Order).where(Order.run_id == run_id)
    count_query = select(func.count(Order.id)).where(Order.run_id == run_id)
    if status:
        clean_status = status.upper()
        base_query = base_query.where(Order.status == clean_status)
        count_query = count_query.where(Order.status == clean_status)

    total = int((await session.scalar(count_query)) or 0)
    rows = (
        await session.scalars(base_query.order_by(Order.id.desc()).offset(offset).limit(limit))
    ).all()
    return PaginatedOrders(
        items=[OrderOut.model_validate(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{run_id}/trades", response_model=PaginatedTrades)
async def list_run_trades(
    run_id: int,
    session: SessionDep,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> PaginatedTrades:
    """Return paginated immutable trade fills for a run."""
    await _get_run_or_404(session, run_id)
    total = int(
        (await session.scalar(select(func.count(Trade.id)).where(Trade.run_id == run_id))) or 0
    )
    rows = (
        await session.scalars(
            select(Trade)
            .where(Trade.run_id == run_id)
            .order_by(Trade.id.desc())
            .offset(offset)
            .limit(limit)
        )
    ).all()
    return PaginatedTrades(
        items=[TradeOut.model_validate(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{run_id}/decisions", response_model=PaginatedDecisions)
async def list_run_decisions(
    run_id: int,
    session: SessionDep,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> PaginatedDecisions:
    """Return paginated LLM decisions logged for a run."""
    await _get_run_or_404(session, run_id)
    total = int(
        (await session.scalar(select(func.count(Decision.id)).where(Decision.run_id == run_id)))
        or 0
    )
    rows = (
        await session.scalars(
            select(Decision)
            .where(Decision.run_id == run_id)
            .order_by(Decision.id.desc())
            .offset(offset)
            .limit(limit)
        )
    ).all()
    return PaginatedDecisions(
        items=[DecisionOut.model_validate(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{run_id}/equity", response_model=PaginatedEquity)
async def list_run_equity(
    run_id: int,
    session: SessionDep,
    limit: int = Query(default=500, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
) -> PaginatedEquity:
    """Return chronological equity snapshots for charting against Buy-and-Hold."""
    await _get_run_or_404(session, run_id)
    total = int(
        (
            await session.scalar(
                select(func.count(EquitySnapshot.id)).where(EquitySnapshot.run_id == run_id)
            )
        )
        or 0
    )
    rows = (
        await session.scalars(
            select(EquitySnapshot)
            .where(EquitySnapshot.run_id == run_id)
            .order_by(EquitySnapshot.id.asc())
            .offset(offset)
            .limit(limit)
        )
    ).all()
    return PaginatedEquity(
        items=[EquitySnapshotOut.model_validate(r) for r in rows],
        total=total,
        limit=limit,
        offset=offset,
    )
