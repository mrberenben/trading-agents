"""REST endpoints for simulation runs, orders, trades, decisions, and equity snapshots."""

from __future__ import annotations

import csv
import io
import json
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.ws import WebSocketHub
from app.config import settings
from app.db.database import get_db
from app.db.models import Decision, EquitySnapshot, Order, Run, Trade
from app.engine.simulator import PaperSimulator, persist_fill
from app.runtime import AppRuntime, get_runtime
from app.schemas.trading import (
    ClosePositionRequest,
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
    PositionSide,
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
    """List simulation runs ordered from newest to oldest with decision/trade counts."""
    rows = (
        await session.scalars(
            select(Run).order_by(Run.id.desc()).offset(offset).limit(limit)
        )
    ).all()
    if not rows:
        return []

    run_ids = [r.id for r in rows]
    dec_counts = dict(
        (
            await session.execute(
                select(Decision.run_id, func.count(Decision.id))
                .where(Decision.run_id.in_(run_ids))
                .group_by(Decision.run_id)
            )
        ).all()
    )
    trade_counts = dict(
        (
            await session.execute(
                select(Trade.run_id, func.count(Trade.id))
                .where(Trade.run_id.in_(run_ids))
                .group_by(Trade.run_id)
            )
        ).all()
    )

    result: list[RunOut] = []
    for row in rows:
        item = RunOut.model_validate(row)
        item.decision_count = int(dec_counts.get(row.id, 0))
        item.trade_count = int(trade_counts.get(row.id, 0))
        result.append(item)
    return result


@router.post("", response_model=RunDetailOut, status_code=201)
async def create_run(
    payload: CreateRunRequest,
    session: SessionDep,
    runtime: RuntimeDep,
) -> RunDetailOut:
    """Create a new paper-trading run and initialize its simulator and starting snapshot."""
    sym = payload.symbol.upper()
    feed_mode = runtime.market_mode
    run = Run(
        symbol=sym,
        timeframe=payload.timeframe,
        model_version_id=payload.model_version_id,
        thinking_enabled=payload.thinking_enabled,
        initial_capital=payload.initial_capital,
        status="RUNNING",
        feed_mode=feed_mode,
        risk_control_enabled=payload.risk_control_enabled,
        risk_profile=payload.risk_profile.value,
        leverage=payload.leverage,
        tp_price_pct=payload.tp_price_pct,
        sl_price_pct=payload.sl_price_pct,
    )
    session.add(run)
    await session.flush()

    ticker = runtime.market_provider.get_latest_ticker(sym)
    mark_price = ticker.price if ticker else None

    sim = PaperSimulator(
        run_id=run.id,
        symbol=sym,
        initial_capital=run.initial_capital,
        fee_rate=settings.default_taker_fee_rate,
        maker_fee_rate=settings.default_maker_fee_rate,
        slippage_bps=settings.default_slippage_bps,
        maintenance_margin_rate=settings.default_maintenance_margin_rate,
        benchmark_entry_price=mark_price,
        feed_mode=feed_mode,
    )
    if mark_price is not None:
        sim.update_mark_price(sym, mark_price)

    runtime.simulators[run.id] = sim
    runtime.run_statuses[run.id] = run.status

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
    """Execute a simulated MARKET or LIMIT order and broadcast WS updates."""
    run = await _get_run_or_404(session, run_id)
    run_feed = getattr(run, "feed_mode", None) or "live"
    if run_feed != runtime.market_mode:
        raise HTTPException(
            status_code=409,
            detail=f"Run #{run_id} belongs to '{run_feed}' feed mode; switch back from '{runtime.market_mode}' or start a new run.",
        )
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
    lev = max(1, min(100, int(payload.leverage)))

    async with runtime.sim_lock:
        pos = sim.get_position(sym)
        if payload.order_type == OrderType.LIMIT:
            if payload.limit_price is None or payload.limit_price <= 0:
                raise HTTPException(
                    status_code=400,
                    detail="LIMIT order requires a positive limit_price.",
                )
            result = sim.prepare_limit_order(
                symbol=sym,
                side=payload.side,
                position_side=payload.position_side,
                leverage=lev,
                reduce_only=payload.reduce_only,
                limit_price=payload.limit_price,
                bid_price=bid_price,
                ask_price=ask_price,
                margin_usdt=payload.margin_usdt,
                notional_usdt=payload.notional_usdt,
                qty=payload.qty,
                size_pct=payload.size_pct,
                take_profit_price=payload.take_profit_price,
                stop_loss_price=payload.stop_loss_price,
                tp_price_pct=payload.tp_price_pct,
                sl_price_pct=payload.sl_price_pct,
                filters=filters,
            )
        elif payload.reduce_only or (
            payload.position_side is None
            and payload.side == OrderSide.SELL
            and pos.qty > 0
            and pos.side == PositionSide.LONG
        ):
            exit_price = bid_price if pos.side != PositionSide.SHORT else ask_price
            if payload.qty is not None:
                result = sim.close_position(
                    symbol=sym, price=exit_price, qty=payload.qty, filters=filters
                )
            elif payload.size_pct is not None:
                result = sim.close_position(
                    symbol=sym, price=exit_price, size_pct=payload.size_pct, filters=filters
                )
            elif payload.notional_usdt is not None:
                qty = payload.notional_usdt / exit_price if exit_price > 0 else 0.0
                result = sim.close_position(
                    symbol=sym, price=exit_price, qty=qty, filters=filters
                )
            else:
                result = sim.close_position(
                    symbol=sym, price=exit_price, size_pct=1.0, filters=filters
                )
        else:
            target_side = payload.position_side or (
                PositionSide.LONG if payload.side == OrderSide.BUY else PositionSide.SHORT
            )
            entry_price = ask_price if target_side == PositionSide.LONG else bid_price
            if payload.margin_usdt is not None:
                margin_budget = payload.margin_usdt
            elif payload.size_pct is not None:
                margin_budget = sim.available_cash_usdt * payload.size_pct
            elif payload.notional_usdt is not None:
                margin_budget = payload.notional_usdt / float(lev)
            elif payload.qty is not None:
                req_notional = payload.qty * entry_price
                margin_budget = (req_notional / float(lev)) + (req_notional * sim.fee_rate)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Opening order requires one of margin_usdt, size_pct, notional_usdt, or qty.",
                )
            result = sim.open_position(
                symbol=sym,
                side=target_side,
                price=entry_price,
                margin_usdt=margin_budget,
                leverage=lev,
                filters=filters,
                take_profit_price=payload.take_profit_price,
                stop_loss_price=payload.stop_loss_price,
                tp_price_pct=payload.tp_price_pct,
                sl_price_pct=payload.sl_price_pct,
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


@router.post("/{run_id}/positions/{symbol}/close", response_model=OrderOut)
async def close_simulated_position(
    run_id: int,
    symbol: str,
    request: Request,
    session: SessionDep,
    runtime: RuntimeDep,
    payload: ClosePositionRequest | None = None,
) -> OrderOut:
    """Close all or part of an open leveraged position at current market price."""
    run = await _get_run_or_404(session, run_id)
    run_feed = getattr(run, "feed_mode", None) or "live"
    if run_feed != runtime.market_mode:
        raise HTTPException(
            status_code=409,
            detail=f"Run #{run_id} belongs to '{run_feed}' feed mode; switch back from '{runtime.market_mode}' or start a new run.",
        )
    sim = await runtime.get_or_load_simulator(session, run)
    sym = symbol.upper()

    ticker = runtime.market_provider.get_latest_ticker(sym)
    if ticker is None:
        markets = await runtime.market_provider.get_markets()
        matched = next((m for m in markets if m.symbol == sym), None)
        if matched is None:
            raise HTTPException(status_code=503, detail=f"No live market quote available for {sym}")
        bid_price, ask_price, mark_price = matched.bid, matched.ask, matched.price
    else:
        bid_price, ask_price, mark_price = ticker.bid, ticker.ask, ticker.price

    filters = runtime.market_provider.get_symbol_filters(sym)
    size_pct = payload.size_pct if payload is not None else 1.0

    async with runtime.sim_lock:
        pos = sim.get_position(sym)
        if pos.qty <= 0 or pos.side == PositionSide.FLAT:
            raise HTTPException(
                status_code=404, detail=f"No open position for {sym} in run {run_id}."
            )
        exit_price = bid_price if pos.side == PositionSide.LONG else ask_price
        result = sim.close_position(
            symbol=sym,
            price=exit_price,
            size_pct=size_pct,
            filters=filters,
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


@router.delete("/{run_id}/orders/{order_id}", response_model=OrderOut)
async def cancel_simulated_order(
    run_id: int,
    order_id: int,
    request: Request,
    session: SessionDep,
    runtime: RuntimeDep,
) -> OrderOut:
    """Cancel a resting OPEN simulated LIMIT order and release its reserved funds/inventory."""
    run = await _get_run_or_404(session, run_id)
    order = await session.get(Order, order_id)
    if order is None or order.run_id != run_id:
        raise HTTPException(status_code=404, detail=f"Order {order_id} not found in run {run_id}")
    if order.status != "OPEN":
        raise HTTPException(
            status_code=409,
            detail=f"Order {order_id} cannot be cancelled (status is {order.status}).",
        )

    sim = await runtime.get_or_load_simulator(session, run)
    async with runtime.sim_lock:
        sim.cancel_open_order(order.id)
        order.status = "CANCELLED"
        await session.commit()
        await session.refresh(order)

    order_out = OrderOut.model_validate(order)
    ticker = runtime.market_provider.get_latest_ticker(run.symbol)
    mark_price = ticker.price if ticker else None
    portfolio = sim.get_portfolio_summary(symbol=run.symbol, mark_price=mark_price)

    ws_hub: WebSocketHub | None = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None:
        await ws_hub.broadcast_sim_event("sim.order_update", order_out.model_dump(mode="json"))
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


@router.get("/{run_id}/export")
async def export_run_data(
    run_id: int,
    session: SessionDep,
    kind: Literal["trades", "decisions"] = Query(default="trades"),
    export_format: Literal["csv", "jsonl"] = Query(default="csv", alias="format"),
) -> Response:
    """Export chronological trade history or AI decision logs for a run as CSV or JSONL."""
    await _get_run_or_404(session, run_id)

    records: list[dict[str, object]]
    fieldnames: list[str]
    if kind == "trades":
        rows = (
            await session.scalars(
                select(Trade).where(Trade.run_id == run_id).order_by(Trade.id.asc())
            )
        ).all()
        fieldnames = [
            "id",
            "run_id",
            "order_id",
            "symbol",
            "side",
            "position_side",
            "leverage",
            "margin_released",
            "qty",
            "price",
            "fee_usdt",
            "realized_pnl",
            "executed_at",
        ]
        records = [TradeOut.model_validate(r).model_dump(mode="json") for r in rows]
    else:
        rows = (
            await session.scalars(
                select(Decision).where(Decision.run_id == run_id).order_by(Decision.id.asc())
            )
        ).all()
        fieldnames = [
            "id",
            "run_id",
            "symbol",
            "timestamp",
            "action",
            "size_pct",
            "confidence",
            "valid_json",
            "latency_ms",
            "executed_order_id",
            "thinking_text",
            "raw_output",
            "state_json",
        ]
        records = [
            {k: v for k, v in DecisionOut.model_validate(r).model_dump(mode="json").items() if k in fieldnames}
            for r in rows
        ]

    filename = f"run_{run_id}_{kind}.{export_format}"
    if export_format == "jsonl":
        body = "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records)
        if body:
            body += "\n"
        media_type = "application/x-ndjson; charset=utf-8"
    else:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)
        body = buf.getvalue()
        media_type = "text/csv; charset=utf-8"

    return Response(
        content=body,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )
