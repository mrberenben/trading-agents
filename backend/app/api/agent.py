"""REST endpoints for agent simulation run lifecycle (/api/v1/agent/*)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.ws import WebSocketHub
from app.config import settings
from app.db.database import get_db
from app.db.models import ModelVersion, Run
from app.engine.runner import AgentRunner
from app.engine.simulator import PaperSimulator
from app.market.base import SUPPORTED_INTERVALS
from app.runtime import AppRuntime, get_runtime
from app.schemas.trading import (
    AgentConfigUpdateRequest,
    AgentStartRequest,
    AgentStatusOut,
    ModelVersionOut,
    RunOut,
)

router = APIRouter(prefix="/agent", tags=["agent"])
SessionDep = Annotated[AsyncSession, Depends(get_db)]
RuntimeDep = Annotated[AppRuntime, Depends(get_runtime)]


def _get_runner(request: Request) -> AgentRunner | None:
    return getattr(request.app.state, "agent_runner", None)


def _assert_not_training(request: Request) -> None:
    manager = getattr(request.app.state, "training_manager", None)
    if manager is not None and manager.is_training:
        raise HTTPException(
            status_code=409,
            detail="Cannot start live GPU inference while a retraining job is running.",
        )


async def _get_active_model(session: AsyncSession) -> ModelVersion | None:
    active = await session.scalar(
        select(ModelVersion).where(ModelVersion.is_active.is_(True)).limit(1)
    )
    if active is not None:
        return active
    return await session.scalar(select(ModelVersion).order_by(ModelVersion.id.asc()).limit(1))


async def _resolve_active_run(session: AsyncSession, runtime: AppRuntime) -> Run | None:
    if runtime.active_run_id is not None:
        run = await session.get(Run, runtime.active_run_id)
        if run is not None:
            return run
        runtime.active_run_id = None

    latest = await session.scalar(
        select(Run)
        .where(Run.status.in_(("RUNNING", "PAUSED")))
        .order_by(Run.id.desc())
        .limit(1)
    )
    if latest is not None:
        runtime.active_run_id = latest.id
        return latest

    return await session.scalar(select(Run).order_by(Run.id.desc()).limit(1))


async def _build_status(
    session: AsyncSession,
    runtime: AppRuntime,
    run: Run | None,
    request: Request,
) -> AgentStatusOut:
    active_model = await _get_active_model(session)
    model_out = ModelVersionOut.model_validate(active_model) if active_model else None

    runner = _get_runner(request)
    runner_info = (
        runner.get_status_info()
        if runner is not None
        else {
            "mode": "manual",
            "model_loaded": False,
            "is_inferring": False,
            "device": None,
            "last_error": None,
        }
    )

    if run is None:
        return AgentStatusOut(
            status="IDLE",
            mode=runner_info["mode"],
            decision_interval_sec=runtime.decision_interval_sec,
            model_loaded=runner_info["model_loaded"],
            is_inferring=runner_info["is_inferring"],
            device=runner_info["device"],
            last_error=runner_info["last_error"],
            run=None,
            active_model=model_out,
            portfolio=None,
        )

    sim = await runtime.get_or_load_simulator(session, run)
    ticker = runtime.market_provider.get_latest_ticker(run.symbol)
    mark_price = ticker.price if ticker else None
    portfolio = sim.get_portfolio_summary(symbol=run.symbol, mark_price=mark_price)

    return AgentStatusOut(
        status=run.status,
        mode=runner_info["mode"],
        decision_interval_sec=runtime.decision_interval_sec,
        model_loaded=runner_info["model_loaded"],
        is_inferring=runner_info["is_inferring"],
        device=runner_info["device"],
        last_error=runner_info["last_error"],
        run=RunOut.model_validate(run),
        active_model=model_out,
        portfolio=portfolio,
    )


async def _create_fresh_run(
    session: AsyncSession,
    runtime: AppRuntime,
    symbol: str,
    timeframe: str,
    model_version_id: int | None,
    thinking_enabled: bool,
    initial_capital: float,
    request: Request,
    risk_control_enabled: bool = True,
    risk_profile: str = "BALANCED",
    leverage: int = 25,
    tp_price_pct: float | None = None,
    sl_price_pct: float | None = None,
) -> Run:
    sym = symbol.upper()
    iv = timeframe if timeframe in SUPPORTED_INTERVALS else settings.default_kline_interval

    resolved_model_id = model_version_id
    if resolved_model_id is None:
        active_model = await _get_active_model(session)
        resolved_model_id = active_model.id if active_model else None

    feed_mode = runtime.market_mode
    run = Run(
        symbol=sym,
        timeframe=iv,
        model_version_id=resolved_model_id,
        thinking_enabled=thinking_enabled,
        initial_capital=initial_capital,
        status="RUNNING",
        feed_mode=feed_mode,
        risk_control_enabled=risk_control_enabled,
        risk_profile=str(risk_profile).upper(),
        leverage=max(5, min(100, int(leverage))),
        tp_price_pct=tp_price_pct,
        sl_price_pct=sl_price_pct,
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
    runtime.active_run_id = run.id

    snapshot = sim.build_equity_snapshot(mark_price=mark_price)
    session.add(snapshot)
    await session.commit()
    await session.refresh(run)

    ws_hub: WebSocketHub | None = getattr(request.app.state, "ws_hub", None)
    if ws_hub is not None:
        portfolio = sim.get_portfolio_summary(symbol=sym, mark_price=mark_price)
        await ws_hub.broadcast_sim_event("sim.portfolio", portfolio.model_dump(mode="json"))

    return run


@router.get("/status", response_model=AgentStatusOut)
async def get_agent_status(
    request: Request,
    session: SessionDep,
    runtime: RuntimeDep,
) -> AgentStatusOut:
    """Return current simulation run state, active checkpoint, and live portfolio."""
    run = await _resolve_active_run(session, runtime)
    return await _build_status(session, runtime, run, request)


@router.patch("/config", response_model=AgentStatusOut)
async def update_agent_config(
    payload: AgentConfigUpdateRequest,
    request: Request,
    session: SessionDep,
    runtime: RuntimeDep,
) -> AgentStatusOut:
    """Update live decision interval, thinking mode, and risk control without restarting the run."""
    runner = _get_runner(request)
    if payload.decision_interval_sec is not None:
        runtime.decision_interval_sec = payload.decision_interval_sec
        if runner is not None:
            runner.update_interval(payload.decision_interval_sec)

    run = await _resolve_active_run(session, runtime)
    if run is not None:
        dirty = False
        if payload.thinking_enabled is not None:
            run.thinking_enabled = payload.thinking_enabled
            dirty = True
        if payload.risk_control_enabled is not None:
            run.risk_control_enabled = payload.risk_control_enabled
            dirty = True
        if payload.risk_profile is not None:
            run.risk_profile = payload.risk_profile.value
            dirty = True
        if payload.leverage is not None:
            run.leverage = max(5, min(100, int(payload.leverage)))
            dirty = True
        if "tp_price_pct" in payload.model_fields_set:
            run.tp_price_pct = payload.tp_price_pct
            dirty = True
        if "sl_price_pct" in payload.model_fields_set:
            run.sl_price_pct = payload.sl_price_pct
            dirty = True
        if dirty:
            await session.commit()
            await session.refresh(run)

    return await _build_status(session, runtime, run, request)


@router.post("/start", response_model=AgentStatusOut)
async def start_agent(
    payload: AgentStartRequest,
    request: Request,
    session: SessionDep,
    runtime: RuntimeDep,
) -> AgentStatusOut:
    """Start a new simulation run or resume a paused run and kick off the AI loop."""
    _assert_not_training(request)
    if payload.timeframe not in SUPPORTED_INTERVALS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported timeframe '{payload.timeframe}'.",
        )

    runtime.decision_interval_sec = payload.decision_interval_sec
    runner = _get_runner(request)

    existing = await _resolve_active_run(session, runtime)
    if existing is not None and existing.status == "PAUSED" and payload.resume_if_paused:
        existing.status = "RUNNING"
        runtime.run_statuses[existing.id] = "RUNNING"
        existing.symbol = payload.symbol.upper()
        existing.timeframe = payload.timeframe
        existing.thinking_enabled = payload.thinking_enabled
        existing.risk_control_enabled = payload.risk_control_enabled
        existing.risk_profile = payload.risk_profile.value
        existing.leverage = payload.leverage
        existing.tp_price_pct = payload.tp_price_pct
        existing.sl_price_pct = payload.sl_price_pct
        if payload.model_version_id is not None:
            existing.model_version_id = payload.model_version_id
        await session.commit()
        await session.refresh(existing)
        await runtime.market_provider.ensure_kline_stream(existing.symbol, existing.timeframe)
        if runner is not None:
            await runner.start_run(existing.id, runtime.decision_interval_sec)
        return await _build_status(session, runtime, existing, request)

    if existing is not None and existing.status in ("RUNNING", "PAUSED"):
        if runner is not None:
            await runner.pause()
        existing.status = "STOPPED"
        existing.ended_at = datetime.now(UTC)
        runtime.run_statuses[existing.id] = "STOPPED"
        runtime.simulators.pop(existing.id, None)

    run = await _create_fresh_run(
        session=session,
        runtime=runtime,
        symbol=payload.symbol,
        timeframe=payload.timeframe,
        model_version_id=payload.model_version_id,
        thinking_enabled=payload.thinking_enabled,
        initial_capital=payload.initial_capital,
        request=request,
        risk_control_enabled=payload.risk_control_enabled,
        risk_profile=payload.risk_profile.value,
        leverage=payload.leverage,
        tp_price_pct=payload.tp_price_pct,
        sl_price_pct=payload.sl_price_pct,
    )
    await runtime.market_provider.ensure_kline_stream(run.symbol, run.timeframe)
    if runner is not None:
        await runner.start_run(run.id, runtime.decision_interval_sec)
    return await _build_status(session, runtime, run, request)


@router.post("/pause", response_model=AgentStatusOut)
async def pause_agent(
    request: Request,
    session: SessionDep,
    runtime: RuntimeDep,
) -> AgentStatusOut:
    """Pause the active simulation run and suspend autonomous decision ticks."""
    run = await _resolve_active_run(session, runtime)
    if run is None:
        raise HTTPException(status_code=404, detail="No active simulation run to pause.")
    runner = _get_runner(request)
    if runner is not None:
        await runner.pause()
    if run.status == "RUNNING":
        run.status = "PAUSED"
        runtime.run_statuses[run.id] = "PAUSED"
        await session.commit()
        await session.refresh(run)
    return await _build_status(session, runtime, run, request)


@router.post("/stop", response_model=AgentStatusOut)
async def stop_agent(
    request: Request,
    session: SessionDep,
    runtime: RuntimeDep,
) -> AgentStatusOut:
    """Stop the active simulation run and halt the autonomous runner loop."""
    run = await _resolve_active_run(session, runtime)
    if run is None:
        raise HTTPException(status_code=404, detail="No active simulation run to stop.")
    runner = _get_runner(request)
    if runner is not None:
        await runner.stop(unload_model=False)
    if run.status != "STOPPED":
        run.status = "STOPPED"
        run.ended_at = datetime.now(UTC)
        runtime.run_statuses[run.id] = "STOPPED"
        runtime.simulators.pop(run.id, None)
        await session.commit()
        await session.refresh(run)
    return await _build_status(session, runtime, run, request)


@router.post("/reset", response_model=AgentStatusOut)
async def reset_agent(
    request: Request,
    session: SessionDep,
    runtime: RuntimeDep,
    payload: AgentStartRequest | None = None,
) -> AgentStatusOut:
    """Stop any current run and start a fresh autonomous paper-trading run."""
    _assert_not_training(request)
    runner = _get_runner(request)
    if runner is not None:
        await runner.pause()

    existing = await _resolve_active_run(session, runtime)
    if existing is not None and existing.status != "STOPPED":
        existing.status = "STOPPED"
        existing.ended_at = datetime.now(UTC)
        runtime.run_statuses[existing.id] = "STOPPED"
        runtime.simulators.pop(existing.id, None)

    symbol = payload.symbol if payload else (existing.symbol if existing else "BTCUSDT")
    timeframe = payload.timeframe if payload else (existing.timeframe if existing else "1m")
    model_id = (
        payload.model_version_id
        if payload and payload.model_version_id is not None
        else (existing.model_version_id if existing else None)
    )
    thinking = (
        payload.thinking_enabled
        if payload is not None
        else (existing.thinking_enabled if existing else False)
    )
    initial_capital = (
        payload.initial_capital
        if payload is not None
        else (existing.initial_capital if existing else settings.default_initial_capital)
    )
    if payload is not None:
        runtime.decision_interval_sec = payload.decision_interval_sec

    risk_control = (
        payload.risk_control_enabled
        if payload is not None
        else (existing.risk_control_enabled if existing else True)
    )
    risk_profile = (
        payload.risk_profile.value
        if payload is not None
        else (existing.risk_profile if existing else "BALANCED")
    )
    leverage = (
        payload.leverage
        if payload is not None
        else (existing.leverage if existing else settings.default_leverage)
    )
    tp_pct = (
        payload.tp_price_pct
        if payload is not None
        else (existing.tp_price_pct if existing else None)
    )
    sl_pct = (
        payload.sl_price_pct
        if payload is not None
        else (existing.sl_price_pct if existing else None)
    )

    run = await _create_fresh_run(
        session=session,
        runtime=runtime,
        symbol=symbol,
        timeframe=timeframe,
        model_version_id=model_id,
        thinking_enabled=thinking,
        initial_capital=initial_capital,
        request=request,
        risk_control_enabled=risk_control,
        risk_profile=risk_profile,
        leverage=leverage,
        tp_price_pct=tp_pct,
        sl_price_pct=sl_pct,
    )
    await runtime.market_provider.ensure_kline_stream(run.symbol, run.timeframe)
    if runner is not None:
        await runner.start_run(run.id, runtime.decision_interval_sec)
    return await _build_status(session, runtime, run, request)
