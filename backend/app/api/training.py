"""REST endpoints for triggering and monitoring isolated M5 retraining jobs."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db
from app.db.models import ModelVersion, Run
from app.engine.trainer import TrainingManager
from app.schemas.trading import RetrainRequest, TrainingJobOut

router = APIRouter(prefix="/training", tags=["training"])
SessionDep = Annotated[AsyncSession, Depends(get_db)]


def _get_training_manager(request: Request) -> TrainingManager:
    manager: TrainingManager | None = getattr(request.app.state, "training_manager", None)
    if manager is None:
        raise HTTPException(status_code=503, detail="Training manager is not initialized.")
    return manager


@router.get("/jobs", response_model=list[TrainingJobOut])
async def list_training_jobs(request: Request) -> list[TrainingJobOut]:
    """List recent retraining jobs ordered newest-first."""
    manager = _get_training_manager(request)
    return manager.list_jobs()


@router.get("/jobs/{job_id}", response_model=TrainingJobOut)
async def get_training_job(job_id: str, request: Request) -> TrainingJobOut:
    """Fetch live status, stage progress, and log tail for a retraining job."""
    manager = _get_training_manager(request)
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job '{job_id}' not found.")
    return job


@router.post("/retrain", response_model=TrainingJobOut, status_code=202)
async def trigger_retrain(
    payload: RetrainRequest,
    request: Request,
    session: SessionDep,
) -> TrainingJobOut:
    """Pause live GPU inference, unload weights, and start an isolated retraining subprocess."""
    manager = _get_training_manager(request)
    if manager.is_training:
        raise HTTPException(
            status_code=409,
            detail="A retraining job is already running. Wait for it to finish.",
        )

    # Resolve base model + optional base LoRA adapter from DB
    base_ver: ModelVersion | None = None
    if payload.base_model_version_id is not None:
        base_ver = await session.get(ModelVersion, payload.base_model_version_id)
        if base_ver is None:
            raise HTTPException(
                status_code=404,
                detail=f"Base model version {payload.base_model_version_id} not found.",
            )
    else:
        base_ver = await session.scalar(
            select(ModelVersion).where(ModelVersion.is_active.is_(True)).limit(1)
        )
        if base_ver is None:
            base_ver = await session.scalar(
                select(ModelVersion).order_by(ModelVersion.id.asc()).limit(1)
            )

    base_model = base_ver.base_model if base_ver is not None else "Qwen/Qwen3-0.6B"
    base_adapter_path = base_ver.adapter_path if base_ver is not None else None

    # Pause any RUNNING simulation run in DB so UI reflects the VRAM handoff accurately
    running_runs = (
        await session.scalars(select(Run).where(Run.status == "RUNNING"))
    ).all()
    if running_runs:
        for run in running_runs:
            run.status = "PAUSED"
        await session.commit()

    try:
        return await manager.start_retrain(
            req=payload,
            base_model=base_model,
            base_adapter_path=base_adapter_path,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
