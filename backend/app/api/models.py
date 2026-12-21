"""REST endpoints for listing and activating registered model/LoRA checkpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db
from app.db.models import ModelVersion
from app.engine.runner import AgentRunner
from app.schemas.trading import ActivateModelRequest, ModelVersionOut

router = APIRouter(prefix="/models", tags=["models"])
SessionDep = Annotated[AsyncSession, Depends(get_db)]


@router.get("", response_model=list[ModelVersionOut])
async def list_models(session: SessionDep) -> list[ModelVersionOut]:
    """List all registered base models and fine-tuned LoRA adapters."""
    rows = (
        await session.scalars(select(ModelVersion).order_by(ModelVersion.id.asc()))
    ).all()
    return [ModelVersionOut.model_validate(row) for row in rows]


@router.post("/activate", response_model=ModelVersionOut)
async def activate_model(
    payload: ActivateModelRequest,
    request: Request,
    session: SessionDep,
) -> ModelVersionOut:
    """Set the selected model checkpoint as active for subsequent agent runs."""
    target = await session.get(ModelVersion, payload.model_version_id)
    if target is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model version {payload.model_version_id} not found",
        )

    rows = (await session.scalars(select(ModelVersion))).all()
    for row in rows:
        row.is_active = row.id == target.id

    await session.commit()
    await session.refresh(target)

    runner: AgentRunner | None = getattr(request.app.state, "agent_runner", None)
    if runner is not None:
        await runner.switch_model(target.base_model, target.adapter_path)

    return ModelVersionOut.model_validate(target)
