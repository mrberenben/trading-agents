"""Typed WebSocket envelope schemas for real-time market and simulation broadcasts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class WSEnvelope(BaseModel):
    """Standard WebSocket message envelope pushed by /ws/stream."""

    type: str
    ts: int
    data: dict[str, Any]
