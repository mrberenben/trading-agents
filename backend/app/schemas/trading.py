"""Pydantic schemas for trading guardrails, paper execution, and run history."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Action(StrEnum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


class OrderStatus(StrEnum):
    OPEN = "OPEN"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class AgentIntent(BaseModel):
    """Raw structured decision expected from the trading LLM."""

    action: Action
    size_pct: float = 0.0
    confidence: float = 0.0
    reason: str = ""


class GuardrailConfig(BaseModel):
    """Deterministic risk and sizing bounds enforced before execution."""

    min_size_pct: float = Field(default=0.10, ge=0.0, le=1.0)
    max_size_pct: float = Field(default=0.50, ge=0.0, le=1.0)
    max_position_pct: float = Field(default=0.90, ge=0.0, le=1.0)
    min_order_usdt: float = Field(default=10.0, ge=0.0)
    cooldown_bars: int = Field(default=1, ge=0)


class GuardrailDecision(BaseModel):
    """Result of validating and clamping an LLM output through deterministic guardrails."""

    action: Action
    size_pct: float
    confidence: float
    reason: str
    valid_json: bool
    was_modified: bool = False
    original_action: Action | None = None
    reject_reason: str | None = None


class PositionOut(BaseModel):
    """Live mark-to-market view of a single open spot position."""

    symbol: str
    qty: float
    avg_entry_price: float
    mark_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float


class PortfolioSummary(BaseModel):
    """Real-time portfolio valuation and PnL summary for a simulation run."""

    run_id: int
    symbol: str
    cash_usdt: float
    position_qty: float
    avg_entry_price: float
    mark_price: float
    holdings_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    realized_pnl: float
    all_time_pnl: float
    all_time_pnl_pct: float
    total_equity: float
    initial_capital: float
    benchmark_equity: float
    cash_pct: float
    position_pct: float
    trade_count: int = 0
    closed_trade_count: int = 0
    win_count: int = 0
    win_rate: float = 0.0
    positions: list[PositionOut] = Field(default_factory=list)


class CreateRunRequest(BaseModel):
    """Payload to start a new isolated paper-trading run."""

    symbol: str = "BTCUSDT"
    timeframe: str = "5m"
    model_version_id: int | None = None
    thinking_enabled: bool = False
    initial_capital: float = Field(default=10_000.0, gt=0.0)


class PlaceOrderRequest(BaseModel):
    """Manual/mock simulated order request for testing and M2 verification."""

    symbol: str | None = None
    side: OrderSide
    size_pct: float | None = Field(default=None, gt=0.0, le=1.0)
    notional_usdt: float | None = Field(default=None, gt=0.0)
    qty: float | None = Field(default=None, gt=0.0)
    order_type: OrderType = OrderType.MARKET
    limit_price: float | None = Field(default=None, gt=0.0)


class RunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    symbol: str
    timeframe: str
    model_version_id: int | None
    thinking_enabled: bool
    initial_capital: float
    status: str
    started_at: datetime
    ended_at: datetime | None


class RunDetailOut(BaseModel):
    run: RunOut
    portfolio: PortfolioSummary | None = None


class OrderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int
    symbol: str
    side: str
    order_type: str
    status: str
    requested_qty: float
    filled_qty: float
    limit_price: float | None
    avg_fill_price: float | None
    fee_usdt: float
    reject_reason: str | None
    created_at: datetime
    filled_at: datetime | None


class TradeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int
    order_id: int
    symbol: str
    side: str
    qty: float
    price: float
    fee_usdt: float
    realized_pnl: float
    executed_at: datetime


class DecisionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int
    symbol: str
    timestamp: datetime
    state_json: str
    prompt_text: str
    thinking_text: str | None
    raw_output: str
    action: str
    size_pct: float
    confidence: float
    valid_json: bool
    latency_ms: float
    executed_order_id: int | None


class EquitySnapshotOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int
    timestamp: datetime
    cash_usdt: float
    holdings_value: float
    unrealized_pnl: float
    realized_pnl: float
    total_equity: float
    benchmark_equity: float


class PaginatedOrders(BaseModel):
    items: list[OrderOut]
    total: int
    limit: int
    offset: int


class PaginatedTrades(BaseModel):
    items: list[TradeOut]
    total: int
    limit: int
    offset: int


class PaginatedDecisions(BaseModel):
    items: list[DecisionOut]
    total: int
    limit: int
    offset: int


class PaginatedEquity(BaseModel):
    items: list[EquitySnapshotOut]
    total: int
    limit: int
    offset: int


class ModelVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    base_model: str
    adapter_path: str | None
    training_type: str
    metrics_json: str | None
    is_active: bool
    created_at: datetime


class ActivateModelRequest(BaseModel):
    model_version_id: int


class AgentStartRequest(BaseModel):
    """Payload for starting or resuming an agent simulation run."""

    symbol: str = "BTCUSDT"
    timeframe: str = "1m"
    decision_interval_sec: int = Field(default=60, ge=5, le=3600)
    model_version_id: int | None = None
    thinking_enabled: bool = False
    initial_capital: float = Field(default=10_000.0, gt=0.0)
    resume_if_paused: bool = True


class AgentStatusOut(BaseModel):
    """Live agent lifecycle status, active checkpoint, and portfolio snapshot."""

    status: str
    mode: str = "autonomous"
    decision_interval_sec: int = 60
    model_loaded: bool = False
    is_inferring: bool = False
    device: str | None = None
    last_error: str | None = None
    run: RunOut | None = None
    active_model: ModelVersionOut | None = None
    portfolio: PortfolioSummary | None = None
