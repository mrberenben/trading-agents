"""Pydantic schemas for trading guardrails, paper execution, and run history."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Action(StrEnum):
    OPEN_LONG = "OPEN_LONG"
    OPEN_SHORT = "OPEN_SHORT"
    CLOSE = "CLOSE"
    HOLD = "HOLD"
    # Legacy spot action aliases accepted for existing v1 LoRA checkpoints
    BUY = "BUY"
    SELL = "SELL"


class PositionSide(StrEnum):
    FLAT = "FLAT"
    LONG = "LONG"
    SHORT = "SHORT"


class RiskProfile(StrEnum):
    SAFE = "SAFE"
    MODERATE = "MODERATE"
    BALANCED = "BALANCED"
    HIGH_RISK = "HIGH_RISK"
    EXTREME = "EXTREME"


class RiskPreset(BaseModel):
    """Preset leverage, margin caps, and auto TP/SL price percentages for a risk slider tier."""

    profile: RiskProfile
    leverage: int = Field(ge=5, le=100)
    max_margin_pct: float = Field(gt=0.0, le=1.0)
    max_total_margin_pct: float = Field(gt=0.0, le=1.0)
    tp_price_pct: float = Field(gt=0.0, le=50.0)
    sl_price_pct: float = Field(gt=0.0, le=50.0)


RISK_PROFILES: dict[RiskProfile, RiskPreset] = {
    RiskProfile.SAFE: RiskPreset(
        profile=RiskProfile.SAFE,
        leverage=5,
        max_margin_pct=0.15,
        max_total_margin_pct=0.40,
        tp_price_pct=0.80,
        sl_price_pct=0.50,
    ),
    RiskProfile.MODERATE: RiskPreset(
        profile=RiskProfile.MODERATE,
        leverage=15,
        max_margin_pct=0.20,
        max_total_margin_pct=0.50,
        tp_price_pct=0.40,
        sl_price_pct=0.27,
    ),
    RiskProfile.BALANCED: RiskPreset(
        profile=RiskProfile.BALANCED,
        leverage=25,
        max_margin_pct=0.25,
        max_total_margin_pct=0.60,
        tp_price_pct=0.40,
        sl_price_pct=0.24,
    ),
    RiskProfile.HIGH_RISK: RiskPreset(
        profile=RiskProfile.HIGH_RISK,
        leverage=50,
        max_margin_pct=0.30,
        max_total_margin_pct=0.75,
        tp_price_pct=0.30,
        sl_price_pct=0.20,
    ),
    RiskProfile.EXTREME: RiskPreset(
        profile=RiskProfile.EXTREME,
        leverage=100,
        max_margin_pct=0.35,
        max_total_margin_pct=0.85,
        tp_price_pct=0.25,
        sl_price_pct=0.15,
    ),
}


def get_risk_preset(profile: RiskProfile | str | None) -> RiskPreset:
    """Resolve a RiskProfile enum or string to its preset (defaulting to BALANCED)."""
    if isinstance(profile, RiskProfile):
        return RISK_PROFILES[profile]
    if isinstance(profile, str):
        try:
            return RISK_PROFILES[RiskProfile(profile.strip().upper())]
        except ValueError:
            pass
    return RISK_PROFILES[RiskProfile.BALANCED]


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    TAKE_PROFIT = "TAKE_PROFIT"
    STOP_LOSS = "STOP_LOSS"
    LIQUIDATION = "LIQUIDATION"


class OrderStatus(StrEnum):
    OPEN = "OPEN"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class AgentIntent(BaseModel):
    """Raw structured decision expected from the trading LLM (supports perp & legacy spot)."""

    action: Action
    size_pct: float = 0.0
    leverage: int | None = None
    tp_pct: float | None = None
    sl_pct: float | None = None
    confidence: float = 0.0
    reason: str = ""


class GuardrailConfig(BaseModel):
    """Deterministic risk, leverage, and sizing bounds enforced before execution."""

    risk_control_enabled: bool = True
    risk_profile: RiskProfile = RiskProfile.BALANCED
    leverage: int = Field(default=25, ge=5, le=100)
    tp_price_pct: float | None = Field(default=None, ge=0.0, le=50.0)
    sl_price_pct: float | None = Field(default=None, ge=0.0, le=50.0)
    min_leverage: int = Field(default=5, ge=1, le=100)
    max_leverage: int = Field(default=100, ge=5, le=100)
    default_ai_leverage: int = Field(default=20, ge=5, le=100)
    maintenance_margin_rate: float = Field(default=0.004, ge=0.0, lt=0.5)
    min_size_pct: float = Field(default=0.05, ge=0.0, le=1.0)
    max_size_pct: float = Field(default=0.50, ge=0.0, le=1.0)
    max_position_pct: float = Field(default=0.90, ge=0.0, le=1.0)
    min_order_usdt: float = Field(default=10.0, ge=0.0)
    cooldown_bars: int = Field(default=0, ge=0)
    allow_pyramiding: bool = False


class GuardrailDecision(BaseModel):
    """Result of validating and clamping an LLM output through deterministic guardrails."""

    action: Action
    size_pct: float
    leverage: int = 25
    tp_price_pct: float | None = None
    sl_price_pct: float | None = None
    confidence: float
    reason: str
    valid_json: bool
    was_modified: bool = False
    original_action: Action | None = None
    reject_reason: str | None = None


class PositionOut(BaseModel):
    """Live mark-to-market view of a single open leveraged perpetual position."""

    symbol: str
    side: PositionSide = PositionSide.LONG
    qty: float
    avg_entry_price: float
    mark_price: float
    leverage: int = 1
    margin_used: float = 0.0
    notional_value: float = 0.0
    liquidation_price: float | None = None
    take_profit_price: float | None = None
    stop_loss_price: float | None = None
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    roe_pct: float = 0.0


class PortfolioSummary(BaseModel):
    """Real-time portfolio valuation, margin utilization, and PnL summary."""

    run_id: int
    symbol: str
    cash_usdt: float
    reserved_cash_usdt: float = 0.0
    available_cash_usdt: float = 0.0
    used_margin_usdt: float = 0.0
    total_notional_usdt: float = 0.0
    position_side: PositionSide = PositionSide.FLAT
    position_leverage: int = 1
    liquidation_price: float | None = None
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
    risk_control_enabled: bool = True
    risk_profile: RiskProfile = RiskProfile.BALANCED
    leverage: int = Field(default=25, ge=5, le=100)
    tp_price_pct: float | None = Field(default=None, ge=0.0, le=50.0)
    sl_price_pct: float | None = Field(default=None, ge=0.0, le=50.0)


class PlaceOrderRequest(BaseModel):
    """Manual/mock simulated leveraged order request."""

    symbol: str | None = None
    side: OrderSide
    position_side: PositionSide | None = None
    leverage: int = Field(default=25, ge=1, le=100)
    margin_usdt: float | None = Field(default=None, gt=0.0)
    size_pct: float | None = Field(default=None, gt=0.0, le=1.0)
    notional_usdt: float | None = Field(default=None, gt=0.0)
    qty: float | None = Field(default=None, gt=0.0)
    order_type: OrderType = OrderType.MARKET
    limit_price: float | None = Field(default=None, gt=0.0)
    reduce_only: bool = False
    take_profit_price: float | None = Field(default=None, gt=0.0)
    stop_loss_price: float | None = Field(default=None, gt=0.0)
    tp_price_pct: float | None = Field(default=None, ge=0.0, le=50.0)
    sl_price_pct: float | None = Field(default=None, ge=0.0, le=50.0)


class ClosePositionRequest(BaseModel):
    """Payload for closing an open leveraged position (full or partial)."""

    size_pct: float = Field(default=1.0, gt=0.0, le=1.0)


class RunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    symbol: str
    timeframe: str
    model_version_id: int | None
    thinking_enabled: bool
    initial_capital: float
    status: str
    feed_mode: str = "live"
    risk_control_enabled: bool = True
    risk_profile: str = "BALANCED"
    leverage: int = 25
    tp_price_pct: float | None = None
    sl_price_pct: float | None = None
    started_at: datetime
    ended_at: datetime | None
    decision_count: int = 0
    trade_count: int = 0


class RunDetailOut(BaseModel):
    run: RunOut
    portfolio: PortfolioSummary | None = None


class OrderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int
    symbol: str
    side: str
    position_side: str | None = None
    leverage: int = 1
    reduce_only: bool = False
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
    position_side: str | None = None
    leverage: int = 1
    margin_released: float = 0.0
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
    leverage: int | None = None
    tp_pct: float | None = None
    sl_pct: float | None = None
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
    decision_interval_sec: int = Field(default=60, ge=2, le=3600)
    model_version_id: int | None = None
    thinking_enabled: bool = False
    initial_capital: float = Field(default=10_000.0, gt=0.0)
    risk_control_enabled: bool = True
    risk_profile: RiskProfile = RiskProfile.BALANCED
    leverage: int = Field(default=25, ge=5, le=100)
    tp_price_pct: float | None = Field(default=None, ge=0.0, le=50.0)
    sl_price_pct: float | None = Field(default=None, ge=0.0, le=50.0)
    resume_if_paused: bool = True


class AgentConfigUpdateRequest(BaseModel):
    """Live configuration update applied immediately without restarting an active run."""

    decision_interval_sec: int | None = Field(default=None, ge=2, le=3600)
    thinking_enabled: bool | None = None
    risk_control_enabled: bool | None = None
    risk_profile: RiskProfile | None = None
    leverage: int | None = Field(default=None, ge=5, le=100)
    tp_price_pct: float | None = Field(default=None, ge=0.0, le=50.0)
    sl_price_pct: float | None = Field(default=None, ge=0.0, le=50.0)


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


class TrainingMode(StrEnum):
    SFT = "sft"
    DPO = "dpo"


class TrainingJobStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class RetrainRequest(BaseModel):
    """Payload to trigger an isolated M5 retraining job from simulation history."""

    version_name: str = Field(
        ...,
        min_length=2,
        max_length=96,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{1,95}$",
    )
    mode: TrainingMode = TrainingMode.SFT
    run_ids: list[int] = Field(default_factory=list)
    base_model_version_id: int | None = None
    replay_ratio: float = Field(default=0.40, ge=0.0, le=0.85)
    max_steps: int = Field(default=16, ge=1, le=500)
    max_train_samples: int = Field(default=128, ge=8, le=5000)
    max_val_samples: int = Field(default=32, ge=4, le=1000)
    eval_symbol: str = "BTCUSDT"
    eval_timeframe: str = "5m"
    eval_max_bars: int = Field(default=120, ge=20, le=1000)
    eval_stride: int = Field(default=3, ge=1, le=20)
    activate_on_complete: bool = False


class TrainingJobOut(BaseModel):
    """Status, stage progress, and log tail for an isolated retraining subprocess."""

    job_id: str
    version_name: str
    mode: TrainingMode
    status: TrainingJobStatus
    stage: str = "QUEUED"
    progress_pct: int = 0
    run_ids: list[int] = Field(default_factory=list)
    base_model: str
    base_adapter_path: str | None = None
    model_version_id: int | None = None
    started_at: datetime
    completed_at: datetime | None = None
    error: str | None = None
    logs: list[str] = Field(default_factory=list)
    result_summary: dict[str, Any] | None = None
