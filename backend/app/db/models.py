"""SQLAlchemy ORM models matching the Trading Agents SQLite schema."""

from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


def _utcnow() -> datetime:
    return datetime.now(UTC)


class ModelVersion(Base):
    """Registered base model or fine-tuned LoRA checkpoint."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    base_model: Mapped[str] = mapped_column(String(256), nullable=False)
    adapter_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    training_type: Mapped[str] = mapped_column(String(32), nullable=False, default="base")
    metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    runs: Mapped[list["Run"]] = relationship(back_populates="model_version")


class Run(Base):
    """Isolated simulation session for clean A/B comparison across checkpoints."""

    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    timeframe: Mapped[str] = mapped_column(String(16), nullable=False)
    model_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.id"), nullable=True
    )
    thinking_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    initial_capital: Mapped[float] = mapped_column(Float, nullable=False, default=10_000.0)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="RUNNING")
    feed_mode: Mapped[str] = mapped_column(String(16), nullable=False, default="live")
    risk_control_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    risk_profile: Mapped[str] = mapped_column(String(32), nullable=False, default="BALANCED")
    leverage: Mapped[int] = mapped_column(Integer, nullable=False, default=25)
    tp_price_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    sl_price_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    model_version: Mapped["ModelVersion | None"] = relationship(back_populates="runs")
    decisions: Mapped[list["Decision"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    orders: Mapped[list["Order"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    trades: Mapped[list["Trade"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    positions: Mapped[list["Position"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    equity_snapshots: Mapped[list["EquitySnapshot"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class Order(Base):
    """Simulated order lifecycle record (OPEN / FILLED / CANCELLED / REJECTED)."""

    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"), nullable=False, index=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    side: Mapped[str] = mapped_column(String(16), nullable=False)
    position_side: Mapped[str | None] = mapped_column(String(16), nullable=True)
    leverage: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    reduce_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    order_type: Mapped[str] = mapped_column(String(16), nullable=False, default="MARKET")
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="OPEN")
    requested_qty: Mapped[float] = mapped_column(Float, nullable=False)
    filled_qty: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    limit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    take_profit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    stop_loss_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_fill_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    fee_usdt: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    reject_reason: Mapped[str | None] = mapped_column(String(256), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    filled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    run: Mapped["Run"] = relationship(back_populates="orders")
    trades: Mapped[list["Trade"]] = relationship(back_populates="order")


class Decision(Base):
    """Full LLM decision audit log for UI traces and self-improvement retraining."""

    __tablename__ = "decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"), nullable=False, index=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, index=True
    )
    state_json: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_text: Mapped[str] = mapped_column(Text, nullable=False)
    thinking_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_output: Mapped[str] = mapped_column(Text, nullable=False)
    action: Mapped[str] = mapped_column(String(16), nullable=False)
    size_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    leverage: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tp_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    sl_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    valid_json: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    executed_order_id: Mapped[int | None] = mapped_column(
        ForeignKey("orders.id"), nullable=True
    )

    run: Mapped["Run"] = relationship(back_populates="decisions")
    executed_order: Mapped["Order | None"] = relationship()


class Trade(Base):
    """Immutable fill ledger and source of realized PnL."""

    __tablename__ = "trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"), nullable=False, index=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id"), nullable=False, index=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    side: Mapped[str] = mapped_column(String(16), nullable=False)
    position_side: Mapped[str | None] = mapped_column(String(16), nullable=True)
    leverage: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    margin_released: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    qty: Mapped[float] = mapped_column(Float, nullable=False)
    price: Mapped[float] = mapped_column(Float, nullable=False)
    fee_usdt: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    realized_pnl: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    executed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    run: Mapped["Run"] = relationship(back_populates="trades")
    order: Mapped["Order"] = relationship(back_populates="trades")


class Position(Base):
    """Current isolated-margin perpetual position per active simulation run."""

    __tablename__ = "positions"

    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    side: Mapped[str] = mapped_column(String(16), nullable=False, default="LONG")
    qty: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    avg_entry_price: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    leverage: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    margin_used: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    liquidation_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    take_profit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    stop_loss_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    run: Mapped["Run"] = relationship(back_populates="positions")


class EquitySnapshot(Base):
    """Periodic equity & Buy-and-Hold benchmark snapshots for charting."""

    __tablename__ = "equity_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"), nullable=False, index=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, index=True
    )
    cash_usdt: Mapped[float] = mapped_column(Float, nullable=False)
    holdings_value: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    unrealized_pnl: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    realized_pnl: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_equity: Mapped[float] = mapped_column(Float, nullable=False)
    benchmark_equity: Mapped[float] = mapped_column(Float, nullable=False)

    run: Mapped["Run"] = relationship(back_populates="equity_snapshots")
