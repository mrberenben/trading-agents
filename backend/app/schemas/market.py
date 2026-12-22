"""Pydantic schemas for market data, exchange filters, and order books."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SymbolFilters(BaseModel):
    """Cached Binance Spot exchangeInfo trading filters for deterministic rounding."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    status: str = "TRADING"
    base_asset: str = ""
    quote_asset: str = "USDT"
    tick_size: Decimal = Decimal("0.01")
    step_size: Decimal = Decimal("0.00001")
    min_qty: Decimal = Decimal("0.00001")
    min_notional: Decimal = Decimal("10.0")


class TickerData(BaseModel):
    """Normalized live ticker and top-of-book quote for a spot symbol."""

    symbol: str
    price: float
    bid: float
    ask: float
    change_24h_pct: float = 0.0
    price_change_24h: float = 0.0
    high_24h: float = 0.0
    low_24h: float = 0.0
    volume_24h: float = 0.0
    quote_volume_24h: float = 0.0
    timestamp_ms: int


class MarketSummary(BaseModel):
    """Asset overview returned by GET /api/v1/markets."""

    symbol: str
    base_asset: str
    quote_asset: str
    price: float
    bid: float
    ask: float
    change_24h_pct: float
    high_24h: float
    low_24h: float
    volume_24h: float
    quote_volume_24h: float
    timestamp_ms: int


class Candle(BaseModel):
    """OHLCV kline bar aligned with Binance /api/v3/klines and @kline streams."""

    symbol: str
    interval: str
    open_time_ms: int
    close_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float = 0.0
    taker_buy_base_vol: float = 0.0
    is_closed: bool = True


class OrderBookSnapshot(BaseModel):
    """Top-N order book depth snapshot with computed spread metrics."""

    symbol: str
    last_update_id: int = 0
    bids: list[tuple[float, float]] = Field(default_factory=list)
    asks: list[tuple[float, float]] = Field(default_factory=list)
    spread: float = 0.0
    spread_bps: float = 0.0
    timestamp_ms: int


class ReplayPresetInfo(BaseModel):
    """Selectable starting window for historical Parquet replay."""

    id: str
    label: str
    description: str
    start_index: int = 0
    start_timestamp_ms: int | None = None
    volatility_pct: float | None = None


class MarketModeStatus(BaseModel):
    """Current market data feed mode (Live Binance vs Historical Parquet Replay)."""

    mode: Literal["live", "replay"] = "live"
    interval: str = "1m"
    speed_multiplier: float = 1.0
    is_paused: bool = False
    preset: str = "volatile"
    focus_symbol: str = "BTCUSDT"
    current_bar_index: int = 0
    total_bars: int = 0
    current_timestamp_ms: int | None = None
    progress_pct: float = 0.0
    available_replay_intervals: list[str] = Field(default_factory=list)
    presets: list[ReplayPresetInfo] = Field(default_factory=list)


class SwitchMarketModeRequest(BaseModel):
    """Payload to hot-swap between Live Binance feed and Historical Parquet Replay."""

    mode: Literal["live", "replay"]
    interval: str = "5m"
    speed_multiplier: float = Field(default=20.0, ge=1.0, le=120.0)
    preset: Literal["volatile", "recent", "start"] = "volatile"
    focus_symbol: str = "BTCUSDT"
    paused: bool = False


class ReplayControlRequest(BaseModel):
    """In-place playback control while Historical Replay Mode is active."""

    action: Literal["pause", "resume", "set_speed", "seek"]
    speed_multiplier: float | None = Field(default=None, ge=1.0, le=120.0)
    preset: Literal["volatile", "recent", "start"] | None = None
    focus_symbol: str | None = None
