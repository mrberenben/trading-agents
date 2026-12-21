"""Pluggable MarketDataProvider protocol and normalized market event types."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from app.schemas.market import (
    Candle,
    MarketSummary,
    OrderBookSnapshot,
    SymbolFilters,
    TickerData,
)

SUPPORTED_INTERVALS: frozenset[str] = frozenset(
    {
        "1s",
        "1m",
        "3m",
        "5m",
        "15m",
        "30m",
        "1h",
        "2h",
        "4h",
        "6h",
        "8h",
        "12h",
        "1d",
        "3d",
        "1w",
        "1M",
    }
)


@dataclass(slots=True)
class MarketEvent:
    """Normalized real-time market event emitted by a MarketDataProvider."""

    event_type: str  # "market.ticker" | "market.kline" | "market.orderbook"
    symbol: str
    ts_ms: int
    data: dict[str, Any]


MarketEventCallback = Callable[[MarketEvent], Awaitable[None]]


@runtime_checkable
class MarketDataProvider(Protocol):
    """Protocol implemented by live exchange feeds and historical replay providers."""

    @property
    def supported_symbols(self) -> list[str]:
        """Return uppercase list of watched spot symbols (e.g., BTCUSDT)."""
        ...

    @property
    def is_running(self) -> bool:
        """Whether the provider background stream is active."""
        ...

    async def start(self) -> None:
        """Bootstrap metadata/snapshots and start real-time streaming."""
        ...

    async def stop(self) -> None:
        """Cleanly shut down background tasks and network connections."""
        ...

    async def get_exchange_info(
        self, symbols: list[str] | None = None
    ) -> dict[str, SymbolFilters]:
        """Return cached or freshly fetched symbol trading filters."""
        ...

    async def get_markets(self) -> list[MarketSummary]:
        """Return live/latest 24h market summaries for supported symbols."""
        ...

    async def get_candles(
        self, symbol: str, interval: str = "1m", limit: int = 300
    ) -> list[Candle]:
        """Return chronological OHLCV candles for chart initialization."""
        ...

    async def get_orderbook(self, symbol: str, depth: int = 20) -> OrderBookSnapshot:
        """Return top-N order book bids, asks, and spread metrics."""
        ...

    def get_latest_ticker(self, symbol: str) -> TickerData | None:
        """Return the latest in-memory ticker for a symbol, if available."""
        ...

    def get_symbol_filters(self, symbol: str) -> SymbolFilters | None:
        """Return cached exchange filters for a symbol, if available."""
        ...

    async def ensure_kline_stream(self, symbol: str, interval: str) -> None:
        """Ensure live kline updates are subscribed for (symbol, interval)."""
        ...

    def subscribe(self, callback: MarketEventCallback) -> Callable[[], None]:
        """Register an async market event listener and return an unsubscribe handle."""
        ...
