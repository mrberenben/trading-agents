"""Offline historical Parquet replay provider implementing MarketDataProvider."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import pandas as pd

from app.market.base import MarketEvent, MarketEventCallback
from app.market.binance import DEFAULT_WATCHED_SYMBOLS, compute_spread
from app.schemas.market import (
    Candle,
    MarketSummary,
    OrderBookSnapshot,
    SymbolFilters,
    TickerData,
)

logger = logging.getLogger(__name__)


def _default_filters(symbol: str) -> SymbolFilters:
    return SymbolFilters(
        symbol=symbol.upper(),
        status="TRADING",
        base_asset=symbol.upper().removesuffix("USDT"),
        quote_asset="USDT",
        tick_size=Decimal("0.01"),
        step_size=Decimal("0.00001"),
        min_qty=Decimal("0.00001"),
        min_notional=Decimal("10.0"),
    )


class ParquetReplayProvider:
    """Replays historical OHLCV Parquet files as live ticker/kline/orderbook events."""

    def __init__(
        self,
        historical_dir: Path,
        symbols: list[str] | None = None,
        interval: str = "5m",
        speed_multiplier: float = 10.0,
        base_step_interval_sec: float = 1.0,
        half_spread_bps: float = 1.0,
        preloaded_candles: dict[str, list[Candle]] | None = None,
    ) -> None:
        self._historical_dir = Path(historical_dir)
        self._symbols = [s.upper() for s in (symbols or DEFAULT_WATCHED_SYMBOLS)]
        self._interval = interval
        self._speed_multiplier = max(0.1, float(speed_multiplier))
        self._base_step_interval_sec = max(0.01, float(base_step_interval_sec))
        self._half_spread_bps = max(0.0, float(half_spread_bps))

        self._candles: dict[str, list[Candle]] = {}
        self._cursor: dict[str, int] = {}
        self._filters: dict[str, SymbolFilters] = {
            sym: _default_filters(sym) for sym in self._symbols
        }
        self._tickers: dict[str, TickerData] = {}
        self._orderbooks: dict[str, OrderBookSnapshot] = {}
        self._subscribers: set[MarketEventCallback] = set()
        self._task: asyncio.Task[None] | None = None
        self._running = False

        if preloaded_candles:
            for sym, bars in preloaded_candles.items():
                up = sym.upper()
                self._candles[up] = list(bars)
                self._cursor[up] = 0
                if up not in self._symbols:
                    self._symbols.append(up)
                    self._filters[up] = _default_filters(up)
        else:
            self._load_parquet_files()

        self._bootstrap_initial_state()

    def _load_parquet_files(self) -> None:
        """Load `{symbol}_{interval}.parquet` files from historical_dir when present."""
        for sym in self._symbols:
            path = self._historical_dir / f"{sym}_{self._interval}.parquet"
            if not path.exists():
                continue
            df = pd.read_parquet(path)
            bars: list[Candle] = []
            for row in df.itertuples(index=False):
                open_ms = int(getattr(row, "open_time_ms", 0))
                close_ms = int(getattr(row, "close_time_ms", open_ms))
                bars.append(
                    Candle(
                        symbol=sym,
                        interval=self._interval,
                        open_time_ms=open_ms,
                        close_time_ms=close_ms,
                        open=float(row.open),
                        high=float(row.high),
                        low=float(row.low),
                        close=float(row.close),
                        volume=float(row.volume),
                        quote_volume=float(getattr(row, "quote_volume", 0.0)),
                        taker_buy_base_vol=float(getattr(row, "taker_buy_base_vol", 0.0)),
                        is_closed=True,
                    )
                )
            self._candles[sym] = bars
            self._cursor[sym] = 0

    def _bootstrap_initial_state(self) -> None:
        for sym, bars in self._candles.items():
            if not bars:
                continue
            bar = bars[0]
            self._update_synthetic_state(sym, bar)

    def _update_synthetic_state(
        self, symbol: str, bar: Candle
    ) -> tuple[TickerData, OrderBookSnapshot]:
        """Synthesize realistic bid/ask ticker and 20-level L2 order book from a candle."""
        half_spread = bar.close * (self._half_spread_bps / 10_000.0)
        best_bid = max(0.000001, bar.close - half_spread)
        best_ask = bar.close + half_spread
        pct_change = ((bar.close - bar.open) / bar.open * 100.0) if bar.open > 0 else 0.0
        ts_ms = bar.close_time_ms or int(time.time() * 1000)

        ticker = TickerData(
            symbol=symbol,
            price=bar.close,
            bid=best_bid,
            ask=best_ask,
            change_24h_pct=pct_change,
            price_change_24h=bar.close - bar.open,
            high_24h=bar.high,
            low_24h=bar.low,
            volume_24h=bar.volume,
            quote_volume_24h=bar.quote_volume or (bar.volume * bar.close),
            timestamp_ms=ts_ms,
        )
        self._tickers[symbol] = ticker

        step = max(bar.close * 0.0001, 0.01)
        base_qty = max(bar.volume / 20.0, 0.05)
        bids = [(round(best_bid - i * step, 6), round(base_qty * (1.0 + i * 0.1), 6)) for i in range(20)]
        asks = [(round(best_ask + i * step, 6), round(base_qty * (1.0 + i * 0.1), 6)) for i in range(20)]
        spread, spread_bps = compute_spread(bids, asks)
        ob = OrderBookSnapshot(
            symbol=symbol,
            last_update_id=self._cursor.get(symbol, 0) + 1,
            bids=bids,
            asks=asks,
            spread=spread,
            spread_bps=spread_bps,
            timestamp_ms=ts_ms,
        )
        self._orderbooks[symbol] = ob
        return ticker, ob

    @property
    def supported_symbols(self) -> list[str]:
        return list(self._symbols)

    @property
    def is_running(self) -> bool:
        return self._running

    def subscribe(self, callback: MarketEventCallback) -> Callable[[], None]:
        self._subscribers.add(callback)

        def _unsubscribe() -> None:
            self._subscribers.discard(callback)

        return _unsubscribe

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._replay_loop(), name="parquet-replay-loop")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def step(self) -> list[MarketEvent]:
        """Advance all loaded symbols by 1 historical bar and emit market events."""
        emitted: list[MarketEvent] = []
        for sym, bars in self._candles.items():
            if not bars:
                continue
            idx = self._cursor.get(sym, 0) % len(bars)
            bar = bars[idx]
            self._cursor[sym] = (idx + 1) % len(bars)
            ticker, ob = self._update_synthetic_state(sym, bar)
            events = [
                MarketEvent("market.ticker", sym, ticker.timestamp_ms, ticker.model_dump()),
                MarketEvent("market.kline", sym, ticker.timestamp_ms, bar.model_dump()),
                MarketEvent("market.orderbook", sym, ticker.timestamp_ms, ob.model_dump()),
            ]
            for ev in events:
                emitted.append(ev)
                await self._emit(ev)
        return emitted

    async def _replay_loop(self) -> None:
        delay = self._base_step_interval_sec / self._speed_multiplier
        while self._running:
            await self.step()
            await asyncio.sleep(delay)

    async def _emit(self, event: MarketEvent) -> None:
        for cb in list(self._subscribers):
            try:
                await cb(event)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Replay subscriber error: %s", exc)

    async def get_exchange_info(
        self, symbols: list[str] | None = None
    ) -> dict[str, SymbolFilters]:
        target = [s.upper() for s in (symbols or self._symbols)]
        return {sym: self._filters.get(sym, _default_filters(sym)) for sym in target}

    async def get_markets(self) -> list[MarketSummary]:
        summaries: list[MarketSummary] = []
        for sym in self._symbols:
            ticker = self._tickers.get(sym)
            if ticker is None:
                continue
            flt = self._filters.get(sym, _default_filters(sym))
            summaries.append(
                MarketSummary(
                    symbol=sym,
                    base_asset=flt.base_asset,
                    quote_asset=flt.quote_asset,
                    price=ticker.price,
                    bid=ticker.bid,
                    ask=ticker.ask,
                    change_24h_pct=ticker.change_24h_pct,
                    high_24h=ticker.high_24h,
                    low_24h=ticker.low_24h,
                    volume_24h=ticker.volume_24h,
                    quote_volume_24h=ticker.quote_volume_24h,
                    timestamp_ms=ticker.timestamp_ms,
                )
            )
        return summaries

    async def get_candles(
        self, symbol: str, interval: str = "1m", limit: int = 300
    ) -> list[Candle]:
        sym = symbol.upper()
        bars = self._candles.get(sym, [])
        if not bars:
            return []
        end_idx = max(1, self._cursor.get(sym, 0))
        sliced = bars[max(0, end_idx - limit) : end_idx]
        if not sliced:
            sliced = bars[:limit]
        return sliced

    async def get_orderbook(self, symbol: str, depth: int = 20) -> OrderBookSnapshot:
        sym = symbol.upper()
        ob = self._orderbooks.get(sym)
        if ob is None:
            return OrderBookSnapshot(symbol=sym, timestamp_ms=int(time.time() * 1000))
        bids = ob.bids[:depth]
        asks = ob.asks[:depth]
        spread, spread_bps = compute_spread(bids, asks)
        return OrderBookSnapshot(
            symbol=sym,
            last_update_id=ob.last_update_id,
            bids=bids,
            asks=asks,
            spread=spread,
            spread_bps=spread_bps,
            timestamp_ms=ob.timestamp_ms,
        )

    def get_latest_ticker(self, symbol: str) -> TickerData | None:
        return self._tickers.get(symbol.upper())

    def get_symbol_filters(self, symbol: str) -> SymbolFilters | None:
        return self._filters.get(symbol.upper())

    async def ensure_kline_stream(self, symbol: str, interval: str) -> None:
        return None
