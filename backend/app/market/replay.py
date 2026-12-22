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
    MarketModeStatus,
    MarketSummary,
    OrderBookSnapshot,
    ReplayPresetInfo,
    SymbolFilters,
    TickerData,
)

logger = logging.getLogger(__name__)

_INTERVAL_ORDER = ["1m", "5m", "15m", "1h", "4h", "1d"]


def discover_replay_intervals(historical_dir: Path) -> list[str]:
    """Return sorted candle intervals that have Parquet files in ``historical_dir``."""
    if not historical_dir.exists():
        return []
    found: set[str] = set()
    for path in historical_dir.glob("*_*.parquet"):
        parts = path.stem.rsplit("_", 1)
        if len(parts) == 2 and parts[1]:
            found.add(parts[1])
    return sorted(
        found,
        key=lambda iv: (_INTERVAL_ORDER.index(iv) if iv in _INTERVAL_ORDER else 99, iv),
    )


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
        base_step_interval_sec: float = 5.0,
        half_spread_bps: float = 1.0,
        preloaded_candles: dict[str, list[Candle]] | None = None,
        preset: str = "start",
        focus_symbol: str = "BTCUSDT",
        paused: bool = False,
    ) -> None:
        self._historical_dir = Path(historical_dir)
        self._symbols = [s.upper() for s in (symbols or DEFAULT_WATCHED_SYMBOLS)]
        self._interval = interval
        self._speed_multiplier = max(0.1, float(speed_multiplier))
        self._base_step_interval_sec = max(0.01, float(base_step_interval_sec))
        self._half_spread_bps = max(0.0, float(half_spread_bps))
        self._preset = preset
        self._focus_symbol = focus_symbol.upper()
        self._paused = bool(paused)

        self._candles: dict[str, list[Candle]] = {}
        self._cursor: dict[str, int] = {}
        self._presets: list[ReplayPresetInfo] = []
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

        self._compute_presets(self._focus_symbol)
        if self._preset != "start":
            self.seek_preset(self._preset, self._focus_symbol)
        else:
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
            idx = max(0, min(self._cursor.get(sym, 0), len(bars) - 1))
            bar = bars[idx]
            self._update_synthetic_state(sym, bar)

    def _compute_presets(self, focus_symbol: str) -> None:
        """Identify volatile, recent, and start replay entry points with warmup context."""
        sym = focus_symbol.upper()
        bars = self._candles.get(sym) or next(iter(self._candles.values()), [])
        total = len(bars)
        if total == 0:
            self._presets = []
            return

        warmup = min(150, max(0, total - 1))
        recent_idx = max(warmup, total - min(288, max(24, total // 10)))
        recent_idx = min(recent_idx, total - 1)

        # Find highest range volatility 48-bar window after warmup
        win = min(48, max(6, total // 8))
        best_idx = warmup
        best_vol = 0.0
        if total > warmup + win:
            stride = max(1, win // 4)
            for idx in range(warmup, total - win, stride):
                slice_bars = bars[idx : idx + win]
                hi = max(b.high for b in slice_bars)
                lo = min(b.low for b in slice_bars)
                ref = slice_bars[0].close or 1.0
                vol_pct = ((hi - lo) / ref) * 100.0 if ref > 0 else 0.0
                if vol_pct > best_vol:
                    best_vol = vol_pct
                    best_idx = idx
        else:
            hi = max(b.high for b in bars)
            lo = min(b.low for b in bars)
            ref = bars[0].close or 1.0
            best_vol = ((hi - lo) / ref) * 100.0 if ref > 0 else 0.0

        self._presets = [
            ReplayPresetInfo(
                id="volatile",
                label="Peak Volatility Window",
                description=f"Highest price swing ({best_vol:.1f}% range) with warmup candles",
                start_index=best_idx,
                start_timestamp_ms=bars[best_idx].open_time_ms,
                volatility_pct=round(best_vol, 2),
            ),
            ReplayPresetInfo(
                id="recent",
                label="Recent Window",
                description="Last ~24h–72h of historical candles",
                start_index=recent_idx,
                start_timestamp_ms=bars[recent_idx].open_time_ms,
                volatility_pct=None,
            ),
            ReplayPresetInfo(
                id="start",
                label="Dataset Start",
                description="Start from the beginning of the Parquet archive",
                start_index=warmup,
                start_timestamp_ms=bars[warmup].open_time_ms,
                volatility_pct=None,
            ),
        ]

    def seek_preset(self, preset: str, focus_symbol: str | None = None) -> None:
        """Jump all loaded symbols to the requested replay window aligned by timestamp."""
        sym = (focus_symbol or self._focus_symbol).upper()
        self._focus_symbol = sym
        self._preset = preset
        self._compute_presets(sym)

        matched = next((p for p in self._presets if p.id == preset), None)
        target_ts = matched.start_timestamp_ms if matched else None
        target_idx = matched.start_index if matched else 0

        for s, bars in self._candles.items():
            if not bars:
                continue
            if target_ts is not None:
                # Find closest bar by open_time_ms
                idx = next(
                    (i for i, b in enumerate(bars) if b.open_time_ms >= target_ts),
                    max(0, len(bars) - 1),
                )
            else:
                idx = min(target_idx, len(bars) - 1)
            self._cursor[s] = idx

        self._bootstrap_initial_state()

    @property
    def interval(self) -> str:
        return self._interval

    @property
    def speed_multiplier(self) -> float:
        return self._speed_multiplier

    @property
    def is_paused(self) -> bool:
        return self._paused

    def set_speed(self, speed_multiplier: float) -> None:
        self._speed_multiplier = max(0.1, float(speed_multiplier))

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def get_status(self, focus_symbol: str | None = None) -> MarketModeStatus:
        sym = (focus_symbol or self._focus_symbol).upper()
        bars = self._candles.get(sym) or next(iter(self._candles.values()), [])
        total = len(bars)
        cur = self._cursor.get(sym, 0)
        bar_idx = min(cur, max(0, total - 1)) if total > 0 else 0
        current_ts = bars[bar_idx].close_time_ms if total > 0 else None
        progress_pct = round((cur / total) * 100.0, 2) if total > 0 else 0.0
        return MarketModeStatus(
            mode="replay",
            interval=self._interval,
            speed_multiplier=self._speed_multiplier,
            is_paused=self._paused,
            preset=self._preset,
            focus_symbol=sym,
            current_bar_index=cur,
            total_bars=total,
            current_timestamp_ms=current_ts,
            progress_pct=min(100.0, progress_pct),
            available_replay_intervals=discover_replay_intervals(self._historical_dir),
            presets=list(self._presets),
        )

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
        while self._running:
            if self._paused:
                await asyncio.sleep(0.15)
                continue
            await self.step()
            delay = max(0.02, self._base_step_interval_sec / self._speed_multiplier)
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
