"""Binance Spot Market-Data-Only public REST + WebSocket provider.

Strictly uses unauthenticated public market data hosts:
- REST: https://data-api.binance.vision
- WebSocket: wss://data-stream.binance.vision:443
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import time
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import httpx
import websockets
from websockets.exceptions import ConnectionClosed

from app.market.base import SUPPORTED_INTERVALS, MarketEvent, MarketEventCallback
from app.schemas.market import (
    Candle,
    MarketSummary,
    OrderBookSnapshot,
    SymbolFilters,
    TickerData,
)

logger = logging.getLogger(__name__)

DEFAULT_WATCHED_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]


class BinanceRateLimitError(RuntimeError):
    """Raised when Binance returns HTTP 429 or 418 and Retry-After backoff is active."""

    def __init__(self, status_code: int, retry_after_sec: float) -> None:
        self.status_code = status_code
        self.retry_after_sec = retry_after_sec
        super().__init__(
            f"Binance rate limit HTTP {status_code}; retry after {retry_after_sec:.1f}s"
        )


def compute_spread(
    bids: list[tuple[float, float]], asks: list[tuple[float, float]]
) -> tuple[float, float]:
    """Compute absolute spread and basis-point spread from top-of-book levels."""
    if not bids or not asks:
        return 0.0, 0.0
    best_bid = bids[0][0]
    best_ask = asks[0][0]
    spread = max(0.0, best_ask - best_bid)
    mid = (best_bid + best_ask) / 2.0
    spread_bps = (spread / mid) * 10_000.0 if mid > 0 else 0.0
    return spread, spread_bps


def parse_exchange_info_filters(payload: dict[str, Any]) -> dict[str, SymbolFilters]:
    """Extract PRICE_FILTER, LOT_SIZE, and NOTIONAL filters from /api/v3/exchangeInfo."""
    parsed: dict[str, SymbolFilters] = {}
    for sym_info in payload.get("symbols", []):
        symbol = str(sym_info.get("symbol", "")).upper()
        if not symbol:
            continue
        tick_size = Decimal("0.01")
        step_size = Decimal("0.00001")
        min_qty = Decimal("0.00001")
        min_notional = Decimal("10.0")

        for flt in sym_info.get("filters", []):
            flt_type = flt.get("filterType")
            if flt_type == "PRICE_FILTER" and "tickSize" in flt:
                tick_size = Decimal(str(flt["tickSize"])).normalize()
            elif flt_type == "LOT_SIZE":
                if "stepSize" in flt:
                    step_size = Decimal(str(flt["stepSize"])).normalize()
                if "minQty" in flt:
                    min_qty = Decimal(str(flt["minQty"])).normalize()
            elif flt_type in ("NOTIONAL", "MIN_NOTIONAL") and "minNotional" in flt:
                min_notional = Decimal(str(flt["minNotional"])).normalize()

        parsed[symbol] = SymbolFilters(
            symbol=symbol,
            status=str(sym_info.get("status", "TRADING")),
            base_asset=str(sym_info.get("baseAsset", symbol.removesuffix("USDT"))),
            quote_asset=str(sym_info.get("quoteAsset", "USDT")),
            tick_size=tick_size,
            step_size=step_size,
            min_qty=min_qty,
            min_notional=min_notional,
        )
    return parsed


class BinanceMarketDataProvider:
    """Public Binance Spot REST + Combined-Stream WebSocket market data client."""

    def __init__(
        self,
        symbols: list[str] | None = None,
        rest_base_url: str = "https://data-api.binance.vision",
        ws_base_url: str = "wss://data-stream.binance.vision:443",
        default_kline_interval: str = "1m",
        orderbook_broadcast_interval_ms: int = 250,
        ticker_broadcast_interval_ms: int = 200,
        http_client: httpx.AsyncClient | None = None,
        max_ws_age_sec: float = 23 * 3600 + 50 * 60,
    ) -> None:
        self._symbols = [s.upper() for s in (symbols or DEFAULT_WATCHED_SYMBOLS)]
        self._rest_base_url = rest_base_url.rstrip("/")
        self._ws_base_url = ws_base_url.rstrip("/")
        self._default_interval = default_kline_interval
        self._ob_throttle_sec = max(0.0, orderbook_broadcast_interval_ms / 1000.0)
        self._ticker_throttle_sec = max(0.0, ticker_broadcast_interval_ms / 1000.0)
        self._max_ws_age_sec = max_ws_age_sec

        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(
            base_url=self._rest_base_url,
            timeout=httpx.Timeout(10.0, connect=5.0),
            headers={"Accept": "application/json"},
        )

        # Rate-limit tracking (IP weight 6,000 / 1m)
        self.weight_limit_1m: int = 6_000
        self.used_weight_1m: int = 0
        self._rate_limited_until: float = 0.0

        # Cached market state
        self._filters: dict[str, SymbolFilters] = {}
        self._tickers: dict[str, TickerData] = {}
        self._orderbooks: dict[str, OrderBookSnapshot] = {}
        self._candles: dict[tuple[str, str], list[Candle]] = {}
        self._candle_cache_updated_at: dict[tuple[str, str], float] = {}
        self._max_cached_candles: int = 1000
        self._candle_cache_ttl_sec: float = 30.0
        self._last_ob_emit: dict[str, float] = {}
        self._last_ticker_emit: dict[str, float] = {}

        # WebSocket subscription & lifecycle state
        self._active_streams: set[str] = self._build_default_streams()
        self._subscribers: set[MarketEventCallback] = set()
        self._ws_task: asyncio.Task[None] | None = None
        self._active_ws: Any = None
        self._ws_send_lock = asyncio.Lock()
        self._last_ws_send_ts: float = 0.0
        self._ws_msg_id: int = 1
        self._stop_event = asyncio.Event()
        self._running = False

    def _build_default_streams(self) -> set[str]:
        """Build default combined streams using lowercase symbols (never !ticker@arr)."""
        streams: set[str] = set()
        for sym in self._symbols:
            low = sym.lower()
            streams.add(f"{low}@ticker")
            streams.add(f"{low}@bookTicker")
            streams.add(f"{low}@depth20@100ms")
            streams.add(f"{low}@kline_{self._default_interval}")
        return streams

    @property
    def supported_symbols(self) -> list[str]:
        return list(self._symbols)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def active_streams(self) -> set[str]:
        return set(self._active_streams)

    def subscribe(self, callback: MarketEventCallback) -> Callable[[], None]:
        """Register an async listener for live market events."""
        self._subscribers.add(callback)

        def _unsubscribe() -> None:
            self._subscribers.discard(callback)

        return _unsubscribe

    def get_latest_ticker(self, symbol: str) -> TickerData | None:
        return self._tickers.get(symbol.upper())

    def get_symbol_filters(self, symbol: str) -> SymbolFilters | None:
        return self._filters.get(symbol.upper())

    async def start(self) -> None:
        """Bootstrap exchangeInfo + initial 24h tickers and start WS stream loop."""
        if self._running:
            return
        self._stop_event.clear()
        self._running = True

        try:
            await self.get_exchange_info(self._symbols)
            await self._refresh_24hr_tickers()
        except (httpx.HTTPError, BinanceRateLimitError, OSError) as exc:
            logger.warning("Initial Binance REST bootstrap failed (will rely on WS/retry): %s", exc)

        self._ws_task = asyncio.create_task(self._ws_supervisor_loop(), name="binance-ws-supervisor")

    async def stop(self) -> None:
        """Gracefully stop WS streaming and close HTTP client."""
        self._running = False
        self._stop_event.set()
        if self._active_ws is not None:
            with contextlib.suppress(Exception):
                await self._active_ws.close()
        if self._ws_task is not None:
            self._ws_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._ws_task
            self._ws_task = None
        if self._owns_client:
            await self._http.aclose()

    async def _rest_get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """Execute a rate-limit-aware public GET request against Binance REST."""
        now = time.monotonic()
        if now < self._rate_limited_until:
            remaining = self._rate_limited_until - now
            raise BinanceRateLimitError(status_code=429, retry_after_sec=remaining)

        # Proactive throttling above 80% 1-minute request weight budget
        if self.used_weight_1m >= int(self.weight_limit_1m * 0.80):
            logger.warning(
                "Binance 1m weight usage high (%d/%d); throttling briefly.",
                self.used_weight_1m,
                self.weight_limit_1m,
            )
            await asyncio.sleep(1.0)

        url = path if self._http.base_url else f"{self._rest_base_url}{path}"
        resp = await self._http.get(url, params=params)

        used_header = resp.headers.get("X-MBX-USED-WEIGHT-1M") or resp.headers.get(
            "x-mbx-used-weight-1m"
        )
        if used_header is not None:
            with contextlib.suppress(ValueError):
                self.used_weight_1m = int(used_header)

        if resp.status_code in (429, 418):
            default_wait = 60.0 if resp.status_code == 429 else 120.0
            retry_header = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
            try:
                retry_after = float(retry_header) if retry_header else default_wait
            except ValueError:
                retry_after = default_wait
            backoff = retry_after + random.uniform(0.25, 1.5)
            self._rate_limited_until = time.monotonic() + backoff
            logger.error(
                "Binance HTTP %d received; pausing REST polling for %.1fs.",
                resp.status_code,
                backoff,
            )
            raise BinanceRateLimitError(resp.status_code, backoff)

        resp.raise_for_status()
        return resp.json()

    async def ping(self) -> bool:
        """Verify public connectivity via GET /api/v3/ping."""
        await self._rest_get("/api/v3/ping")
        return True

    async def get_exchange_info(
        self, symbols: list[str] | None = None
    ) -> dict[str, SymbolFilters]:
        """Fetch and cache exchangeInfo filters for requested symbols."""
        target = [s.upper() for s in (symbols or self._symbols)]
        if target and all(sym in self._filters for sym in target):
            return {sym: self._filters[sym] for sym in target}

        params = {"symbols": json.dumps(target, separators=(",", ":"))}
        payload = await self._rest_get("/api/v3/exchangeInfo", params=params)

        for rl in payload.get("rateLimits", []):
            if rl.get("rateLimitType") == "REQUEST_WEIGHT" and rl.get("interval") == "MINUTE":
                with contextlib.suppress(TypeError, ValueError):
                    self.weight_limit_1m = int(rl["limit"])

        parsed = parse_exchange_info_filters(payload)
        self._filters.update(parsed)
        return {sym: self._filters[sym] for sym in target if sym in self._filters}

    async def _refresh_24hr_tickers(self) -> None:
        """Fetch 24hr stats passing explicit `symbols` param (keeps REST weight = 2)."""
        params = {"symbols": json.dumps(self._symbols, separators=(",", ":"))}
        rows = await self._rest_get("/api/v3/ticker/24hr", params=params)
        now_ms = int(time.time() * 1000)
        for row in rows:
            sym = str(row["symbol"]).upper()
            price = float(row["lastPrice"])
            bid = float(row.get("bidPrice") or price)
            ask = float(row.get("askPrice") or price)
            self._tickers[sym] = TickerData(
                symbol=sym,
                price=price,
                bid=bid if bid > 0 else price,
                ask=ask if ask > 0 else price,
                change_24h_pct=float(row.get("priceChangePercent") or 0.0),
                price_change_24h=float(row.get("priceChange") or 0.0),
                high_24h=float(row.get("highPrice") or price),
                low_24h=float(row.get("lowPrice") or price),
                volume_24h=float(row.get("volume") or 0.0),
                quote_volume_24h=float(row.get("quoteVolume") or 0.0),
                timestamp_ms=int(row.get("closeTime") or now_ms),
            )

    async def get_markets(self) -> list[MarketSummary]:
        """Return 24h market summaries, bootstrapping from REST if cache is incomplete."""
        if not all(sym in self._tickers for sym in self._symbols):
            await self._refresh_24hr_tickers()

        summaries: list[MarketSummary] = []
        for sym in self._symbols:
            ticker = self._tickers.get(sym)
            if ticker is None:
                continue
            flt = self._filters.get(sym)
            base_asset = flt.base_asset if flt else sym.removesuffix("USDT")
            quote_asset = flt.quote_asset if flt else "USDT"
            summaries.append(
                MarketSummary(
                    symbol=sym,
                    base_asset=base_asset,
                    quote_asset=quote_asset,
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

    def _upsert_cached_candle(self, candle: Candle) -> None:
        """Update an already-bootstrapped rolling candle buffer from a live WS kline event."""
        key = (candle.symbol.upper(), candle.interval)
        buf = self._candles.get(key)
        if not buf:
            return
        last = buf[-1]
        if candle.open_time_ms == last.open_time_ms:
            buf[-1] = candle
        elif candle.open_time_ms > last.open_time_ms:
            buf.append(candle)
            if len(buf) > self._max_cached_candles:
                del buf[: len(buf) - self._max_cached_candles]
        self._candle_cache_updated_at[key] = time.monotonic()

    async def get_candles(
        self, symbol: str, interval: str = "1m", limit: int = 300
    ) -> list[Candle]:
        """Return WS-synced cached klines when fresh, otherwise bootstrap via GET /api/v3/klines."""
        sym = symbol.upper()
        if interval not in SUPPORTED_INTERVALS:
            raise ValueError(f"Unsupported Binance kline interval: {interval}")
        clamped_limit = max(1, min(1000, int(limit)))

        key = (sym, interval)
        cached = self._candles.get(key)
        stream_name = f"{sym.lower()}@kline_{interval}"
        last_updated = self._candle_cache_updated_at.get(key, 0.0)
        if (
            cached is not None
            and len(cached) >= clamped_limit
            and stream_name in self._active_streams
            and (time.monotonic() - last_updated) <= self._candle_cache_ttl_sec
        ):
            return list(cached[-clamped_limit:])

        rows = await self._rest_get(
            "/api/v3/klines",
            params={"symbol": sym, "interval": interval, "limit": clamped_limit},
        )
        now_ms = int(time.time() * 1000)
        candles: list[Candle] = []
        for row in rows:
            close_time = int(row[6])
            candles.append(
                Candle(
                    symbol=sym,
                    interval=interval,
                    open_time_ms=int(row[0]),
                    close_time_ms=close_time,
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                    volume=float(row[5]),
                    quote_volume=float(row[7]),
                    taker_buy_base_vol=float(row[9]),
                    is_closed=close_time <= now_ms,
                )
            )
        if candles:
            self._candles[key] = list(candles[-self._max_cached_candles :])
            self._candle_cache_updated_at[key] = time.monotonic()
        return candles

    async def get_orderbook(self, symbol: str, depth: int = 20) -> OrderBookSnapshot:
        """Return live cached L2 order book or fetch fresh snapshot via GET /api/v3/depth."""
        sym = symbol.upper()
        clamped_depth = max(1, min(100, int(depth)))
        cached = self._orderbooks.get(sym)
        if cached is not None and len(cached.bids) >= min(clamped_depth, 20):
            bids = cached.bids[:clamped_depth]
            asks = cached.asks[:clamped_depth]
            spread, spread_bps = compute_spread(bids, asks)
            return OrderBookSnapshot(
                symbol=sym,
                last_update_id=cached.last_update_id,
                bids=bids,
                asks=asks,
                spread=spread,
                spread_bps=spread_bps,
                timestamp_ms=cached.timestamp_ms,
            )

        payload = await self._rest_get(
            "/api/v3/depth", params={"symbol": sym, "limit": clamped_depth}
        )
        bids = [(float(p), float(q)) for p, q in payload.get("bids", [])]
        asks = [(float(p), float(q)) for p, q in payload.get("asks", [])]
        spread, spread_bps = compute_spread(bids, asks)
        snapshot = OrderBookSnapshot(
            symbol=sym,
            last_update_id=int(payload.get("lastUpdateId", 0)),
            bids=bids,
            asks=asks,
            spread=spread,
            spread_bps=spread_bps,
            timestamp_ms=int(time.time() * 1000),
        )
        self._orderbooks[sym] = snapshot
        return snapshot

    async def ensure_kline_stream(self, symbol: str, interval: str) -> None:
        """Dynamically subscribe to `<sym>@kline_<interval>` if not already active."""
        if interval not in SUPPORTED_INTERVALS:
            raise ValueError(f"Unsupported Binance kline interval: {interval}")
        stream_name = f"{symbol.lower()}@kline_{interval}"
        if stream_name in self._active_streams:
            return
        self._active_streams.add(stream_name)
        if self._active_ws is not None:
            await self._send_ws_control("SUBSCRIBE", [stream_name])

    async def _send_ws_control(self, method: str, params: list[str]) -> None:
        """Send SUBSCRIBE/UNSUBSCRIBE while obeying Binance's <= 5 incoming frames/sec limit."""
        ws = self._active_ws
        if ws is None:
            return
        async with self._ws_send_lock:
            elapsed = time.monotonic() - self._last_ws_send_ts
            if elapsed < 0.25:
                await asyncio.sleep(0.25 - elapsed)
            msg = {"method": method, "params": params, "id": self._ws_msg_id}
            self._ws_msg_id += 1
            with contextlib.suppress(Exception):
                await ws.send(json.dumps(msg))
                self._last_ws_send_ts = time.monotonic()

    def build_combined_ws_url(self) -> str:
        """Construct the Binance combined-stream WebSocket URL."""
        stream_list = "/".join(sorted(self._active_streams))
        return f"{self._ws_base_url}/stream?streams={stream_list}"

    async def _ws_supervisor_loop(self) -> None:
        """Maintain persistent combined WS stream with 24h rotation & exponential backoff."""
        backoff = 1.0
        while not self._stop_event.is_set():
            url = self.build_combined_ws_url()
            connected_at = time.monotonic()
            rotate_requested = False
            try:
                logger.info(
                    "Connecting to Binance combined WS (%d streams)...",
                    len(self._active_streams),
                )
                async with websockets.connect(
                    url,
                    ping_interval=None,  # Echoes Binance 20s server pings automatically
                    close_timeout=5,
                    open_timeout=15,
                    max_size=2**22,
                ) as ws:
                    self._active_ws = ws
                    backoff = 1.0
                    logger.info("Connected to Binance Market Data WS.")

                    while not self._stop_event.is_set():
                        # Proactive 24-hour rotation before Binance's hard disconnect
                        if (time.monotonic() - connected_at) >= self._max_ws_age_sec:
                            logger.info("Proactively rotating Binance WS before 24h limit.")
                            rotate_requested = True
                            break

                        try:
                            raw_msg = await asyncio.wait_for(ws.recv(), timeout=30.0)
                        except TimeoutError:
                            continue

                        if isinstance(raw_msg, bytes):
                            raw_msg = raw_msg.decode("utf-8")

                        should_rotate = await self.handle_ws_message(raw_msg)
                        if should_rotate:
                            logger.info(
                                "Binance serverShutdown received; rotating WS connection cleanly."
                            )
                            rotate_requested = True
                            break
            except asyncio.CancelledError:
                raise
            except (ConnectionClosed, OSError, Exception) as exc:  # noqa: BLE001
                if self._stop_event.is_set():
                    break
                logger.warning("Binance WS disconnected (%s); reconnecting...", exc)
            finally:
                self._active_ws = None
                self._candle_cache_updated_at.clear()

            if self._stop_event.is_set():
                break

            if rotate_requested:
                await asyncio.sleep(0.2)
            else:
                sleep_time = min(30.0, backoff) + random.uniform(0.0, 0.5)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_time)
                except TimeoutError:
                    pass
                backoff = min(30.0, backoff * 2.0)

    async def handle_ws_message(self, raw_msg: str) -> bool:
        """Parse one combined-stream WS frame, update cache, and emit MarketEvent.

        Returns True if Binance signaled `serverShutdown` and the caller should rotate.
        """
        try:
            envelope = json.loads(raw_msg)
        except json.JSONDecodeError:
            logger.debug("Ignoring malformed Binance WS frame.")
            return False

        # Control frame ACK: {"result": null, "id": 1}
        if "result" in envelope and "stream" not in envelope:
            return False

        stream = str(envelope.get("stream", ""))
        data = envelope.get("data", envelope)
        if not isinstance(data, dict):
            return False

        if stream == "!serverShutdown" or data.get("e") == "serverShutdown":
            return True

        now_ms = int(time.time() * 1000)

        if "@kline_" in stream or data.get("e") == "kline":
            k = data.get("k")
            if not isinstance(k, dict):
                return False
            sym = str(k.get("s") or data.get("s") or "").upper()
            interval = str(k.get("i") or stream.split("@kline_")[-1])
            candle = Candle(
                symbol=sym,
                interval=interval,
                open_time_ms=int(k["t"]),
                close_time_ms=int(k["T"]),
                open=float(k["o"]),
                high=float(k["h"]),
                low=float(k["l"]),
                close=float(k["c"]),
                volume=float(k["v"]),
                quote_volume=float(k.get("q", 0.0)),
                taker_buy_base_vol=float(k.get("V", 0.0)),
                is_closed=bool(k.get("x", False)),
            )
            self._upsert_cached_candle(candle)
            await self._emit(
                MarketEvent(
                    event_type="market.kline",
                    symbol=sym,
                    ts_ms=int(data.get("E", now_ms)),
                    data=candle.model_dump(),
                )
            )
            return False

        if stream.endswith("@bookTicker") or (
            "b" in data and "a" in data and "u" in data and "e" not in data
        ):
            sym = str(data.get("s", "")).upper()
            if not sym:
                return False
            best_bid = float(data["b"])
            best_ask = float(data["a"])
            mid = (best_bid + best_ask) / 2.0
            prev = self._tickers.get(sym)
            ticker = TickerData(
                symbol=sym,
                price=prev.price if prev and prev.price > 0 else mid,
                bid=best_bid,
                ask=best_ask,
                change_24h_pct=prev.change_24h_pct if prev else 0.0,
                price_change_24h=prev.price_change_24h if prev else 0.0,
                high_24h=prev.high_24h if prev else mid,
                low_24h=prev.low_24h if prev else mid,
                volume_24h=prev.volume_24h if prev else 0.0,
                quote_volume_24h=prev.quote_volume_24h if prev else 0.0,
                timestamp_ms=now_ms,
            )
            self._tickers[sym] = ticker
            mono_now = time.monotonic()
            last_emit = self._last_ticker_emit.get(sym, 0.0)
            if (mono_now - last_emit) >= self._ticker_throttle_sec:
                self._last_ticker_emit[sym] = mono_now
                await self._emit(
                    MarketEvent(
                        event_type="market.ticker",
                        symbol=sym,
                        ts_ms=now_ms,
                        data=ticker.model_dump(),
                    )
                )
            return False

        if stream.endswith("@ticker") or data.get("e") == "24hrTicker":
            sym = str(data.get("s", "")).upper()
            if not sym:
                return False
            price = float(data["c"])
            bid = float(data.get("b") or price)
            ask = float(data.get("a") or price)
            ts_ms = int(data.get("E", now_ms))
            ticker = TickerData(
                symbol=sym,
                price=price,
                bid=bid if bid > 0 else price,
                ask=ask if ask > 0 else price,
                change_24h_pct=float(data.get("P", 0.0)),
                price_change_24h=float(data.get("p", 0.0)),
                high_24h=float(data.get("h", price)),
                low_24h=float(data.get("l", price)),
                volume_24h=float(data.get("v", 0.0)),
                quote_volume_24h=float(data.get("q", 0.0)),
                timestamp_ms=ts_ms,
            )
            self._tickers[sym] = ticker
            self._last_ticker_emit[sym] = time.monotonic()
            await self._emit(
                MarketEvent(
                    event_type="market.ticker",
                    symbol=sym,
                    ts_ms=ts_ms,
                    data=ticker.model_dump(),
                )
            )
            return False

        if "@depth" in stream or ("bids" in data and "asks" in data):
            sym = stream.split("@")[0].upper() if "@" in stream else str(data.get("s", "")).upper()
            if not sym:
                return False
            bids = [(float(p), float(q)) for p, q in data.get("bids", [])]
            asks = [(float(p), float(q)) for p, q in data.get("asks", [])]
            spread, spread_bps = compute_spread(bids, asks)
            snapshot = OrderBookSnapshot(
                symbol=sym,
                last_update_id=int(data.get("lastUpdateId", 0)),
                bids=bids,
                asks=asks,
                spread=spread,
                spread_bps=spread_bps,
                timestamp_ms=now_ms,
            )
            self._orderbooks[sym] = snapshot

            mono_now = time.monotonic()
            last_emit = self._last_ob_emit.get(sym, 0.0)
            if (mono_now - last_emit) >= self._ob_throttle_sec:
                self._last_ob_emit[sym] = mono_now
                await self._emit(
                    MarketEvent(
                        event_type="market.orderbook",
                        symbol=sym,
                        ts_ms=now_ms,
                        data=snapshot.model_dump(),
                    )
                )
            return False

        return False

    async def _emit(self, event: MarketEvent) -> None:
        """Broadcast a normalized MarketEvent to all registered async listeners."""
        if not self._subscribers:
            return
        for cb in list(self._subscribers):
            try:
                await cb(event)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Market event subscriber error (%s): %s", event.event_type, exc)
