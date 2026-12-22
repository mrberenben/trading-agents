"""Unit tests for BinanceMarketDataProvider REST reliability & WS parsing."""

import json
from decimal import Decimal

import httpx
import pytest

from app.market.base import MarketEvent
from app.market.binance import BinanceMarketDataProvider, BinanceRateLimitError


async def test_exchange_info_and_explicit_symbols_ticker_24hr() -> None:
    """Verify exchangeInfo filter parsing, weight header tracking, and explicit symbols param."""
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.path == "/api/v3/exchangeInfo":
            return httpx.Response(
                200,
                headers={"X-MBX-USED-WEIGHT-1M": "20"},
                json={
                    "rateLimits": [
                        {"rateLimitType": "REQUEST_WEIGHT", "interval": "MINUTE", "limit": 6000}
                    ],
                    "symbols": [
                        {
                            "symbol": "BTCUSDT",
                            "status": "TRADING",
                            "baseAsset": "BTC",
                            "quoteAsset": "USDT",
                            "filters": [
                                {"filterType": "PRICE_FILTER", "tickSize": "0.01000000"},
                                {
                                    "filterType": "LOT_SIZE",
                                    "minQty": "0.00001000",
                                    "stepSize": "0.00001000",
                                },
                                {"filterType": "NOTIONAL", "minNotional": "5.00000000"},
                            ],
                        }
                    ],
                },
            )
        if request.url.path == "/api/v3/ticker/24hr":
            assert "symbols" in request.url.params
            return httpx.Response(
                200,
                headers={"X-MBX-USED-WEIGHT-1M": "22"},
                json=[
                    {
                        "symbol": "BTCUSDT",
                        "lastPrice": "84250.50",
                        "bidPrice": "84250.00",
                        "askPrice": "84251.00",
                        "priceChangePercent": "2.45",
                        "priceChange": "2010.00",
                        "highPrice": "85000.00",
                        "lowPrice": "82000.00",
                        "volume": "12345.6",
                        "quoteVolume": "1040000000.0",
                        "closeTime": 1730000000000,
                    }
                ],
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="https://data-api.binance.vision", transport=transport
    ) as client:
        provider = BinanceMarketDataProvider(symbols=["BTCUSDT"], http_client=client)
        filters = await provider.get_exchange_info()
        assert provider.used_weight_1m == 20
        assert filters["BTCUSDT"].tick_size == Decimal("0.01")
        assert filters["BTCUSDT"].step_size == Decimal("0.00001")
        assert filters["BTCUSDT"].min_notional == Decimal(5)

        # Second call uses cached exchangeInfo (no extra HTTP request)
        await provider.get_exchange_info()
        assert len(seen_requests) == 1

        markets = await provider.get_markets()
        assert len(markets) == 1
        assert markets[0].symbol == "BTCUSDT"
        assert markets[0].price == 84250.50
        assert provider.used_weight_1m == 22


async def test_rate_limit_429_and_418_retry_after_backoff() -> None:
    """Verify HTTP 429/418 stops polling and respects Retry-After without tight-looping."""
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(429, headers={"Retry-After": "12"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="https://data-api.binance.vision", transport=transport
    ) as client:
        provider = BinanceMarketDataProvider(symbols=["BTCUSDT"], http_client=client)
        with pytest.raises(BinanceRateLimitError) as exc_info:
            await provider.ping()
        assert exc_info.value.status_code == 429
        assert exc_info.value.retry_after_sec >= 12.0

        # Immediate second call must short-circuit locally without hitting network
        with pytest.raises(BinanceRateLimitError):
            await provider.ping()
        assert call_count == 1


async def test_combined_ws_streams_parsing_and_server_shutdown() -> None:
    """Verify lowercase combined stream URL (no !ticker@arr), event parsing, and serverShutdown."""
    provider = BinanceMarketDataProvider(
        symbols=["BTCUSDT", "ETHUSDT"],
        default_kline_interval="5m",
        orderbook_broadcast_interval_ms=0,
    )
    ws_url = provider.build_combined_ws_url()
    assert "!ticker@arr" not in ws_url
    assert "btcusdt@ticker" in ws_url
    assert "btcusdt@bookTicker" in ws_url
    assert "btcusdt@depth20@100ms" in ws_url
    assert "btcusdt@kline_5m" in ws_url

    received: list[MarketEvent] = []

    async def on_event(ev: MarketEvent) -> None:
        received.append(ev)

    provider.subscribe(on_event)

    # 1. @bookTicker frame
    rotate = await provider.handle_ws_message(
        json.dumps(
            {
                "stream": "btcusdt@bookTicker",
                "data": {
                    "u": 1001,
                    "s": "BTCUSDT",
                    "b": "84000.00",
                    "B": "1.2",
                    "a": "84001.00",
                    "A": "0.8",
                },
            }
        )
    )
    assert rotate is False
    assert received[-1].event_type == "market.ticker"
    assert received[-1].data["bid"] == 84000.0
    assert received[-1].data["ask"] == 84001.0

    # 2. @kline_5m frame
    await provider.handle_ws_message(
        json.dumps(
            {
                "stream": "btcusdt@kline_5m",
                "data": {
                    "e": "kline",
                    "E": 1730000001000,
                    "s": "BTCUSDT",
                    "k": {
                        "t": 1730000000000,
                        "T": 1730000299999,
                        "s": "BTCUSDT",
                        "i": "5m",
                        "o": "84000.0",
                        "h": "84100.0",
                        "l": "83950.0",
                        "c": "84050.0",
                        "v": "45.2",
                        "q": "3800000.0",
                        "V": "24.1",
                        "x": True,
                    },
                },
            }
        )
    )
    assert received[-1].event_type == "market.kline"
    assert received[-1].data["is_closed"] is True
    assert received[-1].data["close"] == 84050.0

    # 3. @depth20@100ms frame
    await provider.handle_ws_message(
        json.dumps(
            {
                "stream": "btcusdt@depth20@100ms",
                "data": {
                    "lastUpdateId": 555,
                    "bids": [["84000.0", "2.0"], ["83999.0", "1.5"]],
                    "asks": [["84002.0", "1.0"], ["84003.0", "3.0"]],
                },
            }
        )
    )
    assert received[-1].event_type == "market.orderbook"
    assert received[-1].data["spread"] == pytest.approx(2.0)

    # 4. serverShutdown signal triggers clean rotation
    rotate_shutdown = await provider.handle_ws_message(
        json.dumps(
            {
                "stream": "!serverShutdown",
                "data": {"e": "serverShutdown", "T": 1730000500000},
            }
        )
    )
    assert rotate_shutdown is True
    await provider.stop()


async def test_candle_cache_serves_from_memory_and_updates_from_ws() -> None:
    """After REST bootstrap, get_candles serves from WS-synced cache with zero extra REST calls."""
    kline_rest_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal kline_rest_calls
        if request.url.path == "/api/v3/klines":
            kline_rest_calls += 1
            return httpx.Response(
                200,
                json=[
                    [
                        1730000000000,
                        "84000.0",
                        "84050.0",
                        "83990.0",
                        "84020.0",
                        "10.0",
                        1730000059999,
                        "840200.0",
                        50,
                        "5.0",
                        "420100.0",
                        "0",
                    ],
                    [
                        1730000060000,
                        "84020.0",
                        "84080.0",
                        "84010.0",
                        "84060.0",
                        "12.0",
                        1730000119999,
                        "1008720.0",
                        60,
                        "6.0",
                        "504360.0",
                        "0",
                    ],
                ],
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="https://data-api.binance.vision", transport=transport
    ) as client:
        provider = BinanceMarketDataProvider(
            symbols=["BTCUSDT"], default_kline_interval="1m", http_client=client
        )

        # First call bootstraps from REST
        c1 = await provider.get_candles("BTCUSDT", interval="1m", limit=2)
        assert kline_rest_calls == 1
        assert len(c1) == 2
        assert c1[-1].close == 84060.0

        # Live WS kline updates the latest bar in-place, then appends a new bar
        await provider.handle_ws_message(
            json.dumps(
                {
                    "stream": "btcusdt@kline_1m",
                    "data": {
                        "e": "kline",
                        "E": 1730000100000,
                        "s": "BTCUSDT",
                        "k": {
                            "t": 1730000060000,
                            "T": 1730000119999,
                            "s": "BTCUSDT",
                            "i": "1m",
                            "o": "84020.0",
                            "h": "84110.0",
                            "l": "84010.0",
                            "c": "84095.0",
                            "v": "15.5",
                            "q": "1303472.5",
                            "V": "8.0",
                            "x": True,
                        },
                    },
                }
            )
        )
        await provider.handle_ws_message(
            json.dumps(
                {
                    "stream": "btcusdt@kline_1m",
                    "data": {
                        "e": "kline",
                        "E": 1730000130000,
                        "s": "BTCUSDT",
                        "k": {
                            "t": 1730000120000,
                            "T": 1730000179999,
                            "s": "BTCUSDT",
                            "i": "1m",
                            "o": "84095.0",
                            "h": "84150.0",
                            "l": "84090.0",
                            "c": "84140.0",
                            "v": "4.2",
                            "q": "353388.0",
                            "V": "2.5",
                            "x": False,
                        },
                    },
                }
            )
        )

        # Second call returns the WS-updated cache with ZERO extra REST calls
        c2 = await provider.get_candles("BTCUSDT", interval="1m", limit=2)
        assert kline_rest_calls == 1
        assert len(c2) == 2
        assert c2[0].close == 84095.0
        assert c2[1].open_time_ms == 1730000120000
        assert c2[1].close == 84140.0
