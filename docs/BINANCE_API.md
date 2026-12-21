# Binance Spot Public Market Data Contract

> Derived from official Binance Developer Docs (`https://developers.binance.com/en/docs/llms-full.txt`).
> **Scope**: Public, unauthenticated (`Security: NONE`) Spot Market Data ONLY. Never call signed/trading endpoints or attach API keys.

## 1. Base Endpoints (Market-Data-Only Primary)

| Channel | Primary (Market Data Only) | Fallback (Public Spot) | Notes |
| :--- | :--- | :--- | :--- |
| **REST** | `https://data-api.binance.vision` | `https://api.binance.com`, `https://api-gcp.binance.com` | Zero auth; only serves public market endpoints. |
| **WebSocket** | `wss://data-stream.binance.vision:443` | `wss://stream.binance.com:9443`, `wss://stream.binance.com:443` | Market streams only; User Data Stream unavailable by design. |

- All timestamps are **Unix milliseconds (UTC)** by default.
- All price & quantity values arrive as **strings** (parse with `Decimal` for order/filter rounding, `float` for TA indicators).

## 2. REST Endpoints Used

| Endpoint | Weight | Key Params | Usage in Trading Agents |
| :--- | :--- | :--- | :--- |
| `GET /api/v3/ping` | 1 | — | Connectivity health check. |
| `GET /api/v3/time` | 1 | — | Clock sync check (`serverTime`). |
| `GET /api/v3/exchangeInfo` | 20 | `symbols=["BTCUSDT",...]` (or `permissions=SPOT&symbolStatus=TRADING`) | Fetch once at startup & cache: `TRADING` status + `PRICE_FILTER` (`tickSize`), `LOT_SIZE` (`minQty`, `stepSize`), `NOTIONAL` (`minNotional`). |
| `GET /api/v3/ticker/24hr` | **2** (1–20 syms), 40 (21–100), 80 (omitted) | `symbols=["BTCUSDT",...]`, `symbolStatus=TRADING`, `type=FULL\|MINI` | Initial asset sidebar snapshot. **Always pass `symbols`** to keep weight = 2. |
| `GET /api/v3/klines` | 2 | `symbol`, `interval`, `startTime`, `endTime`, `limit` (default 500, **max 1000**) | Chart bootstrap + historical ML dataset downloads (`ml/data/fetch_ohlcv.py`). Chronological order. |
| `GET /api/v3/depth` | 5 (`limit` 1–100) | `symbol`, `limit=20` | Initial order book snapshot. |
| `GET /api/v3/ticker/bookTicker` | 2 (1 sym) / 4 (multi) | `symbols=["BTCUSDT",...]` | Best bid/ask bootstrap. |

**Supported `interval` values (case-sensitive)**:
`1s`, `1m`, `3m`, `5m`, `15m`, `30m`, `1h`, `2h`, `4h`, `6h`, `8h`, `12h`, `1d`, `3d`, `1w`, `1M`.

**`GET /api/v3/klines` Row Schema (array by index)**:
`[0: open_time_ms, 1: open, 2: high, 3: low, 4: close, 5: base_vol, 6: close_time_ms, 7: quote_vol, 8: num_trades, 9: taker_buy_base_vol, 10: taker_buy_quote_vol, 11: ignore]`

**Historical Pagination Rule (`fetch_ohlcv.py`)**:
- Pass `startTime` + `limit=1000`; advance next `startTime = last_row[6] + 1` (or `last_row[0] + interval_ms`) until `endTime` is reached or fewer than `limit` rows return.
- Use `/api/v3/klines` (not `/api/v3/uiKlines`) for ML features so historical candles match live WS klines identically.

## 3. WebSocket Market Streams Used

- **Combined stream URL**: `wss://data-stream.binance.vision:443/stream?streams=<s1>/<s2>/...`
- **Combined envelope**: `{"stream": "<streamName>", "data": <rawPayload>}`
- **Symbol casing**: Stream symbols MUST be **lowercase** (e.g., `btcusdt@kline_5m`).
- **Dynamic subscription**: Send `{"method":"SUBSCRIBE"|"UNSUBSCRIBE","params":[...],"id":1}`; success returns `{"result":null,"id":1}`.

| Stream Name | Speed | Payload Fields Used | Purpose |
| :--- | :--- | :--- | :--- |
| `<sym>@kline_<interval>` | 2000ms (1000ms for `1s`) | `k.t` (open ms), `k.T` (close ms), `k.o/h/l/c`, `k.v` (base vol), `k.q` (quote vol), `k.V` (taker buy base), `k.x` (**closed flag**) | Live chart updates + rolling feature window. Trigger bar-close agent ticks when `k.x == true`. |
| `<sym>@bookTicker` | Real-time | `s`, `u`, `b` (best bid), `B`, `a` (best ask), `A` | Accurate simulated fill prices, spread bps, and live unrealized PnL mark price. |
| `<sym>@depth20@100ms` | 100ms (or `@depth20` 1000ms) | `lastUpdateId`, `bids[[p,q]]`, `asks[[p,q]]` | CEX OrderBook UI + top-10 orderbook imbalance feature (no 7500-level diff book sync required). |
| `<sym>@ticker` | 1000ms | `s`, `c` (last), `P` (24h %), `p`, `h`, `l`, `v`, `q`, `b`, `a` | Live 24h stats for watched symbols. *(Do NOT use `!ticker@arr` — **deprecated** by Binance; use `<sym>@ticker` or `!miniTicker@arr`.)* |

## 4. Rate Limits, Reliability & Reconnection Rules (Mandatory)

### REST Limits
- IP-based `REQUEST_WEIGHT`: **6,000 / 1 minute** (verify live limits via `exchangeInfo.rateLimits`).
- Monitor response header `X-MBX-USED-WEIGHT-1M` and throttle proactively above 80% usage.
- On **HTTP `429`** (rate limit) or **HTTP `418`** (IP auto-ban, 2 min–3 days): **immediately stop polling and sleep for `Retry-After` seconds** (with jitter). Never tight-loop retry.
- On **HTTP `403`** (WAF): check URL encoding and ensure no SQL keywords appear in requests.

### WebSocket Lifecycle & Limits
- **Limits**: Max **5 incoming frames/sec** (including PING/PONG/SUBSCRIBE), max **1024 streams/connection**, max **300 connection attempts / 5 min / IP**.
- **Keepalive**: Server sends a `ping` frame every **20s**; client MUST reply with a `pong` frame echoing ping's payload within **60s** (`websockets` library handles this automatically when `ping_interval` is left compatible).
- **24-Hour Disconnect**: Every connection closes at 24h; implement seamless reconnect with exponential backoff + jitter (capped, e.g., 1s -> 30s) and automatic stream re-subscription.
- **Graceful `serverShutdown`**: Handle `{"stream":"!serverShutdown","data":{"e":"serverShutdown","T":...}}` (or raw `e == "serverShutdown"`) by opening a replacement WS connection before timestamp `T` to avoid gaps.
