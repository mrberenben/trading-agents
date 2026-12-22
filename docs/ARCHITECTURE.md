# Architecture & Key Decisions

## 1. System Overview

```mermaid
flowchart LR
    EX["Public Exchange Feed\n(Binance WS/REST + Replay Fallback)"] --> MD["Market Data Service"]
    MD --> FE["Feature Engine\n(OHLCV + Indicators + Book)"]
    MD --> SIM["Paper Execution & PnL Engine"]
    MD --> WS["FastAPI WebSocket Hub"]

    FE --> INF["Model Runtime\n(Qwen3-0.6B + Active LoRA)"]
    SIM --> INF
    INF --> GRD["Risk Guardrails & Validator"]
    GRD --> SIM

    SIM --> DB[("SQLite (WAL)\nOrders, Trades, Decisions, Equity")]
    SIM --> WS
    WS --> UI["Next.js CEX UI\n(Chart, Book, Agent Trace, PnL)"]

    DB --> RET["Retraining Pipeline\n(Filtered SFT / DPO + Backtest Gate)"]
    HIST[("Parquet Historical Candles")] --> RET
    RET --> REG["LoRA Adapter Registry"]
    REG --> INF
```

## 2. Core Components

| Component | Responsibility |
| :--- | :--- |
| **Market Data Service** | Connects to Binance Market-Data-Only public endpoints (`https://data-api.binance.vision`, `wss://data-stream.binance.vision:443`; see [docs/BINANCE_API.md](BINANCE_API.md)) behind a pluggable provider protocol, with Parquet Historical Replay fallback. Streams combined `<sym>@kline_<tf>`, `<sym>@bookTicker`, `<sym>@depth20@100ms`, and `<sym>@ticker` while honoring 24h reconnect, `serverShutdown`, and `429`/`Retry-After` rules. |
| **Feature Engine** | Maintains rolling candle windows per symbol & timeframe; computes technical indicators and orderbook stats into a compact state snapshot. |
| **Model Runtime** | Loads base model (`Qwen/Qwen3-0.6B` default) + selected LoRA adapter on local CUDA GPU (`bf16`). Supports `enable_thinking` toggle and hot-swapping adapters between runs. |
| **Risk Guardrails** | Pure Python validator between LLM output and execution. Enforces JSON schema, balance sufficiency, cached Binance `exchangeInfo` filters (`tickSize`, `stepSize`, `minQty`, `minNotional`), max position %, trade cooldown, and `HOLD` fallback on errors. |
| **Paper Execution & PnL Engine** | Simulates market/limit fills against live best bid/ask (or mark price + slippage bps) with configurable fee (default 0.10%). Tracks cash, average entry price, open orders, unrealized PnL, realized PnL, and equity snapshots. |
| **Persistence Layer** | SQLite (WAL mode) for operational/simulation records; Parquet/JSONL for historical OHLCV and ML datasets. |
| **CEX-Style Frontend** | Next.js dark-theme exchange workspace: asset list, TradingView candlestick chart with BUY/SELL markers, live order book, open orders, trade & decision history (with expandable `<think>` traces), agent controls, and live Unrealized + All-Time PnL header. |

## 3. PnL & Accounting Spec (Deterministic)

Spot-only simulation starting with configurable `initial_capital_usdt` (default `$10,000`):
- **Buy fill**:
  - `fill_price = ask_price * (1 + slippage_bps / 10_000)`
  - `fee_usdt = notional_usdt * fee_rate`
  - `qty = (notional_usdt - fee_usdt) / fill_price`
  - `avg_entry_price = ((old_qty * old_avg) + (qty * fill_price)) / (old_qty + qty)`
- **Sell fill**:
  - `fill_price = bid_price * (1 - slippage_bps / 10_000)`
  - `gross_usdt = qty * fill_price`, `fee_usdt = gross_usdt * fee_rate`
  - `realized_pnl = (fill_price - avg_entry_price) * qty - fee_usdt`
- **Live Metrics (updated every ticker event)**:
  - `unrealized_pnl = (mark_price - avg_entry_price) * position_qty`
  - `all_time_realized_pnl = SUM(trades.realized_pnl)` (per run + global aggregate)
  - `total_equity = cash_usdt + SUM(position_qty * mark_price)`
  - `all_time_pnl = total_equity - initial_capital_usdt` (`all_time_pnl_pct = all_time_pnl / initial_capital_usdt * 100`)

## 4. Database Schema (SQLite)

| Table | Key Columns | Purpose |
| :--- | :--- | :--- |
| `runs` | `id`, `symbol`, `timeframe`, `model_version_id`, `thinking_enabled`, `initial_capital`, `status`, `started_at`, `ended_at` | Isolates simulation sessions for clean A/B comparison across checkpoints. |
| `model_versions` | `id`, `name`, `base_model`, `adapter_path`, `training_type` (`base`/`sft`/`dpo`), `metrics_json`, `is_active`, `created_at` | Tracks base model & retrained LoRA checkpoints. |
| `decisions` | `id`, `run_id`, `symbol`, `timestamp`, `state_json`, `prompt_text`, `thinking_text`, `raw_output`, `action`, `size_pct`, `confidence`, `valid_json`, `latency_ms`, `executed_order_id` | Full audit log + direct input for retraining pipeline. |
| `orders` | `id`, `run_id`, `symbol`, `side`, `order_type`, `status` (`OPEN`/`FILLED`/`CANCELLED`/`REJECTED`), `requested_qty`, `filled_qty`, `limit_price`, `avg_fill_price`, `fee_usdt`, `reject_reason`, `created_at`, `filled_at` | Powers CEX Open Orders & Order History panels. |
| `trades` | `id`, `run_id`, `order_id`, `symbol`, `side`, `qty`, `price`, `fee_usdt`, `realized_pnl`, `executed_at` | Immutable fill ledger; source of realized PnL. |
| `positions` | `run_id`, `symbol`, `qty`, `avg_entry_price`, `updated_at` | Current holdings per active run. |
| `equity_snapshots` | `id`, `run_id`, `timestamp`, `cash_usdt`, `holdings_value`, `unrealized_pnl`, `realized_pnl`, `total_equity`, `benchmark_equity` | Feeds PnL & equity curve chart vs Buy-and-Hold. |

## 5. API & WebSocket Contracts

### REST (`http://localhost:8000/api/v1`)
- `GET /markets` — Supported assets with live price, 24h change %, volume.
- `GET /markets/mode` | `POST /markets/mode` | `POST /markets/replay/control` — Inspect and hot-swap between Live Binance feed and Historical Parquet Replay (`10x`–`60x` speed, pause/resume, interval & volatile window seek).
- `GET /markets/{symbol}/candles?interval=1m&limit=300` — Historical + recent OHLCV for chart init.
- `GET /markets/{symbol}/orderbook?depth=20` — Snapshot of top bids/asks.
- `GET /markets/{symbol}/filters` — Cached Binance `exchangeInfo` filters (`tickSize`, `stepSize`, `minQty`, `minNotional`).
- `POST /agent/start` — Start simulation run (`symbol`, `timeframe`, `decision_interval_sec`, `model_version_id`, `thinking_enabled`, `initial_capital`).
- `POST /agent/pause` | `POST /agent/stop` | `POST /agent/reset` — Lifecycle controls.
- `GET /agent/status` — Current run state, active model, GPU/runtime status, portfolio & PnL summary.
- `POST /runs/{run_id}/orders` | `DELETE /runs/{run_id}/orders/{order_id}` — Place simulated `MARKET` or resting `LIMIT` orders and cancel open limit orders.
- `GET /runs/{run_id}/orders` | `/trades` | `/decisions` | `/equity` — Paginated history for UI panels & Equity Curve chart.
- `GET /runs/{run_id}/export?kind=trades|decisions&format=csv|jsonl` — Downloadable CSV/JSONL export for trade history and AI decision logs.
- `GET /models` | `POST /models/activate` — List and switch base/LoRA checkpoints.
- `POST /training/retrain` | `GET /training/jobs` | `GET /training/jobs/{job_id}` — Trigger & monitor retraining from logged runs.

### WebSocket (`ws://localhost:8000/ws/stream?symbol=BTCUSDT`)
Server pushes typed JSON envelopes `{ "type": "...", "ts": 173..., "data": {...} }`:
- `market.ticker` — Live price, bid, ask, 24h change.
- `market.kline` — Live updating candle for chart.
- `market.orderbook` — Throttled L2 depth delta/snapshot (e.g., 250ms–500ms).
- `market.mode` — Feed mode change / replay status update (`live` vs `replay`).
- `agent.decision` — New decision, `<think>` trace, action, latency.
- `sim.order_update` — Order created/resting/filled/cancelled/rejected.
- `sim.trade` — Immutable fill execution record.
- `sim.portfolio` — Updated cash, reserved/available cash, position, unrealized PnL, realized PnL, all-time PnL.

## 6. Architecture Decision Records (ADRs)

| ID | Decision | Rationale |
| :--- | :--- | :--- |
| **ADR-01** | Default model `Qwen/Qwen3-0.6B` behind `BaseTradingModel` adapter | Native thinking/non-thinking toggle, strong LoRA/DPO support, ~1.2 GB VRAM in `bf16`; adapter keeps model swappable (`Qwen2.5-0.5B-Instruct`, Qwen3-1.7B, etc.). |
| **ADR-02** | PyTorch CUDA `bf16` + HF `transformers`/`peft`/`trl` (no mandatory vLLM/Unsloth) | Native Windows 11 compatibility without Linux-only build pain; 0.6B inference latency is already ~30–150ms on consumer NVIDIA GPUs. |
| **ADR-03** | Feature-engineered state prompt (not raw OHLCV tables) | 0.6B LLMs struggle with raw multi-column numeric tables; precomputed indicators + compact JSON drastically improve signal and cut tokens. |
| **ADR-04** | SQLite (WAL) + Parquet instead of Postgres/TimescaleDB | Zero external service setup for an educational local app; SQLite easily handles single-user tick/order logs, Parquet handles millions of training candles. |
| **ADR-05** | Binance Market-Data-Only endpoints (`data-api.binance.vision` + `data-stream.binance.vision`) behind `MarketDataProvider` + Replay fallback | Official unauthenticated market-data-only domain structurally prevents private/trading calls, avoids `!ticker@arr` deprecation, uses `@depth20@100ms` (no 7500-level local book sync overhead), and supports offline Parquet replay. |
| **ADR-06** | Single inference lock / worker queue in backend | Prevents concurrent CUDA OOM or overlapping decisions for the same run; training runs in a separate subprocess to isolate GPU memory. |
