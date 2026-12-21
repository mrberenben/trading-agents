# Implementation Roadmap

Execute milestones strictly in order. Each milestone must pass its **Done Criteria** before moving to the next.

---

## M0 — Project Scaffolding & Environment Verification
**Goal**: Working monorepo skeleton, Python CUDA environment check, DB init, and CI-ready lint/test commands.
- [x] Initialize `.gitignore`, shared Python `.venv` config (`ml/pyproject.toml`, `backend/pyproject.toml`), and Next.js TypeScript app (`frontend/`).
- [x] Add a CUDA smoke-check script verifying PyTorch GPU access + `Qwen/Qwen3-0.6B` tokenizer/model load in `bf16`.
- [x] Set up SQLite (WAL) connection & initial ORM tables in `backend/app/db/`.

**Done Criteria**:
- `pytest` runs cleanly in `backend/` and `ml/`.
- `pnpm run build` succeeds in `frontend/`.
- CUDA smoke test prints GPU name and generates 1 valid token from `Qwen/Qwen3-0.6B`.

---

## M1 — Market Data Service & Paper Trading Engine
**Goal**: Reliable real-time market ingestion + mathematically verified paper-trading simulator (no LLM yet).
- [x] Implement `MarketDataProvider` protocol + Binance Spot Market-Data-Only client (`https://data-api.binance.vision`, `wss://data-stream.binance.vision:443`; see [docs/BINANCE_API.md](BINANCE_API.md)) for `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `BNBUSDT`, plus Parquet historical replay fallback.
- [x] Handle Binance REST/WS reliability rules: cache `/api/v3/exchangeInfo` filters (`tickSize`, `stepSize`, `minNotional`), pass explicit `symbols` on `/api/v3/ticker/24hr` (weight 2), honor `X-MBX-USED-WEIGHT-1M` & `429`/`418` `Retry-After` backoff, subscribe via combined streams (`@kline_<tf>`, `@bookTicker`, `@depth20@100ms`, `@ticker` — never deprecated `!ticker@arr`), and handle `ping/pong`, `serverShutdown`, and 24h reconnects.
- [x] Implement `simulator.py`: virtual wallet, market order fills against live best bid/ask with fees + slippage, `exchangeInfo` precision/lot rounding, average entry price, unrealized PnL, realized PnL, all-time PnL, equity snapshots, and Buy-and-Hold benchmark tracking.
- [x] Implement deterministic `guardrails.py` (schema validation, cash/inventory checks, max position %, cooldown).
- [x] Expose REST endpoints (`/markets`, `/runs/...`) and WebSocket stream (`/ws/stream`).

**Done Criteria**:
- Unit tests verify exact PnL, fee, slippage, weighted-average entry, and partial-sell accounting.
- Backend streams live ticks, klines, and orderbook updates over WebSocket without unhandled disconnects.

---

## M2 — CEX-Style Frontend UI
**Goal**: Interactive Centralized Exchange workspace wired to live market data and manual/mock paper-trading verification.
- [x] Build dark-theme CEX layout: `AssetSidebar`, `PriceChart` (KLineChart `klinecharts/KLineChart` with live candles + BUY/SELL markers), `OrderBook`, and `PnlHeader` (Unrealized PnL, All-Time PnL, Equity).
- [x] Build `ActivityTabs`: Open Orders, Current Positions, Trade History, and AI Decision Log (with expandable `<think>` trace viewer).
- [x] Build `AgentPanel` controls (Start / Pause / Stop / Reset, symbol/timeframe/interval selector, Thinking Mode toggle, checkpoint selector).
- [x] Wire Zustand store + auto-reconnecting WebSocket client.

**Done Criteria**:
- Switching assets updates chart, order book, and live price cleanly in <1s.
- Simulated orders immediately update chart markers, open/filled tables, unrealized PnL (on every tick), and all-time PnL.

---

## M3 — Feature Engine & Live AI Agent Runtime (Base `Qwen3-0.6B`)
**Goal**: End-to-end autonomous agent watching live prices and executing simulated trades using base `Qwen/Qwen3-0.6B`.
- [ ] Implement `ml/features/indicators.py` and `state_builder.py` (compact JSON state <350 tokens).
- [ ] Implement `BaseTradingModel` + `Qwen3TradingModel` (CUDA `bf16`, LoRA loading, `enable_thinking` toggle, `<think>` extraction).
- [ ] Implement `backend/app/engine/runner.py`: scheduled agent decision loop with single-inference concurrency lock, guardrail enforcement, DB logging (`decisions` + `orders` + `trades`), and WS broadcast.

**Done Criteria**:
- Starting the agent in the UI produces periodic decisions logged in SQLite and visible live in the UI (including `<think>` trace when enabled).
- Malformed model outputs safely fall back to `HOLD` without crashing the loop.
- Zero look-ahead bias verified by unit test on `indicators.py`.

---

## M4 — Historical Dataset, Offline Backtester & LoRA SFT Training (v1)
**Goal**: Train `Qwen3-0.6B` on historical crypto data and measure performance against baselines.
- [ ] Implement `ml/data/fetch_ohlcv.py` (paginate `GET https://data-api.binance.vision/api/v3/klines` with `limit=1000`, `startTime` cursor, and `X-MBX-USED-WEIGHT-1M`/`429` backoff to save multi-symbol `5m`/`15m` Parquet history).
- [ ] Implement `ml/data/build_sft_dataset.py` (chronological 70/15/15 split, fee-aware triple-barrier oracle labeling, class balancing, ChatML JSONL).
- [ ] Implement `ml/training/train_sft.py` (LoRA `bf16` SFT via `peft` + `trl`) saving `artifacts/adapters/qwen3-0.6b-sft-v1/`.
- [ ] Implement `ml/eval/backtest.py` comparing `sft-v1` vs Base `Qwen3-0.6B` vs Buy & Hold vs EMA Crossover on held-out test slice.
- [ ] Register `sft-v1` in `model_versions` so it is selectable in the UI.

**Done Criteria**:
- Training completes cleanly on local CUDA GPU and saves adapter + evaluation report JSON.
- `sft-v1` achieves >98% valid JSON output rate on held-out test data and can be loaded/run live from the UI.

---

## M5 — Self-Improvement Retraining Loop (Train Again from Sim History)
**Goal**: Turn logged simulation decisions & PnL outcomes into improved checkpoints.
- [ ] Implement `ml/data/export_sim_logs.py`: score logged decisions by realized/horizon net PnL and generate Filtered SFT (with replay mix) and DPO preference datasets.
- [ ] Implement `ml/training/train_dpo.py` and unified `retrain_from_logs` CLI runner.
- [ ] Add backend `/training/retrain` subprocess runner + job status polling (pauses live GPU inference during training to avoid VRAM contention).
- [ ] Add UI `ModelModal` to view checkpoint metrics (Return, Sharpe, Drawdown, Win Rate), trigger retraining from selected runs, and switch active adapter.

**Done Criteria**:
- User can accumulate simulated trades, click **Retrain** (or run CLI), produce `v2` LoRA checkpoint, view its backtest report vs `v1`, and activate it for live paper trading.

---

## M6 — Polish, Robustness & Educational Telemetry
**Goal**: Make the system enjoyable and insightful for ML experimentation.
- [ ] Add Equity Curve vs Buy-and-Hold overlay chart in UI.
- [ ] Add Historical Replay Mode selector in UI (replay past volatile days at 10x–60x speed to watch the AI trade fast).
- [ ] Support simulated Limit Orders (open orders resting in order book until live price crosses them).
- [ ] Add export button (CSV/JSONL) for trade history & decision logs.

**Done Criteria**:
- Full replay mode + live mode + retraining loop all verified end-to-end with documentation up to date.
