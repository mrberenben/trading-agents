# Repository Structure & Module Boundaries

## Monorepo Layout

```text
trading-agent/
├── AGENTS.md                       # Primary rules & index for LLM agents
├── README.md                       # Human quickstart & project summary
├── .gitignore                      # Ignores data/, artifacts/, .env, node_modules, .venv
├── docs/
│   ├── ARCHITECTURE.md             # System design, DB schema, API/WS contracts, ADRs
│   ├── BINANCE_API.md              # Official Binance Spot public REST/WS contract & limits
│   ├── ML_PIPELINE.md              # Features, prompt/JSON spec, SFT/DPO & evaluation
│   ├── STRUCTURE.md                # This file: layout & module boundaries
│   └── ROADMAP.md                  # Phased milestones & acceptance criteria
│
├── backend/                        # FastAPI server + real-time sim engine
│   ├── pyproject.toml
│   ├── app/
│   │   ├── main.py                 # FastAPI app, lifespan, CORS, router mounts
│   │   ├── config.py               # Pydantic Settings (ports, fees, defaults, model paths)
│   │   ├── db/
│   │   │   ├── database.py         # Async SQLite engine (WAL enabled) + session factory
│   │   │   └── models.py           # SQLAlchemy ORM models (runs, orders, trades, decisions, ...)
│   │   ├── market/
│   │   │   ├── base.py             # MarketDataProvider protocol
│   │   │   ├── binance.py          # Public Binance Spot REST + WS client
│   │   │   └── replay.py           # Historical Parquet replay provider (offline/fallback)
│   │   ├── engine/
│   │   │   ├── simulator.py        # Paper execution, fills, fees, slippage, positions, PnL
│   │   │   ├── guardrails.py       # JSON parsing, schema validation, risk constraints
│   │   │   └── runner.py           # Async agent loop (interval trigger -> features -> model -> sim)
│   │   ├── api/
│   │   │   ├── markets.py          # /markets endpoints
│   │   │   ├── agent.py            # /agent start/pause/stop/reset/status
│   │   │   ├── runs.py             # /runs orders, trades, decisions, equity
│   │   │   ├── models.py           # /models list & activate adapters
│   │   │   ├── training.py         # /training trigger & job status subprocess manager
│   │   │   └── ws.py               # WebSocket broadcast hub
│   │   └── schemas/                # Pydantic request/response & WS payload models
│   └── tests/                      # Unit & integration tests (PnL math, guardrails, API)
│
├── ml/                             # Standalone ML package (features, model adapters, training)
│   ├── pyproject.toml
│   ├── configs/
│   │   ├── qwen3_0.6b_sft.yaml     # Base SFT LoRA hyperparameters
│   │   └── qwen3_0.6b_dpo.yaml     # Retraining DPO hyperparameters
│   ├── features/
│   │   ├── indicators.py           # Deterministic TA indicators (zero look-ahead)
│   │   └── state_builder.py        # Formats indicators + portfolio into compact prompt
│   ├── models/
│   │   ├── base.py                 # BaseTradingModel interface + ModelOutput schema
│   │   ├── qwen3.py                # Qwen/Qwen3-0.6B CUDA bf16 + LoRA + <think> parser
│   │   └── registry.py             # Adapter discovery & factory by model name
│   ├── data/
│   │   ├── fetch_ohlcv.py          # Download historical candles to data/historical/
│   │   ├── build_sft_dataset.py    # Triple-barrier labeling -> ChatML JSONL
│   │   └── export_sim_logs.py      # Convert SQLite runs -> Filtered SFT / DPO datasets
│   ├── training/
│   │   ├── train_sft.py            # LoRA SFT training script
│   │   └── train_dpo.py            # LoRA DPO retraining script
│   ├── eval/
│   │   └── backtest.py             # Deterministic backtester + Buy&Hold / EMA baselines
│   └── tests/                      # Indicator leakage tests, JSON parser tests, backtest sanity
│
├── frontend/                       # Next.js (App Router, TypeScript) CEX UI
│   ├── package.json
│   ├── src/
│   │   ├── app/
│   │   │   ├── layout.tsx          # Dark CEX shell & global header
│   │   │   └── page.tsx            # Main trading workstation view
│   │   ├── components/
│   │   │   ├── AssetSidebar.tsx    # Asset list, search, live price & 24h %
│   │   │   ├── PriceChart.tsx      # TradingView lightweight-charts + BUY/SELL markers
│   │   │   ├── OrderBook.tsx       # Live bids/asks depth + spread
│   │   │   ├── AgentPanel.tsx      # Start/Pause/Stop, model selector, Thinking toggle, live trace
│   │   │   ├── PnlHeader.tsx       # Equity, Unrealized PnL, All-Time PnL, Win Rate
│   │   │   ├── ActivityTabs.tsx    # Open Orders, Positions, Trade History, AI Decision Log
│   │   │   └── ModelModal.tsx      # Compare checkpoints & trigger retraining
│   │   ├── store/
│   │   │   └── tradingStore.ts     # Zustand store hydrated by REST + updated via WS
│   │   └── lib/
│   │       ├── api.ts              # Typed REST client
│   │       └── ws.ts               # Reconnecting WebSocket client
│
├── data/                           # [GITIGNORED] Local runtime data
│   ├── trading_agent.db            # SQLite database
│   ├── historical/                 # Parquet OHLCV files
│   └── datasets/                   # Generated SFT / DPO JSONL datasets
│
└── artifacts/                      # [GITIGNORED] Local ML outputs
    ├── adapters/                   # Versioned LoRA checkpoints (e.g., qwen3-0.6b-sft-v1/)
    └── eval_reports/               # Backtest JSON metrics per checkpoint
```

## Module Dependency Rules
1. **`ml/` has ZERO dependency on `backend/` or `frontend/`**: It must be runnable standalone from CLI for offline data prep, training, and backtesting.
2. **`backend/` imports ONLY inference & feature modules from `ml/`** (`ml.features`, `ml.models`). Training scripts (`ml.training`) are launched as isolated subprocesses so VRAM is cleanly reclaimed after training finishes.
3. **`frontend/` communicates ONLY via `backend` REST + WebSocket** (no direct exchange calls from the browser, so the UI and AI agent always see the exact same market prices and timestamps).
4. **Shared Python Environment**: Recommend a single root `.venv` (Python 3.11+) installing both `ml/` and `backend/` in editable mode (`pip install -e ./ml -e ./backend`) to avoid duplicate PyTorch CUDA installations.
