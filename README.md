# Trading Agents

An educational AI & ML paper-trading application where an open-source LLM (`Qwen/Qwen3-0.6B` by default, swappable) is fine-tuned on historical crypto market data, watches live markets inside a Centralized Exchange (CEX)-style UI, executes simulated `BUY` / `SELL` / `HOLD` orders, tracks real-time Unrealized & All-Time PnL, and retrains on its own logged trading history.

> **Educational Simulation Only**: No real funds, no exchange API keys, and no real orders are ever placed.

## Core Stack
- **Model**: `Qwen/Qwen3-0.6B` (swappable adapter, native Thinking / Non-Thinking toggle, local NVIDIA CUDA `bf16` + LoRA)
- **Backend**: Python 3.11+, FastAPI, WebSockets, SQLite (WAL)
- **ML Pipeline**: PyTorch (CUDA), HuggingFace `transformers`, `peft`, `trl`, Parquet
- **Frontend**: Next.js (TypeScript), shadcn/ui (BaseUI), Tailwind CSS, KLineChart `klinecharts/KLineChart`

## Documentation
- [AGENTS.md](AGENTS.md) — Rules, constraints, and entry point for LLM coding agents
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture, PnL accounting, DB schema, API/WS contracts, ADRs
- [docs/BINANCE_API.md](docs/BINANCE_API.md) — Official Binance Spot public REST/WS endpoints, payloads, and rate limits
- [docs/ML_PIPELINE.md](docs/ML_PIPELINE.md) — Feature engineering, prompt/JSON contract, SFT/DPO training & retraining loop
- [docs/STRUCTURE.md](docs/STRUCTURE.md) — Monorepo layout and module boundaries
- [docs/ROADMAP.md](docs/ROADMAP.md) — Phased implementation plan (M0–M6) and acceptance criteria
