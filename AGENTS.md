# AGENTS.md — Trading Agents

> Educational AI & ML paper-trading platform. A locally fine-tuned open-source LLM (`Qwen/Qwen3-0.6B` default, swappable) watches real-time crypto markets, executes simulated `BUY` / `SELL` / `HOLD` orders in a CEX-style UI, logs every decision & outcome, and retrains on accumulated history.

## Non-Negotiable Rules
1. **Simulation Only**: NEVER integrate authenticated exchange trading APIs, API keys, or real order placement. Only use Binance public market-data-only endpoints (`https://data-api.binance.vision`, `wss://data-stream.binance.vision:443`) + local paper-trading engine.
2. **Deterministic Guardrails**: The LLM outputs intent only (`BUY` | `SELL` | `HOLD`). Position sizing bounds, balance checks, fees, slippage, and invalid-JSON fallbacks (`HOLD`) MUST be enforced in Python code.
3. **Leveraged Paper Perpetuals (v2)**: Long + Short isolated-margin simulation (5x–100x, USDT-margined), strictly simulated with no real exchange trading APIs.
4. **Windows + CUDA Native First**: Target Windows 11 + NVIDIA CUDA using standard `torch` (bf16), `transformers`, `peft`, `trl`, and `sqlite`. Do NOT require Linux-only packages (`vllm`, `flash-attn`, `triton`) as hard dependencies.
5. **No Data Leakage**: Historical training/validation/test splits MUST be strictly chronological. Never shuffle time-series splits or use future candles in feature calculation.
6. **Model-Agnostic Interface**: All inference and fine-tuning code must go through the model adapter abstraction (`Qwen/Qwen3-0.6B` default; swappable via config).

## Documentation Index (Load Only What You Need)
| Task Area | Read First |
| :--- | :--- |
| System design, APIs, WS events, DB schema, ADRs | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Binance Spot public REST/WS contract, payloads & rate limits | [docs/BINANCE_API.md](docs/BINANCE_API.md) |
| Features, prompt/JSON contract, training & retraining loop | [docs/ML_PIPELINE.md](docs/ML_PIPELINE.md) |
| Folder layout, module boundaries, config & storage | [docs/STRUCTURE.md](docs/STRUCTURE.md) |
| Phased build plan & milestone acceptance criteria | [docs/ROADMAP.md](docs/ROADMAP.md) |

## Tech Stack (Locked)
- **Frontend**: Next.js (App Router, TypeScript), Tailwind CSS, shadcn/ui (BaseUI), KLineChart `klinecharts/KLineChart`, Zustand (live state), native WebSocket.
- **Backend**: Python 3.11+, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2 (async SQLite + WAL), `httpx`, `websockets`, `pandas`/`numpy`/`ta`.
- **ML / Training**: PyTorch (CUDA, `bfloat16`), HuggingFace `transformers`, `peft` (LoRA), `trl` (SFT & DPO), `datasets`, `pyarrow` (Parquet).
- **Default Base Model**: `Qwen/Qwen3-0.6B` (~1.2 GB VRAM in `bf16`, supports toggleable `<think>` reasoning).

## Standard Commands (Target Conventions)
- Backend dev: `cd backend && uvicorn app.main:app --reload --port 8000`
- Frontend dev: `cd frontend && pnpm run dev` (port 3000)
- Backend tests: `cd backend && pytest`
- Frontend check: `cd frontend && pnpm run lint && pnpm run build`
- Offline training: `cd ml && python -m scripts.train_sft --config configs/qwen3_0.6b_sft.yaml`
- Retraining from sim logs: `cd ml && python -m scripts.retrain_from_logs --run-ids ...`

## Agent Working Protocol
- Before coding a milestone, check [docs/ROADMAP.md](docs/ROADMAP.md) for scope and Done criteria.
- Keep `backend/`, `frontend/`, and `ml/` decoupled via shared schemas/contracts — `backend` imports inference adapters from `ml`, never training scripts at request time.
- Never commit model weights, datasets, or SQLite DB files (keep under `data/` and `artifacts/`).
