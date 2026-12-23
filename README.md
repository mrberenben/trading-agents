# Trading Agents

> Educational AI & ML leveraged paper-trading workstation. A locally fine-tuned open-source LLM (`Qwen/Qwen3-0.6B`, swappable) paired with a 33-feature LightGBM alpha model watches live crypto markets in a CEX-style UI, executes simulated Long/Short leveraged orders (`5x`–`100x`), logs every reasoning trace and fill to SQLite, and retrains on accumulated history.

> [!CAUTION]
> **Educational Simulation Only — Not Financial Advice.**
> This project never integrates authenticated exchange trading APIs, API keys, or real order execution. All market data comes strictly from public market-data-only endpoints, and all positions, margin, fees, slippage, and liquidations are locally simulated.

![Trading Agents Workstation UI](docs/assets/workstation-preview.png)

---

## Pre-Trained Weights on Hugging Face

Model weights and datasets are excluded from Git to keep the repository lightweight (~2.4 MB). Pre-trained LoRA weights are hosted on Hugging Face under **Apache-2.0**:

| Artifact | Hugging Face Repo | Base Model | Size | License | Notes |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **Perpetual SFT LoRA (Recommended)** | [`mrberenben/qwen3-0.6b-perp-sft-v2`](https://huggingface.co/mrberenben/qwen3-0.6b-perp-sft-v2) | [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) | ~49 MB | Apache-2.0 | Balanced L/S, `52.6%` WR, `1.03` PF |
| Perpetual DPO LoRA (v1 Baseline) | [`mrberenben/qwen3-0.6b-perp-dpo-v1`](https://huggingface.co/mrberenben/qwen3-0.6b-perp-dpo-v1) | [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) | ~49 MB | Apache-2.0 | Early DPO preference baseline |

### Download into the App (1 Command)

```bash
# Recommended balanced SFT checkpoint
hf download mrberenben/qwen3-0.6b-perp-sft-v2 --local-dir artifacts/adapters/qwen3-0.6b-perp-sft-v2

# Optional: v1 DPO checkpoint
hf download mrberenben/qwen3-0.6b-perp-dpo-v1 --local-dir artifacts/adapters/qwen3-0.6b-perp-dpo-v1
```

On startup, the FastAPI backend (`init_db`) automatically scans `artifacts/adapters/` for `adapter_config.json`, registers the checkpoint in SQLite, and makes it selectable in the UI Model Selector. The base model (`Qwen/Qwen3-0.6B`, ~1.2 GB) is downloaded automatically by `transformers` on first inference.

---

## Key Features

- **Leveraged Paper Perpetuals (`5x`–`100x`, Long + Short)**: Isolated-margin USDT-M paper-trading engine supporting Market and resting Limit orders, automatic maker/taker fees (`0.02%` / `0.04%`), slippage (`2 bps`), liquidation price calculation, take-profit / stop-loss monitoring, and Buy-and-Hold benchmark tracking.
- **Toggleable Risk Control**: Switch between **Managed Risk** (UI slider presets from conservative to high-risk that deterministically enforce leverage, sizing, TP/SL) or **Autonomous Mode** (the LLM proposes leverage, size, TP, and SL within hard Python guardrails).
- **Deterministic Guardrails**: The LLM outputs structured JSON intent only (`OPEN_LONG` | `OPEN_SHORT` | `CLOSE` | `HOLD`). Margin checks, position caps, leverage bounds, and invalid-JSON fallback (`HOLD`) are strictly enforced in Python.
- **Hybrid LightGBM Alpha + Fast Local Qwen3 Runtime**:
  - Optional 33-feature LightGBM 3-class directional alpha model (`FLAT` / `LONG` / `SHORT`) trained on OHLCV, order-book depth, open interest, funding rate, basis, long/short ratios, and liquidation skew.
  - Windows + CUDA native inference using pure-PyTorch `StaticCache` + CUDA Graph single-token decode (zero Linux-only dependencies such as `vllm`, `flash-attn`, or `triton`), toggleable `<think>` token budget, and JSON early-stopping.
- **Live Public Market Feed & Historical Replay**:
  - Streams live public Binance Spot & Futures data for `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, and `BNBUSDT`.
  - Hot-swap into local Historical Parquet Replay (`10x`–`60x` speed, peak-volatility presets, pause/resume) for repeatable experiments.
- **CEX-Style Workstation UI**:
  - Built with Next.js 16, React 19, Tailwind CSS v4, `shadcn/ui` (`@base-ui/react`), KLineChart, and Zustand.
  - Virtualized L2 Order Book with smooth GPU-composited depth transitions and live Buy/Sell imbalance bar.
  - Real-time AI Stream panel showing live agent phase, `<think>` traces, decisions, latency, and tok/s.
  - Equity Curve vs Buy-and-Hold chart, full trade/order/decision tables, and one-click CSV / JSONL exports.
- **End-to-End Retraining Loop**: Run chronological out-of-sample backtests and launch Filtered SFT or Contrastive LoRA DPO retraining directly from logged simulation runs.

---

## System Requirements

### Hardware

| Tier | CPU / RAM | GPU / VRAM | Disk Space | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Minimum (CPU-only)** | 4+ cores, 8 GB RAM | None (CPU fallback) | ~5 GB | Slower inference (`fp32`), UI & paper engine fully functional |
| **Recommended (CUDA)** | 6+ cores, 16 GB RAM | NVIDIA CUDA GPU, **4+ GB VRAM** | ~10 GB | Tested on **Windows 11 + GTX 1650 SUPER (4 GiB VRAM)**; inference uses ~1.2 GB VRAM, LoRA DPO training peaks at ~2.4 GB VRAM |

### Software Prerequisites

- **OS**: Windows 11 (primary target), Linux, or macOS
- **Python**: `3.11+` (`3.12` recommended)
- **Node.js**: `20+` and [`pnpm`](https://pnpm.io/) (`pnpm@12` or `npm` fallback)
- **NVIDIA GPU Drivers + CUDA-enabled PyTorch** (for GPU acceleration)
- **Git Bash** (on Windows, to run `./start.sh`)
- **Hugging Face CLI (`hf`)**: included via `huggingface_hub` or installed via `curl -LsSf https://hf.co/cli/install.sh | bash -s`

---

## Architecture & Project Structure

```text
trading-agent/
├── frontend/                 # Next.js 16 (App Router, TypeScript), Tailwind v4, shadcn/ui, KLineChart, Zustand
├── backend/                  # FastAPI, Uvicorn, SQLAlchemy 2 (async SQLite + WAL), WebSockets, Paper Simulator
├── ml/                       # Standalone PyTorch / Transformers / PEFT / TRL / LightGBM pipeline & backtester
├── docs/                     # Architecture, Binance API contract, ML pipeline, structure & roadmap
├── start.sh                  # Single-command launcher for backend (:8000) + frontend (:3000)
├── data/                     # (gitignored) Local SQLite DB, historical Parquet candles, generated SFT/DPO datasets
└── artifacts/                # (gitignored) Local LoRA adapters, LightGBM alpha model, eval reports
```

`backend/` imports only inference adapters and feature utilities from `ml/` — training scripts never run inside request handlers, and model-agnostic adapter interfaces allow swapping `Qwen/Qwen3-0.6B` for other Hugging Face causal LMs.

---

## Installation & Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/mrberenben/trading-agents.git
cd trading-agents
```

### 2. Create Python Environment & Install Backend + ML Packages

```bash
python -m venv .venv
```

Activate the environment:
- **Windows (PowerShell)**: `.\.venv\Scripts\Activate.ps1`
- **Windows (Git Bash)**: `source .venv/Scripts/activate`
- **Linux / macOS**: `source .venv/bin/activate`

Install PyTorch with CUDA support first (check [pytorch.org](https://pytorch.org/get-started/locally/) for your CUDA version; tested with CUDA 12.6):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Then install the local `backend` and `ml` packages in editable mode:

```bash
pip install -e "./backend[dev]" -e "./ml[dev]"
```

Verify CUDA visibility:

```bash
python -m ml.scripts.cuda_check
```

### 3. Install Frontend Dependencies

```bash
cd frontend
pnpm install
cd ..
```

### 4. Download Pre-Trained Adapter(s) from Hugging Face

```bash
hf download mrberenben/qwen3-0.6b-perp-sft-v2 --local-dir artifacts/adapters/qwen3-0.6b-perp-sft-v2
```

*(Optionally also download `mrberenben/qwen3-0.6b-perp-dpo-v1`, skip this step to start with base `Qwen/Qwen3-0.6B` only, or train your own LoRA + LightGBM models below.)*

### 5. Launch the App

Run both the FastAPI backend and Next.js frontend together:

```bash
./start.sh
```

> **Windows PowerShell tip**: Run `"C:\Program Files\Git\bin\bash.exe" start.sh`, or launch the two services in separate terminals:
> ```powershell
> # Terminal 1 (Backend)
> cd backend; ..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
>
> # Terminal 2 (Frontend)
> cd frontend; pnpm run dev
> ```

Once running:
- **Trading Workstation UI**: http://localhost:3000
- **Backend API**: http://127.0.0.1:8000
- **Interactive API Docs (Swagger)**: http://127.0.0.1:8000/docs
- **Live WebSocket Stream**: `ws://127.0.0.1:8000/ws/stream?symbol=BTCUSDT&interval=1m`

---

## Using the Workstation

1. **Select Market & Timeframe**: Use the top-left market selector dropdown (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `BNBUSDT`) and chart interval controls (`1m`, `5m`, `15m`, `1h`).
2. **Choose Model Checkpoint**: Open the **Models** modal in the top bar to switch between `qwen3-0.6b-base` and any discovered LoRA adapter (such as `qwen3-0.6b-perp-sft-v2` or `qwen3-0.6b-perp-dpo-v1`), inspect backtest metrics, or trigger retraining.
3. **Configure Agent**:
   - Set **Decision Interval** (e.g. `15s`–`60s`) and toggle **`<think>` Reasoning** on/off.
   - Toggle **Risk Control** on to pick a leverage/TP/SL risk preset via the slider, or turn it off to let the model choose within hard guardrails.
   - Optionally switch between **Live Binance** and **Historical Replay** mode.
4. **Start Agent**: Click **Start Agent** and watch live reasoning, order fills, unrealized/realized PnL, and the equity curve update in real time.

---

## ML Training, Backtesting & Retraining Pipeline

All splits are strictly chronological (no shuffling, no lookahead leakage). Run from the repository root with `.venv` active:

### 1. Fetch Public Historical Futures & Derivatives Data

```bash
python -m ml.data.fetch_futures_data --symbols BTCUSDT ETHUSDT SOLUSDT BNBUSDT --intervals 1m 5m --days 90
```

### 2. Train the 33-Feature LightGBM Alpha Model

```bash
python -m ml.alpha.lgbm_signal --futures-dir data/futures --output-dir artifacts/alpha/lgbm_perp_v1
```

### 3. Build Chronological SFT & DPO Datasets

```bash
python -m ml.data.build_perp_dataset --futures-dir data/futures --output-dir data/datasets/perp_sft_v1
```

### 4. Fine-Tune `Qwen/Qwen3-0.6B` with LoRA (SFT → DPO)

```bash
# Stage 1: Supervised Fine-Tuning (SFT)
python -m ml.scripts.train_sft --config ml/configs/qwen3_0.6b_perp_sft.yaml

# Stage 2: Contrastive Direct Preference Optimization (DPO)
python -m ml.training.train_dpo --config ml/configs/qwen3_0.6b_perp_dpo.yaml
```

### 5. Run Chronological Out-of-Sample Perpetual Backtest

```bash
python -m ml.eval.perp_backtest \
  --parquet data/futures/BTCUSDT_5m.parquet \
  --symbol BTCUSDT \
  --timeframe 5m \
  --checkpoint-name qwen3-0.6b-perp-dpo-v1 \
  --adapter-path artifacts/adapters/qwen3-0.6b-perp-dpo-v1 \
  --output-report artifacts/eval_reports/qwen3-0.6b-perp-dpo-v1.json
```

### 6. Retrain from Logged Simulation Runs

```bash
python -m ml.scripts.retrain_from_logs --version-name qwen3-0.6b-dpo-v2 --mode dpo
```

---

## Metrics & Benchmarks

### 1. Chronological Out-of-Sample Perpetual Backtest (`BTCUSDT`, `5m`)

Evaluated on a held-out 180-bar (`5m`, decision stride `2`, `$10,000` initial capital, isolated margin, simulated taker/maker fees & slippage) window:

| Strategy / Checkpoint | Valid JSON | Liquidations | Closed Trades (L / S) | Win Rate | Profit Factor | Total Return | Max Drawdown | Avg Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `buy_and_hold` (1x spot ref) | 100.0% | 0 | 0 | — | — | -1.75% | 2.41% | — |
| `lgbm_alpha_baseline` | 100.0% | 0 | 16 (0 / 16) | 62.50% | 0.74 | -8.76% | 14.24% | <1 ms |
| `qwen3-0.6b-perp-sft-v2` ([HF](https://huggingface.co/mrberenben/qwen3-0.6b-perp-sft-v2)) | **100.0%** | **0** | 19 (5 / 15) | 52.63% | **1.03** | -3.23% | 10.37% | ~2.03 s (`16.8 tok/s`) |
| `qwen3-0.6b-perp-dpo-v1` ([HF](https://huggingface.co/mrberenben/qwen3-0.6b-perp-dpo-v1)) | **100.0%** | **0** | 47 (0 / 47) | 27.66% | 0.54 | -17.77% | 18.99% | ~2.28 s (`17.7 tok/s`) |

> [!NOTE]
> `qwen3-0.6b-perp-dpo-v1` is an early v1 research baseline trained on a small initial DPO preference set (80 train / 16 val pairs; `eval_loss=0.0458`, `eval_rewards/accuracies=1.00`, `eval_rewards/margins=3.65`, peak VRAM `2,356 MB`). It achieves 100% valid JSON formatting and 0 liquidations, but exhibits short bias on this window and is intended as an open starting point for further dataset scaling and retraining.

### 2. LightGBM 3-Class Directional Alpha Model (`lgbm_perp_v1`)

- **Dataset**: 8 symbol/timeframe series (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `BNBUSDT` × `1m`, `5m`), 33 technical + derivatives features, `434,948` train / `93,204` val / `93,204` test rows (strict chronological split + 4 out-of-fold blocks)
- **Validation**: Log-loss `1.0667` (vs `1.0986` uniform baseline), accuracy `41.79%`, precision@0.45: `30.55%` (long) / `39.70%` (short)
- **Test**: Log-loss `1.0919`, accuracy `38.60%`, precision@0.45: `33.00%` (long) / `30.65%` (short)
- **Top Feature Splits**: `atr_14_pct`, `oi_chg_5m_pct`, `top_acc_ls_log`, `htf_ema_dist_pct`, `tf_min`, `top_pos_ls_log`, `ema_50_dist_pct`, `liq_skew`

---

## Configuration

Backend settings in [`backend/app/config.py`](backend/app/config.py) can be overridden via environment variables or a local `.env` file:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DEFAULT_BASE_MODEL` | `Qwen/Qwen3-0.6B` | Base Hugging Face model ID (swappable) |
| `MARKET_PROVIDER` | `binance` | `binance`, `replay`, or `auto` |
| `DEFAULT_INITIAL_CAPITAL` | `100.0` | Starting paper equity in USDT |
| `DEFAULT_LEVERAGE` | `25` | Default perpetual leverage (`5`–`100`) |
| `DEFAULT_TAKER_FEE_RATE` | `0.0004` | Simulated taker fee (`4 bps`) |
| `DEFAULT_MAKER_FEE_RATE` | `0.0002` | Simulated maker fee (`2 bps`) |
| `DEFAULT_SLIPPAGE_BPS` | `2.0` | Simulated market execution slippage |
| `ALPHA_MODEL_DIR` | `artifacts/alpha/lgbm_perp_v1` | Path to optional LightGBM alpha model |

---

## Testing & Verification

```bash
# Backend unit & API/WS tests + linter
cd backend && pytest && ruff check .

# ML pipeline, features, backtest & model tests
cd ml && pytest

# Frontend lint & production build
cd frontend && pnpm run lint && pnpm run build
```

---

## Documentation

- [`AGENTS.md`](AGENTS.md) — Core non-negotiable rules, tech stack, and conventions
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System architecture, PnL accounting, DB schema, REST/WS contracts
- [`docs/BINANCE_API.md`](docs/BINANCE_API.md) — Public Binance REST/WebSocket endpoints and rate limits
- [`docs/ML_PIPELINE.md`](docs/ML_PIPELINE.md) — Feature engineering, prompt/JSON schema, SFT & DPO retraining loop
- [`docs/STRUCTURE.md`](docs/STRUCTURE.md) — Monorepo layout and module boundaries
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — Phased build milestones and acceptance criteria

---

## License

This repository and the pre-trained Hugging Face model weights ([`mrberenben/qwen3-0.6b-perp-sft-v2`](https://huggingface.co/mrberenben/qwen3-0.6b-perp-sft-v2), [`mrberenben/qwen3-0.6b-perp-dpo-v1`](https://huggingface.co/mrberenben/qwen3-0.6b-perp-dpo-v1)) are released under the **Apache License 2.0** — see [LICENSE](LICENSE) for details (matching the upstream [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) base model). Provided **"AS IS"** without warranty of any kind.
