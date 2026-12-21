# ML & Retraining Pipeline Specification

## 1. Model Abstraction (`ml/models/`)

All inference and training use a swappable interface:
- `BaseTradingModel`: `load(base_model, adapter_path=None)`, `predict(state_prompt, enable_thinking=False) -> ModelOutput`, `unload()`.
- Default implementation: `Qwen3TradingModel` wrapping `Qwen/Qwen3-0.6B` (`torch.bfloat16`, `device_map="cuda"`).
- **Dual Mode Handling**:
  - `enable_thinking=False` (default for fast ticks): passes `enable_thinking=False` to `tokenizer.apply_chat_template(...)`. Fast (~30–100ms), concise JSON output.
  - `enable_thinking=True` (educational / inspection mode): captures `<think>...</think>` into `thinking_text` for UI visualization, strips it before JSON parsing.

## 2. State Representation (Compact Token Budget)

Target **< 350 input tokens** per decision so `0.6B` models stay fast and focused. Compute all indicators deterministically in Python (`ml/features/indicators.py`) with zero look-ahead bias:

```json
{
  "symbol": "BTCUSDT",
  "tf": "5m",
  "price": 84250.5,
  "returns_pct": {"1bar": 0.18, "3bar": 0.42, "12bar": -0.65, "48bar": 1.90},
  "indicators": {
    "ema_9_dist_pct": 0.12,
    "ema_21_dist_pct": 0.28,
    "ema_50_dist_pct": -0.40,
    "rsi_14": 56.4,
    "macd_hist": 18.2,
    "atr_14_pct": 0.31,
    "bb_pos": 0.64,
    "vol_zscore_20": 1.35
  },
  "orderbook": {"spread_bps": 0.8, "imbalance_top10": 0.22},
  "portfolio": {
    "cash_pct": 0.65,
    "position_pct": 0.35,
    "unrealized_pnl_pct": 0.84,
    "bars_in_position": 6,
    "last_action": "BUY"
  },
  "recent_candles": [
    {"o": 84010, "h": 84120, "l": 83980, "c": 84100, "v_rel": 1.1},
    {"o": 84100, "h": 84260, "l": 84090, "c": 84250.5, "v_rel": 1.4}
  ]
}
```
*(Keep `recent_candles` to the last 5–8 bars normalized or rounded; never dump 200 raw candles into prompt text.)*

## 3. Strict Output Schema & Guardrails

Model MUST return a single JSON object (after optional `</think>`):

```json
{
  "action": "BUY | SELL | HOLD",
  "size_pct": 0.25,
  "confidence": 0.72,
  "reason": "Short 1-sentence rationale"
}
```

**Deterministic Guardrails (`backend/app/engine/guardrails.py`)**:
1. Extract JSON block; validate via Pydantic (`action` in enum, `size_pct` clamped to `[0.10, 0.50]` or `0.0` for `HOLD`, `confidence` in `[0, 1]`).
2. Invalid JSON or parse error -> log `valid_json=False`, force `HOLD`.
3. `BUY` when `cash_usdt < min_order_usdt` or `position_pct >= max_position_pct` (default `0.90`) -> convert to `HOLD` (or reject with reason).
4. `SELL` when `position_qty == 0` -> convert to `HOLD`.
5. Cooldown rule (configurable, e.g., min 1 bar between flips) to prevent fee-burning churn.

## 4. Phase 1: Initial Offline Training (Historical Crypto Data)

### Step A — Data Ingestion (`ml/data/fetch_ohlcv.py`)
- Fetch public historical OHLCV from Binance Market-Data-Only REST `GET https://data-api.binance.vision/api/v3/klines` (weight 2, max `limit=1000` per request; see [docs/BINANCE_API.md](BINANCE_API.md)).
- Paginate chronologically with `startTime` (`next_start = last_close_time_ms + 1`), respecting `X-MBX-USED-WEIGHT-1M` (<6000/min) and `429 Retry-After` backoff.
- Default universe: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `BNBUSDT` at `5m` and `15m` over 12–24 months. Use `/api/v3/klines` (not `uiKlines`) so training candles match live `<sym>@kline_<interval>` bars (including `taker_buy_base_vol`).
- Store partitioned Parquet under `data/historical/{symbol}_{tf}.parquet`.
- **Live Alignment**: Trigger feature recalculation on closed klines (`k.x == true`) or explicitly mark in-progress bar state so live inference matches training semantics.
- **Chronological Split (Strict)**:
  - Train: oldest 70%
  - Validation: next 15%
  - Test (held-out): most recent 15% (never touched during training/tuning).

### Step B — Label & SFT Dataset Generation (`ml/data/build_sft_dataset.py`)
Use **Triple-Barrier / Forward-Return Oracle Labeling** (fee-aware):
- For each bar $t$, inspect future horizon $H$ (e.g., 6–12 bars) using take-profit threshold $+\tau$, stop-loss $-\sigma$, and round-trip cost $c = 2 \times (\text{fee} + \text{slippage})$:
  - If net forward return $> \tau + c$ (and hits TP before SL) -> `BUY` (if flat/underweight) or `HOLD` (if already long).
  - If net forward return $< -\sigma - c$ (and holding position) -> `SELL`.
  - Otherwise -> `HOLD`.
- Balance classes (down-sample excessive `HOLD` rows so the model doesn't collapse into always predicting `HOLD`).
- Generate compact, grounded synthetic `reason` text from the actual active indicators (e.g., `"EMA9 > EMA21 with rising volume and RSI 56"`).
- Output ChatML JSONL under `data/datasets/sft_v1/{train,val}.jsonl`.

### Step C — LoRA Fine-Tuning (`ml/training/train_sft.py`)
- Framework: `transformers` + `peft` (LoRA) + `trl.SFTTrainer` on CUDA `bfloat16`.
- Suggested starter LoRA config for `Qwen3-0.6B`:
  - `r=16`, `lora_alpha=32`, `lora_dropout=0.05`
  - `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
  - `lr=2e-4` (cosine schedule), `epochs=2–3`, `max_seq_length=1024`, gradient accumulation as needed for effective batch size 32.
- Save adapter to `artifacts/adapters/qwen3-0.6b-sft-v1/`.

## 5. Phase 2: Retraining Loop from Live Simulation Logs

When the user triggers retraining from accumulated simulation runs (`ml/training/retrain_from_logs.py`):

1. **Outcome Attribution**: Join `decisions` with resulting `trades` and subsequent mark prices over horizon $H$ to score each decision:
   - Executed `BUY`/`SELL`: reward = net realized PnL % (or horizon mark-to-market return net of fees) minus drawdown penalty.
   - `HOLD`: counterfactual reward = avoided loss (positive if price dropped while flat, negative if major rally missed).
2. **Dataset Construction (Two Supported Modes)**:
   - **Mode 1 — Filtered SFT (Default, simplest & stable)**: Keep top-performing decisions (positive risk-adjusted reward) + mix 30–50% replay samples from original `sft_v1` to prevent catastrophic forgetting.
   - **Mode 2 — DPO Preference Tuning (`trl.DPOTrainer`, Advanced)**: For losing decisions, pair `(prompt, chosen=hindsight_better_action, rejected=actual_losing_action)` and run LoRA DPO (`beta=0.1`, `lr=5e-5`) starting from the active SFT adapter.
3. **Evaluation Gate (Before Promotion)**:
   - Run the newly trained adapter through the deterministic offline backtester (`ml/eval/backtest.py`) on the held-out validation slice.
   - Compute & record: **Total Return %**, **Sharpe Ratio**, **Max Drawdown %**, **Win Rate**, **Profit Factor**, **Trade Count**, **Valid JSON Rate %**, and **Buy-and-Hold Delta**.
   - Register checkpoint in `model_versions` table. User can compare metrics in the UI and activate (or roll back) any checkpoint.

## 6. Educational Baselines (Required for Honest Evaluation)

Every backtest & UI evaluation report compares the AI agent against:
1. **Buy & Hold** (same initial capital & time window)
2. **Untrained Base Model** (`Qwen/Qwen3-0.6B` zero-shot)
3. **Simple Rule Baseline** (e.g., EMA 9/21 crossover)

This makes the project genuinely educational: users can directly observe whether fine-tuning and retraining actually improve PnL, drawdown, and JSON reliability.
