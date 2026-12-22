# Hybrid Perpetual Alpha + Fast FP16 Qwen3-0.6B Design

**Date:** 2026-12-22  
**Status:** Approved  
**Target Hardware:** Windows 11 + NVIDIA GeForce GTX 1650 SUPER (`sm_75`, CC 7.5, 4 GiB VRAM)  
**Target LLM:** `Qwen/Qwen3-0.6B` (LoRA fine-tuned, swappable via `BaseTradingModel`)

---

## 1. Intent & Why

In live leveraged paper trading (Run #15), the active checkpoint (`qwen3-0.6b-dpo-v2`) repeatedly outputs `OPEN_LONG` until `max_margin_reached`, never opens `OPEN_SHORT`, never proactively takes profits (`CLOSE`), and takes too long per decision for fast 5x–100x scalping.

Three root causes explain this behavior:
1. **Training/Prompt Mismatch**: All existing datasets and LoRA checkpoints (`sft-v1`, `dpo-v2`) were trained exclusively on spot long-only `BUY`/`SELL`/`HOLD` data on 5m/15m spot candles. They have zero examples of `OPEN_SHORT`, leveraged ROE profit-taking (`CLOSE`), or `leverage`/`tp_pct`/`sl_pct`.
2. **Missing Positioning & Microstructure Signal**: The state JSON only exposes lagging OHLCV indicators + a single `imbalance_top10` scalar. It lacks Futures Open Interest, Long/Short crowding, taker CVD, perp–spot basis, funding rate, estimated liquidation clusters, higher-timeframe trend, and peak unrealized ROE (`peak_roe_pct`).
3. **Suboptimal Inference on Turing (`CC 7.5`)**: `Qwen3TradingModel` currently forces `torch.bfloat16` on CUDA even on Turing GPUs (`CC < 8.0`) that lack native BF16 Tensor Cores (emulating BF16 on CUDA cores instead of using native FP16 Tensor Cores). It also re-prefills the static system prompt every tick, decodes every token through HuggingFace's tokenizer inside the CUDA Graph loop, and uses a 64-token `<think>` budget with verbose JSON fields on `HOLD`/`CLOSE`.

**Goal:** Build and train a fast, genuinely analytical, profitable leveraged perpetual scalping system on `Qwen/Qwen3-0.6B` that:
- Executes balanced **Long + Short** entries, **fast ROE profit-taking (`CLOSE`)**, and disciplined **`HOLD`** without long-pyramiding collapse.
- Achieves maximum `tok/s` and sub-second decision latency on GTX 1650 SUPER (`< 500 ms` with thinking off, `< 900 ms` with concise structured thinking on).
- Trains and evaluates strictly chronologically with zero look-ahead leakage on free public Binance Vision USDT-M Futures data, with a clean ingestion hook for external liquidation heatmap/positioning exports later.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Inference Speed (`tok/s`)**: Auto-select native `torch.float16` on `CC < 8.0` (keep `bf16` on `CC >= 8.0`), add Static System-Prompt KV Prefix Caching, replace per-token `tokenizer.decode()` with an O(1) vocab lookup table, tighten `<think>` budget to 32 tokens, and emit slim JSON on `HOLD`/`CLOSE`.
- **Free Public Futures Data + Causal Derivatives Engine**: Download 90 days of `1m` and `5m` USDT-M Futures data for `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `BNBUSDT` from `data.binance.vision` (`klines`, `premiumIndexKlines`, `fundingRate`, 5m `metrics` with OI + Global Retail L/S + Top-Trader Account L/S + Top-Trader Position L/S + Taker L/S, and `bookDepth` `±1%`/`±2%` orderbook depth imbalance) + compute strictly causal CVD, perp–spot basis, whale-vs-retail positioning divergence, HTF trend/regime, and local multi-tier estimated liquidation-map clusters. Also support optional external/Coinalyze historical realized-liquidation import and record live `!forceOrder@arr` liquidations locally for future retraining.
- **Live Read-Only Futures Context**: Poll public unauthenticated Binance Futures market-data endpoints (`fapi.binance.com`) in the backend (rolling 5m OI history, funding, basis, all 3 L/S ratios, taker ratio, and Futures depth `±1%`/`±2%` imbalance) so every live feature matches offline training 1:1, plus record public `!forceOrder@arr` realized liquidations locally (strictly isolated from Historical Replay mode).
- **Hybrid LightGBM Alpha Model (`<1 ms`)**: Train a strictly causal, walk-forward out-of-fold (OOF) 3-class `LGBMClassifier` (`FLAT`, `LONG`, `SHORT`) predicting fee-and-liquidation-aware scalping outcomes; pass its calibrated `p_long`, `p_short`, and `edge_bps` into the state JSON.
- **Leveraged SFT + DPO + Perp Backtest Pipeline**: Build a 4-class balanced leveraged dataset (`OPEN_LONG`, `OPEN_SHORT`, `CLOSE`, `HOLD`) with mixed fast-mode (60% direct JSON) + concise-reasoning mode (40% `<=28`-token `<think>`), a leveraged `PerpBacktestEngine`, and a leveraged sim-log exporter/retrainer (`retrain_from_logs.py`) so UI retraining works end-to-end for perps.
- **Trained & Registered Live Checkpoint**: Run the full data download, LightGBM training, LoRA SFT, contrastive/hard-negative LoRA DPO, held-out `PerpBacktestEngine` evaluation, and SQLite registration/activation on this machine.

### Non-Goals
- No real-money trading, exchange API keys, or authenticated order endpoints (Non-Negotiable Rule #1).
- No switch to larger base models (`Qwen3-1.7B`/`4B`) — stick with `Qwen/Qwen3-0.6B` for speed.
- No paid third-party data subscriptions required (CoinGlass/Hyblock/Coinalyze are supported via an optional CSV/Parquet merge hook, never required).
- No breaking changes to existing spot-only unit tests or `BaseTradingModel` public interface.

### Anti-Goals (Failure Modes to Prevent)
- **In-sample LightGBM leakage into SFT**: Feeding overfitted in-sample LightGBM probabilities into the SFT training set would teach the LLM to blindly trust noisy probabilities that degrade out-of-sample. Prevented via chronological expanding-window OOF predictions inside the 70% train split.
- **Long-spam / pyramiding collapse**: Model repeatedly emitting `OPEN_LONG` when already long. Prevented via explicit no-pyramiding training examples, DPO rejection pairs, and clear prompt/portfolio rules (`side`, `roe`, `peak_roe`).
- **FP16 numerical instability (`NaN` logits)**: Prevented by clamping attention mask fill values to `-1e4` (never `-65504` / `-inf` overflow edge) and verifying logit/output parity in tests.
- **Live vs. Offline Feature Skew**: Every feature key computed in offline training (`ml/features/derivatives.py` + `ml/alpha/features.py`) must use the exact same code path and key names in live `AgentRunner`.

---

## 3. Constraints

- **Simulation Only (`AGENTS.md` Rule #1)**: Strictly unauthenticated public market-data endpoints only:
  - Historical bulk archives: `https://data.binance.vision/data/futures/um/...`
  - Public Futures market-data REST (read-only): `https://fapi.binance.com/fapi/v1/*`, `https://fapi.binance.com/futures/data/*`
  - Existing Spot public endpoints (`data-api.binance.vision`, `data-stream.binance.vision`) remain untouched for primary chart/orderbook feeds.
- **Windows 11 + CUDA Native (`AGENTS.md` Rule #4)**: No `vllm`, `flash-attn`, or `triton`. Always pass `use_kernels=False` on `from_pretrained()`. Only standard Windows pip wheels (`lightgbm`, `scikit-learn` added to `ml/pyproject.toml`).
- **VRAM Ceiling**: 4 GiB total on GTX 1650 SUPER. Inference must stay `< 1.8 GiB` VRAM; training (LoRA SFT/DPO with `fp16` + gradient checkpointing) must stay `< 3.5 GiB` VRAM.
- **Strict Chronological Splits (`AGENTS.md` Rule #5)**: `70%` train / `15%` val / `15%` test strictly by `open_time_ms` per symbol & interval. Zero cross-boundary leakage in indicators, liquidation pools, LightGBM fitting, or triple-barrier labeling.
- **Decoupled Packages**: `backend/` imports inference/feature/alpha helpers from `ml/`, never training scripts at request time.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **Approach A (Selected)** | **Hybrid LightGBM Alpha + Fast FP16 Qwen3-0.6B LoRA + Live Futures Derivatives + Leveraged SFT/DPO & PerpBacktest** | Adds `lightgbm` + `scikit-learn` and one small `.txt` booster artifact (~2 MB), but delivers vastly better directional calibration on 26 numeric features while keeping `Qwen3-0.6B` in full decision control at max `tok/s`. | **Selected by user** |
| **Approach B** | Pure Qwen3-0.6B LoRA + Futures Derivatives + FP16 Speedups (no LightGBM) | One fewer artifact to train, but a 0.6B LLM struggles to calibrate 20+ continuous features into reliable long/short win probabilities. | Rejected |
| **Approach C** | LightGBM directly executes trades + async LLM narrator | Lowest latency (~5 ms), but removes the fine-tuned LLM from making trading decisions. | Rejected |

---

## 5. Architecture & Detailed Design

### 5.1 Subsystem 1: Fast FP16 Qwen3-0.6B Inference (`ml/models/qwen3.py`, `ml/models/base.py`)

1. **Auto Precision Selection (`_resolve_inference_dtype`)**:
   - When `dtype is None` and CUDA is available: inspect `torch.cuda.get_device_capability()`.
   - If `cc_major >= 8`: use `torch.bfloat16`.
   - If `cc_major < 8` (e.g., GTX 1650 SUPER Turing `7.5`): use `torch.float16` to engage native FP16 Tensor Cores.
   - Use `-1e4` (not `torch.finfo(dtype).min`) for masked attention positions in `StaticCache` prefill and CUDA Graph decode masks to avoid FP16 softmax underflow/NaN.
2. **Static System-Prompt KV Prefix Cache**:
   - Maintain a cached prefix state per `(enable_thinking, system_prompt_hash)`:
     - Split the formatted prompt at the dynamic marker `"STATE:"` (when present) so `prefix_ids` covers `<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:`.
     - On first call for a given prefix, run a one-time prefill over `prefix_ids` and snapshot the resulting `StaticCache` key/value tensors `[:, :, :prefix_len, :].clone()` on GPU (~3 MB for ~150 tokens on Qwen3-0.6B).
     - On subsequent calls sharing `prefix_ids`, copy the cached slices directly into `self._cg_cache` slots `0..prefix_len-1` and run prefill **only** over `suffix_ids = input_ids[:, prefix_len:]` with `cache_position = arange(prefix_len, plen)` and `position_ids = arange(prefix_len, plen)`.
     - Must fall back seamlessly to full prefill if a prompt does not share the prefix or if `StaticCache` internals differ.
3. **O(1) Token Piece Lookup Table**:
   - At `load()`, build a `dict[int, str]` (or list indexed by token ID up to `vocab_size`) caching `tokenizer.decode([tid], skip_special_tokens=False)` — or lazily cache decoded token IDs in `self._piece_cache: dict[int, str]` so after the first 2–3 calls, every token lookup inside `_generate_cuda_graph` is a single dict hit instead of invoking the Rust/Python tokenizer 80 times per decision.
4. **Tighter Budgets & Speed Telemetry**:
   - Update `Qwen3TradingModel.__init__` defaults: `default_max_new_tokens=64`, `thinking_max_new_tokens=96`, `thinking_budget_tokens=32`.
   - Add `tokens_per_sec: float = 0.0` field to `ModelOutput` in `ml/models/base.py`, populated as `round(tokens_generated / max(latency_ms / 1000.0, 1e-6), 1)`.
   - Expose `dtype` and `prefix_cache_hits` in `get_runtime_info()`.

### 5.2 Subsystem 2: Futures Data Downloader & Causal Derivatives Engine

#### A. Historical Downloader (`ml/data/fetch_futures_data.py`)
- Downloads strictly unauthenticated public Binance USDT-M Futures data for `--symbols BTCUSDT ETHUSDT SOLUSDT BNBUSDT`, `--intervals 1m 5m`, `--days 90`, saving aligned Parquet files to `data/futures/{SYMBOL}_{TF}.parquet`.
- Sources (all public, no API keys):
  1. **Futures Klines**: `https://data.binance.vision/data/futures/um/monthly/klines/{SYM}/{TF}/{SYM}-{TF}-{YYYY}-{MM}.zip` (and `daily/klines/...` for the current incomplete month, plus `https://fapi.binance.com/fapi/v1/klines` for today's remaining bars).
  2. **Premium Index Klines**: `data.binance.vision/data/futures/um/{monthly|daily}/premiumIndexKlines/{SYM}/{TF}/...` (plus `fapi/v1/premiumIndexKlines` catch-up) → column `premium_close`.
  3. **Funding Rate**: `data.binance.vision/data/futures/um/monthly/fundingRate/{SYM}/...` (plus `fapi/v1/fundingRate` catch-up) → column `funding_rate` merged with `pd.merge_asof(..., direction="backward")`.
  4. **5m Futures Metrics**: `data.binance.vision/data/futures/um/daily/metrics/{SYM}/{SYM}-metrics-{YYYY}-{MM}-{DD}.zip` (~11 KB/day) → columns `open_interest_usdt` (`sum_open_interest_value`), `top_acc_ls_ratio` (`count_toptrader_long_short_ratio`), `top_pos_ls_ratio` (`sum_toptrader_long_short_ratio`), `global_ls_ratio` (`count_long_short_ratio`), `taker_ls_ratio` (`sum_taker_long_short_vol_ratio`), merged strictly causally via `pd.merge_asof(..., direction="backward")` with `create_time_ms <= open_time_ms`.
  5. **Historical Order Book Depth (`bookDepth`)**: `data.binance.vision/data/futures/um/daily/bookDepth/{SYM}/{SYM}-bookDepth-{YYYY}-{MM}-{DD}.zip` (~430 KB/day, verified 200 OK) → aggregates `±1%` and `±2%` bid vs. ask notional into `depth_imb_1pct` and `depth_imb_2pct` in `[-1, +1]`, merged strictly causally via `pd.merge_asof(..., direction="backward")` with `timestamp_ms <= open_time_ms`.
  6. **Optional Realized Liquidations / External CSV Import (`--external-derivatives`)**: Binance discontinued public historical `liquidationSnapshot` archives (`404`), so historical realized liquidations are ingested cleanly whenever provided via `--external-derivatives` (e.g., free Coinalyze export, CoinGlass CSV, or our own accumulated local `data/futures/liquidations_live.parquet` recorded by `!forceOrder@arr`) and merged via backward `merge_asof` (`realized_liq_long_usd`, `realized_liq_short_usd`, `realized_liq_bias`).
- Graceful resilience: skips missing daily zips with a warning (e.g., today's unarchived UTC day) and falls back to public REST catch-up, then forward-fills strictly backward-looking gaps (never back-fills from the future!).

#### B. Causal Derivatives & Liquidation Cluster Engine (`ml/features/derivatives.py`)
Computes strictly causal series on any OHLCV+Futures DataFrame (and supports pure-OHLCV fallback with neutral `0.0`/`1.0` defaults when Futures columns are absent):
- **Orderflow / CVD**:
  - `taker_buy_ratio = clip(taker_buy_base_vol / max(volume, 1e-12), 0, 1)` (defaults to `0.5` if missing)
  - `bar_delta = (2 * taker_buy_ratio - 1) * volume`
  - `cvd_3bar_z`: 3-bar rolling sum of `bar_delta` standardized by causal 48-bar rolling std (clipped `[-5, 5]`)
  - `cvd_12bar_z`: 12-bar rolling sum of `bar_delta` standardized by causal 48-bar rolling std (clipped `[-5, 5]`)
- **Positioning & Order Book Depth**:
  - `oi_chg_5m_pct`, `oi_chg_15m_pct`, `oi_chg_1h_pct` (computed over exact bar-count equivalents of 5m, 15m, 60m for the timeframe, clipped `[-10, 10]`)
  - `funding_bps = funding_rate * 10_000.0` (clipped `[-50, 50]`), plus `funding_chg_bps` (delta vs 8h prior)
  - `basis_bps = premium_close * 10_000.0` (clipped `[-100, 100]`)
  - `global_ls_log = log(clip(global_ls_ratio, 0.1, 10.0))` (retail crowd positioning — contrarian signal)
  - `top_acc_ls_log = log(clip(top_acc_ls_ratio, 0.1, 10.0))` (top trader account ratio)
  - `top_pos_ls_log = log(clip(top_pos_ls_ratio, 0.1, 10.0))` (top trader position/whale ratio)
  - `whale_retail_div = top_pos_ls_log - global_ls_log` (positive = whales net longer than retail; negative = retail crowded long while whales hedge/short)
  - `taker_ls_log = log(clip(taker_ls_ratio, 0.1, 10.0))`
  - `depth_imb_1pct`, `depth_imb_2pct` in `[-1, +1]` (Futures orderbook bid vs. ask notional imbalance within `±1%` and `±2%` of mid price)
- **Causal Estimated Liquidation Clusters (`compute_causal_liquidation_clusters`)**:
  - Tracks active synthetic liquidation pools causally over a rolling window (e.g. last 120 bars) using OI increases (`max(0, delta_oi)` or relative volume spikes when OI is unavailable):
    - On each bar `t` where new positioning enters (weighted by `oi_increase_weight` or `vol_rel_20`), split estimated new long/short entry mass using `taker_buy_ratio` and project liquidation prices for standard leverage tiers `[(10, 0.20), (25, 0.35), (50, 0.30), (100, 0.15)]` with `mmr=0.004`:
      - Long liq levels below `close[t]`: `close[t] * (1 - 1/L + 0.004)`
      - Short liq levels above `close[t]`: `close[t] * (1 + 1/L - 0.004)`
    - On each bar `t`, any previously accumulated long pool at price `>= low[t]` or short pool at price `<= high[t]` is swept (removed), and surviving pools decay exponentially (`decay=0.985` per bar).
    - Outputs three compact causal features per bar:
      - `liq_above_pct`: distance `%` from `close[t]` to the heaviest surviving short-liquidation bucket within `+0.1%..+5.0%` above (default `5.0` if none).
      - `liq_below_pct`: distance `%` from `close[t]` to the heaviest surviving long-liquidation bucket within `-0.1%..-5.0%` below (default `5.0` if none).
      - `liq_skew`: `(above_mass_near - below_mass_near) / (above_mass_near + below_mass_near + 1e-9)` in `[-1.0, +1.0]` within `±2.5%` of current price. Positive = heavier short-liquidation magnet above; negative = heavier long-liquidation flush below.
- **Higher-Timeframe Trend & Regime**:
  - `htf_span`: `15 * 21 = 315` bars on `1m` (capped to available rolling history), `3 * 21 = 63` bars on `5m`, `21` bars on `15m+` (using causal EMA of `close`).
  - `htf_ema_dist_pct = (close - htf_ema) / htf_ema * 100.0`.
  - `htf_trend`: `+1` if `htf_ema_dist_pct > 0.10` and `ema_9_dist_pct > 0`, `-1` if `htf_ema_dist_pct < -0.10` and `ema_9_dist_pct < 0`, else `0`.

#### C. Live Public Futures Context Service (`backend/app/market/futures_context.py`)
- Attached to `AppRuntime` (`futures_context: FuturesContextProvider | None`) and started/stopped cleanly in `backend/app/main.py` lifespan (disabled automatically when `start_market_stream=False` in unit tests).
- Strictly public read-only market data (zero API keys), maintaining **100% live-vs-offline feature parity** (no live-only features injected into LightGBM or LLM prompts):
  - Background REST poller (every 30s for `premiumIndex`, every 60s for 5m `openInterestHist` & ratios, with polite spacing across watched symbols):
    - `GET https://fapi.binance.com/fapi/v1/premiumIndex?symbol=...` → `markPrice`, `indexPrice`, `lastFundingRate` → `funding_bps`, `basis_bps`.
    - `GET https://fapi.binance.com/futures/data/openInterestHist?symbol=...&period=5m&limit=125` → caches the full rolling 125-bar 5m OI time series (`timestamp_ms`, `open_interest_usdt`) per symbol so live `AgentRunner` aligns `open_interest_usdt` onto live candles via causal `merge_asof(..., direction="backward")` and computes **identical `delta_oi`-weighted liquidation clusters** + `oi_chg_5m_pct`, `oi_chg_15m_pct`, `oi_chg_1h_pct`.
    - `GET https://fapi.binance.com/futures/data/topLongShortPositionRatio?symbol=...&period=5m&limit=2` → `top_pos_ls_ratio`.
    - `GET https://fapi.binance.com/futures/data/topLongShortAccountRatio?symbol=...&period=5m&limit=2` → `top_acc_ls_ratio`.
    - `GET https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol=...&period=5m&limit=2` → `global_ls_ratio`.
    - `GET https://fapi.binance.com/futures/data/takerlongshortRatio?symbol=...&period=5m&limit=2` → `taker_ls_ratio`.
    - `GET https://fapi.binance.com/fapi/v1/depth?symbol=...&limit=100` (every 30s) → computes `depth_imb_1pct` and `depth_imb_2pct` matching `bookDepth` 1:1.
  - Background public read-only WS recorder (`wss://fstream.binance.com/ws/!forceOrder@arr`): buffers realized liquidation events for watched symbols and periodically appends them to `data/futures/liquidations_live.parquet` so future retraining runs have real historical liquidation cascades (excluded from the initial LightGBM/LLM feature vector until sufficient historical liquidation data is accumulated, guaranteeing zero live-vs-offline skew).
- Exposes `get_snapshot(symbol: str) -> dict[str, float]` and `get_oi_history(symbol: str) -> list[tuple[int, float]]` (returning empty/neutral defaults if offline).
- **Historical Replay Isolation**: In `AgentRunner._run_once_locked`, when `runtime.market_mode == "replay"`, live `futures_context` is **never** queried (preventing present-day data from leaking onto historical bars). Replay computes candle-derived causal features (`cvd_z`, volume-weighted liquidation clusters, `htf`) directly from the replayed bars, using neutral defaults for absent OI/funding columns.

### 5.3 Subsystem 3: LightGBM Multi-Class Alpha Signal Model (`ml/alpha/`)

- **Files**:
  - `ml/alpha/__init__.py`
  - `ml/alpha/features.py` — defines `ALPHA_FEATURE_COLUMNS` (exact ordered tuple of **33** strictly parity-verified causal numeric features — every single feature is present identically in both offline `data/futures/` and live `FuturesContextProvider`):
    - Indicators (12): `ret_1`, `ret_3`, `ret_12`, `ret_48`, `ema_9_dist_pct`, `ema_21_dist_pct`, `ema_50_dist_pct`, `rsi_14`, `macd_hist`, `atr_14_pct`, `bb_pos`, `vol_zscore_20`
    - Orderflow (3): `taker_buy_ratio`, `cvd_3bar_z`, `cvd_12bar_z`
    - Positioning & Depth (13): `oi_chg_5m_pct`, `oi_chg_15m_pct`, `oi_chg_1h_pct`, `funding_bps`, `funding_chg_bps`, `basis_bps`, `global_ls_log`, `top_acc_ls_log`, `top_pos_ls_log`, `whale_retail_div`, `taker_ls_log`, `depth_imb_1pct`, `depth_imb_2pct`
    - Liquidation Map, HTF & Timeframe (5): `liq_above_pct`, `liq_below_pct`, `liq_skew`, `htf_ema_dist_pct`, `tf_min` (zero extra LLM token cost because LightGBM compresses all 33 features into 3 calibrated numbers: `p_long`, `p_short`, `edge_bps`).
  - `extract_alpha_feature_frame(df, timeframe)` and `extract_live_alpha_row(candles, timeframe, oi_history=None, live_deriv=None)` share the exact same indicator + derivatives computation code path.
  - `ml/alpha/lgbm_signal.py` — triple-barrier perpetual labeler, expanding-window chronological OOF generator, `train_alpha_model()`, and `AlphaSignalPredictor` (`load()`, `predict_row()`, `predict_df()`).
- **Labeling (`compute_perp_alpha_labels`)**:
  - Strictly within each chronological split (last `horizon_bars` excluded).
  - Parameters (timeframe-aware):
    - `1m`: `horizon_bars=15`, `min_tp_pct=0.0028` (`0.28%`, i.e. `+7%` ROE at 25x), `min_sl_pct=0.0020` (`0.20%`), `atr_tp_mult=1.5`, `atr_sl_mult=1.1`, `rt_cost=0.0012` (`2 * (0.04% + 2bps)`).
    - `5m`: `horizon_bars=12`, `min_tp_pct=0.0040`, `min_sl_pct=0.0028`, `atr_tp_mult=1.3`, `atr_sl_mult=1.0`, `rt_cost=0.0012`.
  - Label at bar `t`:
    - `1 (LONG)`: upward target `c0 * (1 + up_thresh)` hit strictly before downward stop `c0 * (1 - dn_thresh)` within `[t+1, t+horizon]`.
    - `2 (SHORT)`: downward target `c0 * (1 - up_thresh)` hit strictly before upward stop `c0 * (1 + dn_thresh)` within `[t+1, t+horizon]`.
    - `0 (FLAT)`: neither hits cleanly, both hit on same bar (ambiguous), or terminal return fails to clear threshold.
  - Note: Symmetric up/down thresholds prevent artificial long bias!
- **Leakage-Free Training & OOF Generation**:
  - Split each symbol/timeframe DataFrame chronologically `70/15/15` (`train` / `val` / `test`).
  - Combine train splits across symbols (adding `symbol_id` and `tf_min` numeric features or keeping symbol-invariant normalized features — **Builder Call: strictly symbol-invariant normalized features + `tf_min` so the model generalizes across all pairs!**).
  - Generate **chronological expanding-window OOF predictions** inside the 70% train slice using 4 contiguous time blocks (block 1 warms up initial model → predicts block 2; blocks 1..2 → predict block 3; blocks 1..3 → predict block 4; block 1 rows dropped from LLM SFT dataset so every single SFT training row uses true out-of-sample probabilities!).
  - Fit final `LGBMClassifier(objective="multiclass", num_class=3, class_weight="balanced", n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=80, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0)` on full 70% train with early stopping on 15% val.
  - Persist `artifacts/alpha/lgbm_perp_v1/model.txt` + `metadata.json` (feature names, val/test multi-class log-loss, directional precision at `p >= 0.45`, confusion matrix, expected-edge scale).
- **Output Signal Dict** (`alpha_signal`):
  - `p_long`: `round(prob[1], 2)`
  - `p_short`: `round(prob[2], 2)`
  - `p_flat`: `round(prob[0], 2)`
  - `edge_bps`: `round((prob[1] - prob[2]) * expected_move_bps, 1)` (signed expected directional edge in bps; positive = long edge, negative = short edge).
  - Inference latency: `< 1 ms` on CPU via LightGBM `Booster.predict()`.

### 5.4 Subsystem 4: Compact Leveraged State, Dataset Builder, SFT/DPO & `PerpBacktestEngine`

#### A. Compact Leveraged State Contract (`ml/features/state_builder.py`)
- **Verified Token Budget (`<= 440` real Qwen3 tokens total for system + user prompt)**:
  - Measured against `Qwen/Qwen3-0.6B`'s real tokenizer, keeping verbose legacy keys + `recent_candles` + new derivatives/alpha fields would exceed ~800 tokens and truncate completions at `max_length=640`.
  - Therefore, introduce a dedicated **compact leveraged perp state builder** `build_perp_trading_state(...)` (and `compact=True` option on `build_trading_state`, leaving default `build_trading_state()` 100% backward-compatible for all existing spot tests in `test_indicators.py`!).
  - **Compact Perp State Schema** (~220–260 real Qwen3 tokens — drops redundant `recent_candles`, uses concise keys including whale-vs-retail divergence `wrd` and `±1%` book depth imbalance `db1`):
    ```json
    {"sym":"BTCUSDT","tf":"5m","px":94250.5,"r":{"1":0.08,"3":0.21,"12":-0.15},"ind":{"e9":0.11,"e21":0.24,"rsi":61.2,"atr":0.18,"bb":0.78,"vz":1.1},"d":{"oi5":0.35,"oi15":0.82,"fnd":1.0,"bas":2.4,"cvd":1.4,"wrd":0.22,"db1":0.18,"la":0.85,"lb":1.90,"ls":0.42,"htf":1},"a":{"pl":0.61,"ps":0.16,"eb":14.5},"p":{"side":"FLAT","c":1.0,"m":0.0,"roe":0.0,"pk":0.0,"lev":25,"ld":3.6,"b":0,"la":"HOLD"},"rk":{"m":1,"pr":"BALANCED","lv":25}}
    ```
  - **Compact `PERP_SYSTEM_PROMPT`** (~125 real Qwen3 tokens):
    `"USDT-M perp scalper (Long+Short,5-100x). Reply ONLY 1 JSON: {\"action\":\"OPEN_LONG\"|\"OPEN_SHORT\"|\"CLOSE\"|\"HOLD\",\"size_pct\":0.05..0.5,\"leverage\":5..100,\"tp_pct\":0.1..5.0,\"sl_pct\":0.1..2.0,\"confidence\":0..1,\"reason\":\"<=12w\"}. Omit leverage/tp_pct/sl_pct on HOLD/CLOSE (size_pct=0 on HOLD). If p.side!=FLAT never repeat same-side open; CLOSE to lock roe/pk fade or cut loss, else HOLD. Never CLOSE if FLAT. If rk.m=1 risk slider sets lev/tp/sl. If thinking: <=24w (bias->flow/liq->act)."`
  - **Total Prompt Budget**: `~125` (system) + `~240` (state) + `~25` (ChatML wrapper) = **`~390` real Qwen3 tokens** (`< 440` hard ceiling), leaving `~250` tokens of headroom inside `max_length=640` for both SFT and DPO on 4 GiB VRAM, while **cutting dynamic prefill tokens nearly in half** once the system-prompt prefix KV cache is warm!
  - `SYSTEM_PROMPT` aliases `PERP_SYSTEM_PROMPT`; `SPOT_SYSTEM_PROMPT` remains unchanged for legacy spot workflows.

#### B. Leveraged SFT + Contrastive DPO Dataset Builder (`ml/data/build_perp_dataset.py`)
- Runs a deterministic sequential isolated-margin perpetual oracle over each chronological split (`train` / `val` / `test`) using `data/futures/{SYMBOL}_{TF}.parquet` + OOF/val/test LightGBM probabilities:
  - **When `FLAT`**:
    - `OPEN_LONG` when forward triple-barrier hits LONG TP first AND causal confirmation aligns (never leaks future info into the reason string — reasons cite ONLY present `alpha`, `derivatives`, and `indicators`!).
    - `OPEN_SHORT` when forward triple-barrier hits SHORT TP first.
    - `HOLD` when chop / weak edge / ambiguous barrier.
    - Sets sensible `size_pct` (`0.15..0.35` scaled by conviction/alpha), `leverage` (from simulated risk profile `5/15/25/50/100` when `risk.managed=true`, or volatility-scaled `5..50` when `risk.managed=false`), and safe `tp_pct` / `sl_pct` (strictly inside 75% of liquidation distance).
  - **When `LONG` or `SHORT` (never pyramids same side!)**:
    - `CLOSE` (Profit-Take): when `unrealized_roe_pct >= tp_roe_target` (e.g., `+8%..+15%` ROE) OR `peak_roe_pct >= 10%` and ROE has pulled back `>= 35%` from `peak_roe_pct` AND forward return weakens.
    - `CLOSE` (Early Cut / Reversal): when `unrealized_roe_pct < -4%` and forward barrier moves further against the position (prevents liquidation!).
    - `HOLD`: when position is healthy and forward return continues favorably without hitting SL/liq.
  - **Strict 4-Class Balancing**:
    - Balances `train.jsonl` and `val.jsonl` across `{OPEN_LONG, OPEN_SHORT, CLOSE, HOLD}` (target ~25% each, with `CLOSE` split between TP locks and loss cuts; mix `risk.managed=true` 60% and `risk.managed=false` 40%).
  - **Mixed Fast + Concise Reasoning Formatting**:
    - 60% of rows formatted with `enable_thinking=false` (direct slim JSON for sub-500ms live speed).
    - 40% of rows formatted with `enable_thinking=true` and an ultra-concise `15–28` token `<think>` block (`<think>HTF +1, p_long 0.62, CVD +1.4, short liq +0.8% -> scalp long 25x.</think>\n\n{JSON}`).
    - Also emits a companion **`perp_dpo_bootstrap` preference dataset** (`dpo_train.jsonl` / `dpo_val.jsonl`) with hard-negative rejected outputs specifically targeting the observed failure modes:
      1. Repeating `OPEN_LONG` while already `LONG` (rejected) vs `CLOSE` or `HOLD` (chosen).
      2. Opening `OPEN_LONG` on a clear bearish/short setup (rejected) vs `OPEN_SHORT` (chosen).
      3. `HOLD`ing a winning position as `peak_roe` fades into a reversal (rejected) vs `CLOSE` to lock profit (chosen).
      4. Opening a position in flat chop (rejected) vs `HOLD` (chosen).
- Existing `ml/data/build_sft_dataset.py` stays intact so legacy spot tests remain green.

#### C. Leveraged Offline Backtester (`ml/eval/perp_backtest.py`)
- Standalone `PerpBacktestEngine` in `ml/` mirroring `backend/app/engine/simulator.py` exactly:
  - Isolated margin, Long + Short, `0.04%` taker fee, `2 bps` slippage, `0.4%` MMR, bar-wick `LIQUIDATION > STOP_LOSS > TAKE_PROFIT` trigger priority, `peak_roe_pct` tracking, no-pyramiding guardrail parity, Risk Control ON/OFF config.
- `evaluate_perp_checkpoint(...)` runs on the held-out 15% chronological test slice comparing:
  1. Fine-tuned Leveraged LoRA (`checkpoint_name`)
  2. LightGBM Alpha Rule Baseline (`lgbm_alpha_baseline`, trades purely on `p_long`/`p_short` thresholds + TP/SL)
  3. Untrained Base Model (`Qwen/Qwen3-0.6B`, optional `--skip-base-model`)
  4. Buy & Hold (1x)
- Outputs JSON report compatible with `ModelModal` (`summary` + `strategies`) plus perp-specific stats (`long_trades`, `short_trades`, `close_trades`, `liquidations`, `avg_tokens_per_sec`, `action_counts: {OPEN_LONG, OPEN_SHORT, CLOSE, HOLD}`).

#### D. Leveraged Sim-Log Retraining (`ml/data/export_sim_logs.py` & `ml/training/retrain_from_logs.py`)
- Upgrade `export_sim_logs.py`:
  - Add `ExportConfig.trading_mode: Literal["auto", "perp", "spot"] = "auto"`.
  - When `"perp"` (or `"auto"` detects perp actions/portfolio `side`), score all 4 legal actions (`OPEN_LONG`, `OPEN_SHORT`, `CLOSE`, `HOLD`) using leveraged ROE, liquidation penalty (`-1.0`), same-side pyramid penalty (`-0.5`), and peak-ROE give-back reward for timely `CLOSE`.
  - Emit slim perp JSON completions and DPO pairs; preserve legacy `"spot"` behavior for all existing spot tests.
- Upgrade `retrain_from_logs.py` & `RetrainRequest` (`backend/app/schemas/trading.py`):
  - Change default `eval_timeframe` from `"15m"` → `"5m"` in both `RetrainRequest` and `retrain_from_logs.py` so UI-triggered retrains match the downloaded `data/futures/{SYMBOL}_5m.parquet` files directly.
  - Auto-detect perp replay dataset (`data/datasets/perp_sft_v1/`) and futures Parquet (`data/futures/{SYMBOL}_{TF}.parquet`, falling back to `data/futures/{SYMBOL}_5m.parquet` if a perp run requests an unavailable timeframe) and evaluate via `PerpBacktestEngine` (preserving legacy spot fallback to `sft_v1` / `SpotBacktestEngine` only when running spot mode or when `data/futures/` is absent).
- Update `train_sft.py` & `train_dpo.py`:
  - Support per-row `enable_thinking` flag in JSONL rows so mixed-mode (60% direct JSON + 40% concise `<think>`) training formats each row's ChatML prompt identically to live `Qwen3TradingModel._format_prompt(..., enable_thinking=row_flag)`.

### 5.5 Subsystem 5: Backend Wiring (`backend/app/engine/runner.py`, `backend/app/runtime.py`, `backend/app/main.py`)

- `AppRuntime`:
  - Holds `futures_context: FuturesContextProvider | None` (created in `create_app` lifespan when `start_market_stream=True`).
  - Holds lazy `alpha_predictor: AlphaSignalPredictor | None` loaded once from `settings.alpha_model_dir` (`artifacts/alpha/lgbm_perp_v1`) if present.
- `AgentRunner`:
  - Tracks `_peak_roe_pct: dict[int, float]` per run (updated on every tick while in a position, reset to `0.0` when flat or when position flips/closes).
  - Computes causal derivatives features from the rolling candles + live `futures_context.get_snapshot(symbol)`.
  - Calls `alpha_predictor.predict_live(...)` (`< 1 ms`) to attach `alpha` probabilities to `build_trading_state()`.
  - Enforces **no same-side pyramiding** in `guardrails.py` when `allow_pyramiding=False` (default `False` for AI scalping; manual UI orders remain free to add to positions): if AI emits `OPEN_LONG` while already `LONG` (or `OPEN_SHORT` while already `SHORT`), convert to `HOLD` with `reject_reason="already_in_position"` so it can never stack longs infinitely even if a weaker/base model is activated!
  - Logs `tok/s` (`output.tokens_per_sec`) alongside `latency_ms` on every tick.

---

## 6. Verification & Acceptance Criteria

1. **Unit & Integration Tests**:
   - `ml/tests/`: Tests for FP16 auto-selection + KV prefix cache exact equivalence + O(1) piece cache + `tokens_per_sec`; Futures data merger zero-leakage (`create_time_ms <= open_time_ms`); causal derivatives & liquidation clusters (truncating future bars yields identical output at bar `t`); LightGBM OOF leak-free pipeline & `< 5 ms` prediction; `build_perp_dataset.py` 4-class balance & mixed thinking modes; `PerpBacktestEngine` Long/Short/SL/TP/Liq parity; perp `export_sim_logs.py` scoring; all existing 30 ML tests remain green.
   - `backend/tests/`: Tests for `FuturesContextProvider` parsing & fallback, `AgentRunner` passing `derivatives` + `alpha` + `peak_roe_pct`, no-pyramiding guardrail blocking same-side AI adds while allowing `CLOSE`/flips/manual adds; all existing 37 backend tests remain green.
2. **Real Hardware Speed Benchmark (GTX 1650 SUPER)**:
   - Measure `Qwen/Qwen3-0.6B` before/after: verify `fp16` Tensor Core + KV Prefix Cache + CUDA Graph runs with `valid_json == 100%`, zero NaNs, and significantly higher `tok/s` (`< 500 ms` no-think, `< 900 ms` with 32-token `<think>`).
3. **End-to-End Real Training & Evaluation**:
   - Download 90d `1m` & `5m` Futures datasets (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `BNBUSDT`).
   - Train & verify `artifacts/alpha/lgbm_perp_v1` (positive out-of-sample directional skill on held-out test slice).
   - Build `data/datasets/perp_sft_v1` + train `qwen3-0.6b-perp-sft-v1` + DPO `qwen3-0.6b-perp-dpo-v1`.
   - Evaluate on held-out chronological test slice via `PerpBacktestEngine`: verify **all 4 actions active** (`OPEN_LONG`, `OPEN_SHORT`, `CLOSE`, `HOLD`), `valid_json_rate_pct >= 98%`, zero runaway long-pyramiding, and positive profit factor / competitive Sharpe vs baselines.
   - Register and activate the best leveraged checkpoint in SQLite `model_versions` and verify live end-to-end ticks in the running app.

---

## 7. Decisions Left to the Builder

- Exact LightGBM hyperparameter tweaks (e.g., `max_depth`, `min_child_samples`, probability calibration smoothing) if initial validation log-loss or class recall benefits from minor tuning.
- Exact SFT/DPO batch sizes, gradient accumulation, and epoch/step counts within the 4 GiB VRAM ceiling so training completes reliably in a reasonable timeframe (~10–25 min total on GTX 1650 SUPER).
- Exact HTTP concurrency/batching in `fetch_futures_data.py` while respecting Binance Vision and `fapi` public rate limits.
