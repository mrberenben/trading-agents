# Hybrid Perpetual Alpha + Fast FP16 Qwen3-0.6B Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and train a fast, analytical, profitable leveraged USDT-M perpetual scalping pipeline on `Qwen/Qwen3-0.6B` (GTX 1650 SUPER `CC 7.5`) combining native FP16 Tensor Core + KV Prefix Cache inference speedups, 33 parity-verified Binance Futures derivatives/depth/liquidation-map features, a `<1 ms` walk-forward OOF LightGBM alpha model, a 4-class leveraged SFT/DPO + `PerpBacktestEngine` suite, and live backend integration.

**Architecture:** `ml/` owns inference speedups (`Qwen3TradingModel`), public Binance Vision Futures data ingestion (`fetch_futures_data.py`), strictly causal derivatives + liquidation-cluster features (`derivatives.py`), the LightGBM 3-class alpha model (`ml/alpha/`), compact perp state serialization (`state_builder.py`), the leveraged SFT/DPO dataset & training pipeline (`build_perp_dataset.py`, `export_sim_logs.py`, `train_sft.py`, `train_dpo.py`, `retrain_from_logs.py`), and `PerpBacktestEngine` (`perp_backtest.py`). `backend/` adds a read-only public Binance Futures context poller + `!forceOrder@arr` local recorder (`futures_context.py`), loads `AlphaSignalPredictor` lazily in `AppRuntime`, tracks `peak_roe_pct` and blocks same-side AI pyramiding in `AgentRunner` / `guardrails.py`, and wires `eval_timeframe="5m"` for perp UI retrains.

**Tech Stack:** Python 3.12 (`d:\dev\trading-agent\.venv`), PyTorch (CUDA `fp16`/`bf16`), HuggingFace `transformers` (`use_kernels=False`), `peft`, `trl`, `lightgbm`, `scikit-learn`, `pandas`/`numpy`/`pyarrow`, `httpx`, `websockets`, FastAPI, SQLAlchemy 2 + SQLite.

**Spec:** [2026-12-22-hybrid-perp-alpha-fast-qwen3-design.md](file:///d:/dev/trading-agent/docs/superpowers/specs/2026-12-22-hybrid-perp-alpha-fast-qwen3-design.md)

## Global Constraints

- **Simulation Only (`AGENTS.md` Rule #1):** Strictly unauthenticated public market-data endpoints only (`https://data.binance.vision/data/futures/um/...`, `https://fapi.binance.com/fapi/v1/*`, `https://fapi.binance.com/futures/data/*`, `wss://fstream.binance.com/ws/!forceOrder@arr`, existing Spot public feeds). Zero API keys or trading endpoints.
- **Windows 11 + CUDA Native (`AGENTS.md` Rule #4):** No `vllm`, `flash-attn`, `triton`. Always pass `use_kernels=False` on `AutoModelForCausalLM.from_pretrained()`. Use PowerShell 5.1 syntax (`;` + `$LASTEXITCODE`, no `&&`/`||`).
- **4 GiB VRAM Ceiling (GTX 1650 SUPER `CC 7.5`):** Inference `< 1.8 GiB` VRAM using native `torch.float16` on `CC < 8.0`; SFT/DPO training `< 3.5 GiB` VRAM with `fp16` + gradient checkpointing + `max_length=640`.
- **Prompt Token Ceiling:** Compact perp prompt (`PERP_SYSTEM_PROMPT` + `build_perp_trading_state()`) MUST be `<= 440` real `Qwen/Qwen3-0.6B` tokens so prompt + completion never truncates at `max_length=640`.
- **Zero Data Leakage (`AGENTS.md` Rule #5):** Strictly causal indicators/derivatives/liquidation clusters; `merge_asof(..., direction="backward")` with `source_ts <= open_time_ms`; strictly chronological `70/15/15` splits; LightGBM uses chronological expanding-window OOF predictions inside the 70% train split for SFT data; live `futures_context` is never queried during Historical Replay mode.
- **Backward Compatibility:** All existing 30 ML tests and 37 backend tests must remain green; `build_trading_state()` default output and `SPOT_SYSTEM_PROMPT` remain unchanged for legacy callers.
- **Decoupled Packages:** `backend/` imports inference/feature/alpha helpers from `ml/`, never training scripts at request time.

## Review Focus

1. **FP16 Softmax Overflow / NaN Logits on Turing:** Static attention mask fill using `-65504` (`finfo(float16).min`) can overflow/NaN inside scaled dot-product attention on `sm_75`; pinned to `-1e4` and verified by unit test in Task 1.
2. **Prefix KV Cache Divergence on Dynamic Prompts or `enable_thinking` Flip:** Switching `enable_thinking` or passing a custom system prompt must never reuse a stale prefix KV cache from another prompt; keyed by `(prefix_tuple)` and verified for exact token-for-token parity against uncached prefill in Task 1.
3. **Cross-Boundary / Future Timestamp Leakage in `merge_asof` & Liquidation Pools:** A 5m metric or `bookDepth` snapshot stamped *after* `open_time_ms` or future candle sweeps leaking backward into liquidation pools would silently invalidate backtests; pinned by strict truncation-invariance tests in Task 2 and Task 3.
4. **In-Sample LightGBM Overconfidence Leaking into SFT:** If full-train LightGBM predictions were fed into SFT training rows, the LLM would over-rely on inflated probabilities; verified in Task 4 that block-0 warmup rows are excluded and every OOF row is scored strictly by a booster trained on earlier timestamps only.
5. **Live Futures Context Leaking into Historical Replay or Breaking Offline/Test Runs:** When `market_mode == "replay"` or when `fapi.binance.com` times out, `AgentRunner` must never attach present-day live OI/funding onto historical candles and must fall back cleanly to neutral defaults; verified by backend tests in Task 8.

---

## File Structure

- **Modify:** `ml/pyproject.toml` (add `lightgbm`, `scikit-learn`, `ml.alpha` package)
- **Modify:** `ml/models/base.py` (add `tokens_per_sec` to `ModelOutput`)
- **Modify:** `ml/models/qwen3.py` (auto FP16 on `CC < 8.0`, `-1e4` mask fill, Static System-Prompt KV Prefix Cache, O(1) piece cache, tighter `64`/`96`/`32` defaults)
- **Create:** `ml/data/fetch_futures_data.py` (Binance Vision Futures `klines`, `premiumIndexKlines`, `fundingRate`, 5m `metrics`, `bookDepth`, `fapi` catch-up, optional `--external-derivatives`)
- **Create:** `ml/features/derivatives.py` (strictly causal CVD, OI changes, funding/basis, Global/Top-Acc/Top-Pos/Whale-Retail divergence, `bookDepth` imbalances, causal multi-tier liquidation-map clusters, HTF trend)
- **Create:** `ml/alpha/__init__.py`, `ml/alpha/features.py`, `ml/alpha/lgbm_signal.py` (33-feature parity vector, symmetric perp triple-barrier labeler, 4-block chronological expanding OOF trainer, `<1 ms` `AlphaSignalPredictor`)
- **Modify:** `ml/features/state_builder.py` (add `PERP_SYSTEM_PROMPT`, `build_perp_trading_state()`, alias `SYSTEM_PROMPT = PERP_SYSTEM_PROMPT`, preserve `build_trading_state()` & `SPOT_SYSTEM_PROMPT`)
- **Create:** `ml/data/build_perp_dataset.py` (sequential isolated-margin perp oracle, 4-class balanced mixed-mode 60% fast / 40% `<=28`-tok `<think>` SFT + hard-negative bootstrap DPO pairs)
- **Create:** `ml/eval/perp_backtest.py` (`PerpBacktestEngine` + `evaluate_perp_checkpoint` comparing LoRA, LightGBM baseline, Base LLM, Buy & Hold)
- **Modify:** `ml/training/train_sft.py`, `ml/training/train_dpo.py` (per-row `enable_thinking` formatting support)
- **Modify:** `ml/data/export_sim_logs.py`, `ml/training/retrain_from_logs.py` (leveraged perp outcome scoring, pyramid/liquidation/give-back penalties, auto perp replay + `PerpBacktestEngine` gate, default `eval_timeframe="5m"`)
- **Create:** `ml/configs/qwen3_0.6b_perp_sft.yaml`, `ml/configs/qwen3_0.6b_perp_dpo.yaml`
- **Create:** `backend/app/market/futures_context.py` (public read-only `fapi` REST poller + rolling 125-bar 5m OI cache + `!forceOrder@arr` local Parquet recorder)
- **Modify:** `backend/app/config.py`, `backend/app/schemas/trading.py`, `backend/app/engine/guardrails.py`, `backend/app/runtime.py`, `backend/app/main.py`, `backend/app/engine/runner.py`
- **Tests:** `ml/tests/test_fast_qwen3.py`, `ml/tests/test_futures_derivatives.py`, `ml/tests/test_alpha_lgbm.py`, `ml/tests/test_perp_pipeline.py`, `backend/tests/test_futures_hybrid_runner.py`

---

### Task 1: Fast FP16 Qwen3-0.6B Inference Engine & Dependencies

**Files:**
- Modify: `ml/pyproject.toml:10-42`
- Modify: `ml/models/base.py:10-23`
- Modify: `ml/models/qwen3.py:113-703`
- Test: `ml/tests/test_fast_qwen3.py`

**Interfaces:**
- Consumes: `ml.models.base.BaseTradingModel`, `ModelOutput`
- Produces:
  - `ModelOutput.tokens_per_sec: float = 0.0`
  - `resolve_inference_dtype(device: str) -> torch.dtype` in `ml/models/qwen3.py` (returns `torch.float16` when CUDA `cc_major < 8`, `torch.bfloat16` when CUDA `cc_major >= 8`, `torch.float32` on CPU)
  - `Qwen3TradingModel(..., default_max_new_tokens=64, thinking_max_new_tokens=96, thinking_budget_tokens=32)` with prefix KV cache (`prefix_cache_hits` in `get_runtime_info()`) and `_piece_cache: dict[int, str]`

- [ ] **Step 1: Install `lightgbm` and `scikit-learn` into `.venv` and update `ml/pyproject.toml`**

Add `"lightgbm>=4.5.0"` and `"scikit-learn>=1.5.0"` to `dependencies` and `"ml.alpha"` to `[tool.setuptools].packages` in `ml/pyproject.toml`, then install into `d:\dev\trading-agent\.venv`.

Run:
```powershell
d:\dev\trading-agent\.venv\Scripts\pip.exe install lightgbm scikit-learn; d:\dev\trading-agent\.venv\Scripts\pip.exe install --no-deps -e d:\dev\trading-agent\ml
```
Expected: Both packages install cleanly via Windows wheels; `python -c "import lightgbm, sklearn"` exits 0.

- [ ] **Step 2: Write failing tests in `ml/tests/test_fast_qwen3.py`**

```python
from unittest.mock import patch
import torch
from ml.models.base import ModelOutput
from ml.models.qwen3 import Qwen3TradingModel, resolve_inference_dtype


def test_resolve_inference_dtype_turing_uses_fp16():
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.get_device_capability", return_value=(7, 5)
    ):
        assert resolve_inference_dtype("cuda") == torch.float16
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.get_device_capability", return_value=(8, 6)
    ):
        assert resolve_inference_dtype("cuda") == torch.bfloat16
    assert resolve_inference_dtype("cpu") == torch.float32


def test_qwen3_compact_defaults_and_tokens_per_sec():
    m = Qwen3TradingModel(device="cpu", use_cuda_graph=False)
    assert m._default_max_new_tokens == 64
    assert m._thinking_max_new_tokens == 96
    assert m._thinking_budget_tokens == 32
    out = ModelOutput(
        raw_output="{}", thinking_text=None, content_text="{}",
        latency_ms=250.0, tokens_generated=20, tokens_per_sec=80.0,
    )
    assert out.tokens_per_sec == 80.0


def test_prefix_split_and_piece_cache():
    m = Qwen3TradingModel(device="cpu", use_cuda_graph=False)
    prefix = m._extract_static_prefix("<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nSTATE:{\"px\":1}")
    assert prefix == "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nSTATE:"
    assert m._extract_static_prefix("plain prompt without marker") is None
```

- [ ] **Step 3: Run tests to verify failure**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_fast_qwen3.py -v`
Expected: FAIL (`ImportError: cannot import name 'resolve_inference_dtype'`).

- [ ] **Step 4: Implement `tokens_per_sec` in `ml/models/base.py` and FP16 + Prefix KV Cache + O(1) Piece Cache in `ml/models/qwen3.py`**

Key implementation details:
- `resolve_inference_dtype(device: str) -> torch.dtype`: checks `torch.cuda.get_device_capability()` when `device.startswith("cuda")` and `torch.cuda.is_available()`; returns `torch.float16` if `cc_major < 8`, `torch.bfloat16` if `cc_major >= 8`, else `torch.float32`.
- Use `-1e4` as `min_val` for `StaticCache` prefill and `_cg_attn_mask` fill (never `-65504` / `finfo.min`).
- Add `_decode_piece(token_id: int) -> str` backed by `self._piece_cache: dict[int, str]` (cleared in `unload()`).
- Add `_extract_static_prefix(prompt_text: str) -> str | None`: returns substring up to and including `"STATE:"` if found.
- Add Static System-Prompt KV Prefix Cache inside `_generate_cuda_graph(input_ids, max_new_tokens, enable_thinking, prefix_len)`:
  - Key cache by `tuple(input_ids[0, :prefix_len].tolist())` (so switching `enable_thinking` or system prompt never reuses a mismatched KV snapshot).
  - Read/write `StaticCache` layer key/value tensors cleanly across `transformers` versions (`cache.layers[i].keys` / `.values` or `cache.key_cache[i]` / `cache.value_cache[i]`), falling back automatically to full prefill if cache structure isn't recognized.
  - On cache hit, copy cached `[:, :, :prefix_len, :]` into `self._cg_cache`, increment `self._prefix_cache_hits`, and prefill only `input_ids[:, prefix_len:]` with `cache_position = arange(prefix_len, plen)` and causal mask allowing `0..prefix_len-1` plus lower-triangle of `prefix_len..plen-1`.
- Populate `tokens_per_sec = round(tokens_generated / max(latency_ms / 1000.0, 1e-6), 1)` on `ModelOutput`, and include `"dtype": str(self._dtype)` and `"prefix_cache_hits": self._prefix_cache_hits` in `get_runtime_info()`.

- [ ] **Step 5: Add a CUDA prefix-cache parity & zero-NaN test (skipped if no CUDA) and run tests**

Add `test_cuda_fp16_prefix_cache_parity` (using a tiny synthetic 2-layer `Qwen2Config`/`Qwen3Config` or skipped when `not torch.cuda.is_available()`, plus testing real `Qwen/Qwen3-0.6B` prefix-cache hit matches full prefill token-for-token when local HF cache exists).

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_fast_qwen3.py tests/test_models.py -v`
Expected: ALL PASS.

---

### Task 2: Public Binance Futures Historical Downloader (`ml/data/fetch_futures_data.py`)

**Files:**
- Create: `ml/data/fetch_futures_data.py`
- Test: `ml/tests/test_futures_derivatives.py`

**Interfaces:**
- Consumes: `httpx`, `pandas`, `pyarrow`, `zipfile`
- Produces:
  - `FUTURES_COLUMNS: tuple[str, ...]`
  - `parse_metrics_csv(raw_bytes: bytes) -> pd.DataFrame` (columns: `create_time_ms`, `open_interest_usdt`, `top_acc_ls_ratio`, `top_pos_ls_ratio`, `global_ls_ratio`, `taker_ls_ratio`)
  - `parse_book_depth_csv(raw_bytes: bytes) -> pd.DataFrame` (columns: `timestamp_ms`, `depth_imb_1pct`, `depth_imb_2pct` computed as `(bid_notional - ask_notional) / (bid_notional + ask_notional)` for `percentage in (-1, +1)` and `(-2..-1, +1..+2)`)
  - `merge_futures_features_causal(klines_df, premium_df=None, funding_df=None, metrics_df=None, book_depth_df=None, external_df=None) -> pd.DataFrame` (strictly backward `pd.merge_asof(..., direction="backward")` aligned on `open_time_ms` so every auxiliary timestamp `<= open_time_ms`)
  - `fetch_futures_symbol(symbol, interval, days=90, output_dir=Path("data/futures"), external_csv=None, ...) -> Path`
  - CLI entrypoint `python -m ml.data.fetch_futures_data --symbols BTCUSDT ETHUSDT SOLUSDT BNBUSDT --intervals 1m 5m --days 90`

- [ ] **Step 1: Write failing tests for CSV parsing and strict zero-leakage causal merging in `ml/tests/test_futures_derivatives.py`**

Test `parse_metrics_csv`, `parse_book_depth_csv` (verifying `depth_imb_1pct` and `depth_imb_2pct` exact formulas), and `merge_futures_features_causal` (asserting that a metric or depth row stamped `open_time_ms + 1` NEVER appears on that bar, while a row stamped `open_time_ms` or earlier does).

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_futures_derivatives.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'ml.data.fetch_futures_data'`).

- [ ] **Step 3: Implement `ml/data/fetch_futures_data.py`**

Download from strictly public unauthenticated Binance Vision (`https://data.binance.vision/data/futures/um/...`) with `https://fapi.binance.com/fapi/v1/{klines,premiumIndexKlines,fundingRate}` catch-up for the latest incomplete UTC day(s):
- Monthly + daily zips for `klines` and `premiumIndexKlines` (handling both headerless and headered Binance CSVs).
- Monthly zips + REST catch-up for `fundingRate`.
- Daily zips for `metrics` and `bookDepth` (skipping missing/404 future or unarchived today zips cleanly, using `ThreadPoolExecutor(max_workers=6)` for fast parallel zip downloads with polite retry/backoff).
- Optional `--external-derivatives` CSV/Parquet merged via causal backward `merge_asof`.
- Save deduplicated, sorted Parquet to `data/futures/{SYMBOL}_{INTERVAL}.parquet`.

- [ ] **Step 4: Run tests to verify pass**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_futures_derivatives.py -v`
Expected: PASS.

---

### Task 3: Causal Derivatives, Multi-Tier Liquidation Map & Compact Perp State

**Files:**
- Create: `ml/features/derivatives.py`
- Modify: `ml/features/state_builder.py:1-126`
- Test: `ml/tests/test_futures_derivatives.py` (append tests)

**Interfaces:**
- Consumes: `ml.features.indicators.compute_indicators_df`, `ml.features.indicators._causal_ema`
- Produces:
  - `compute_derivatives_df(df: pd.DataFrame, timeframe: str = "5m") -> pd.DataFrame` in `ml/features/derivatives.py` adding strictly causal columns: `taker_buy_ratio`, `cvd_3bar_z`, `cvd_12bar_z`, `oi_chg_5m_pct`, `oi_chg_15m_pct`, `oi_chg_1h_pct`, `funding_bps`, `funding_chg_bps`, `basis_bps`, `global_ls_log`, `top_acc_ls_log`, `top_pos_ls_log`, `whale_retail_div`, `taker_ls_log`, `depth_imb_1pct`, `depth_imb_2pct`, `liq_above_pct`, `liq_below_pct`, `liq_skew`, `htf_ema_dist_pct`, `htf_trend`
  - `extract_latest_derivatives(df: pd.DataFrame, timeframe: str = "5m") -> dict[str, float]` (compact `d` dict keys: `oi5`, `oi15`, `fnd`, `bas`, `cvd`, `wrd`, `db1`, `la`, `lb`, `ls`, `htf`)
  - `PERP_SYSTEM_PROMPT: str`, `SYSTEM_PROMPT = PERP_SYSTEM_PROMPT`, `SPOT_SYSTEM_PROMPT` (preserved)
  - `build_perp_trading_state(symbol, timeframe, candles, portfolio=None, risk_config=None, derivatives=None, alpha_signal=None, current_price=None) -> dict[str, Any]` in `ml/features/state_builder.py` (strictly `<= 440` real Qwen3 tokens combined with `PERP_SYSTEM_PROMPT`)

- [ ] **Step 1: Write failing tests for causal invariance, liquidation sweep mechanics, and compact perp prompt token budget**

Add tests in `ml/tests/test_futures_derivatives.py`:
- `test_derivatives_zero_lookahead`: Compute `compute_derivatives_df` on 200 synthetic bars vs truncated 150 bars; assert **every** derivative & liquidation-cluster column at index `149` is identical (`np.isclose(..., atol=1e-9)`).
- `test_liquidation_cluster_sweep_and_skew`: Feed an OI spike at bar 20 with bullish taker flow (creates long liq pools below), verify `liq_below_pct < 5.0` and `liq_skew < 0`; then feed a sharp wick sweeping below `entry * (1 - 1/25 + 0.004)` and verify those swept pools are removed.
- `test_perp_prompt_token_budget_under_440`: Build full compact perp state + `PERP_SYSTEM_PROMPT` via `build_perp_trading_state` + `build_messages`, assert `estimate_token_count(full_text) <= 440` and all compact keys (`sym`, `tf`, `px`, `r`, `ind`, `d`, `a`, `p`, `rk`) are present, including `p["pk"]` (`peak_roe_pct`).

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_futures_derivatives.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'ml.features.derivatives'`).

- [ ] **Step 3: Implement `ml/features/derivatives.py` and update `ml/features/state_builder.py`**

- Implement `compute_causal_liquidation_clusters(close, high, low, volume, vol_rel_20, taker_buy_ratio, open_interest_usdt=None)` using fast NumPy/Python binned price-level pools (`0.1%` log-price buckets, leverage tiers `[(10, 0.20), (25, 0.35), (50, 0.30), (100, 0.15)]`, `mmr=0.004`, exponential decay `0.985`/bar, swept when `low[t] <= level` for long pools or `high[t] >= level` for short pools). Runs in `< 15 ms` for 10,000 bars and `< 1 ms` for 150 live bars!
- Implement `build_perp_trading_state` and compact `PERP_SYSTEM_PROMPT` in `ml/features/state_builder.py` while keeping `build_trading_state()` and `SPOT_SYSTEM_PROMPT` completely backward-compatible.

- [ ] **Step 4: Run tests including legacy `test_indicators.py`**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_futures_derivatives.py tests/test_indicators.py -v`
Expected: ALL PASS.

---

### Task 4: Hybrid LightGBM Multi-Class Alpha Signal Model (`ml/alpha/`)

**Files:**
- Create: `ml/alpha/__init__.py`
- Create: `ml/alpha/features.py`
- Create: `ml/alpha/lgbm_signal.py`
- Test: `ml/tests/test_alpha_lgbm.py`

**Interfaces:**
- Consumes: `ml.features.indicators.compute_indicators_df`, `ml.features.derivatives.compute_derivatives_df`, `ml.data.build_sft_dataset.split_chronological`
- Produces:
  - `ALPHA_FEATURE_COLUMNS: tuple[str, ...]` (33 exact parity-verified numeric features)
  - `extract_alpha_feature_frame(df: pd.DataFrame, timeframe: str) -> pd.DataFrame`
  - `extract_live_alpha_row(candles, timeframe: str, oi_history=None, live_deriv=None) -> tuple[pd.DataFrame, dict[str, float], dict[str, float]]` (returns 1-row feature DataFrame + latest compact `derivatives` dict + latest indicators)
  - `compute_perp_alpha_labels(df: pd.DataFrame, timeframe: str = "5m", rt_cost: float = 0.0012) -> tuple[np.ndarray, np.ndarray]` (3-class `{0: FLAT, 1: LONG, 2: SHORT}` + expected move bps)
  - `train_alpha_model(futures_dir: Path, output_dir: Path, symbols=None, intervals=None, n_oof_blocks: int = 4) -> dict[str, Any]` (persists `model.txt`, `metadata.json`, and per-file chronological OOF/val/test probability Parquet `oof_predictions/{SYM}_{TF}.parquet`)
  - `AlphaSignalPredictor(model_dir: Path)` with `.load()`, `.is_loaded`, `.predict_row(feat_row) -> dict[str, float]` returning `{"pl": float, "ps": float, "pf": float, "eb": float}` in `< 5 ms`
  - CLI `python -m ml.alpha.lgbm_signal --futures-dir data/futures --output-dir artifacts/alpha/lgbm_perp_v1`

- [ ] **Step 1: Write failing tests in `ml/tests/test_alpha_lgbm.py`**

Test:
- `ALPHA_FEATURE_COLUMNS` has exact length 33 and zero NaN/inf after `extract_alpha_feature_frame`.
- `compute_perp_alpha_labels` produces balanced `LONG` (1) on rising synthetic waves, `SHORT` (2) on falling waves, and `FLAT` (0) on last `horizon_bars` (zero lookahead).
- `train_alpha_model` on synthetic 800-bar Parquet produces `model.txt`, `metadata.json`, and OOF predictions where block-0 rows are marked `oof_valid=False` (never trained-and-predicted on same block) and all `oof_valid=True` rows have finite calibrated probabilities summing to 1.0.
- `AlphaSignalPredictor.predict_row` matches `predict_df` at the last row and executes in `< 10 ms`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_alpha_lgbm.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'ml.alpha'`).

- [ ] **Step 3: Implement `ml/alpha/__init__.py`, `ml/alpha/features.py`, and `ml/alpha/lgbm_signal.py`**

Ensure LightGBM uses `LGBMClassifier(objective="multiclass", num_class=3, class_weight="balanced", n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=80, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1)` with early stopping (`stopping_rounds=40`) on the chronological 15% val split, and chronological 4-block expanding-window OOF generation inside the 70% train split.

- [ ] **Step 4: Run tests to verify pass**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_alpha_lgbm.py -v`
Expected: PASS.

---

### Task 5: Leveraged 4-Class SFT + Bootstrap DPO Dataset Builder & Mixed-Thinking Trainer

**Files:**
- Create: `ml/data/build_perp_dataset.py`
- Modify: `ml/training/train_sft.py:77-125`
- Modify: `ml/training/train_dpo.py:49-94`
- Create: `ml/configs/qwen3_0.6b_perp_sft.yaml`
- Create: `ml/configs/qwen3_0.6b_perp_dpo.yaml`
- Test: `ml/tests/test_perp_pipeline.py`

**Interfaces:**
- Consumes: `ml.features.state_builder.build_perp_trading_state`, `PERP_SYSTEM_PROMPT`, `build_messages`, `ml.alpha.lgbm_signal.compute_perp_alpha_labels`
- Produces:
  - `build_perp_dataset(futures_dir: Path, oof_dir: Path, output_dir: Path, symbols=None, intervals=None, max_train_samples: int = 12000, max_val_samples: int = 1500, thinking_ratio: float = 0.40, seed: int = 42) -> dict[str, Any]` writing `train.jsonl`, `val.jsonl`, `test.jsonl`, `dpo_train.jsonl`, `dpo_val.jsonl`, `metadata.json`
  - Per-row `enable_thinking: bool` support in `train_sft.format_prompt_completion_rows` and `train_dpo.format_dpo_preference_rows` (falls back to global `enable_thinking` arg when key absent)

- [ ] **Step 1: Write failing tests in `ml/tests/test_perp_pipeline.py`**

Test:
- `build_perp_dataset` produces all 4 classes (`OPEN_LONG`, `OPEN_SHORT`, `CLOSE`, `HOLD`), zero same-side pyramiding targets (`OPEN_LONG` when `p.side == "LONG"` or `OPEN_SHORT` when `p.side == "SHORT"` never appear as targets), slim JSON on `HOLD`/`CLOSE` (no `leverage`/`tp_pct`/`sl_pct`), mixed `enable_thinking=True` (with `<think>...</think>\n\n{...}` <= 32 words) and `enable_thinking=False` rows, and valid `dpo_train.jsonl` pairs where `chosen != rejected`.
- `format_prompt_completion_rows` and `format_dpo_preference_rows` honor per-row `row["enable_thinking"]` while preserving backward compatibility when omitted.

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_perp_pipeline.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `ml/data/build_perp_dataset.py`, per-row `enable_thinking` in `train_sft.py`/`train_dpo.py`, and perp YAML configs**

- Sequential isolated-margin perp oracle walks only `oof_valid == True` rows in train (and full val/test rows), tracking `side`, `entry`, `leverage`, `margin`, `liq_price`, `roe`, `peak_roe_pct`, `bars_in_position`.
- Emits grounded reasons citing ONLY causal present features (`a.pl`/`a.ps`, `d.cvd`, `d.oi5`, `d.wrd`, `d.la`/`d.lb`, `p.roe`/`p.pk`) — never future prices.
- Generates targeted hard-negative DPO pairs for: (1) long-spam while already `LONG`, (2) opening `LONG` on bearish `SHORT` setup, (3) `HOLD`ing when `peak_roe` fades into reversal instead of `CLOSE`, (4) overtrading flat chop.
- Create `ml/configs/qwen3_0.6b_perp_sft.yaml` and `ml/configs/qwen3_0.6b_perp_dpo.yaml` tuned for GTX 1650 SUPER (`max_length: 640`, `fp16` auto on `CC < 8`, `gradient_checkpointing: true`, `completion_only_loss: true`).

- [ ] **Step 4: Run tests to verify pass**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_perp_pipeline.py tests/test_data_pipeline.py -v`
Expected: ALL PASS.

---

### Task 6: Leveraged `PerpBacktestEngine` & Leveraged Sim-Log Retraining (`export_sim_logs.py`, `retrain_from_logs.py`)

**Files:**
- Create: `ml/eval/perp_backtest.py`
- Modify: `ml/data/export_sim_logs.py:41-776`
- Modify: `ml/training/retrain_from_logs.py:44-309`
- Test: `ml/tests/test_perp_pipeline.py` (append tests)

**Interfaces:**
- Consumes: `ml.features.state_builder.build_perp_trading_state`, `ml.eval.backtest.parse_decision_json`, `ml.alpha.lgbm_signal.AlphaSignalPredictor`
- Produces:
  - `PerpBacktestConfig`, `PerpBacktestEngine` (isolated-margin Long + Short, `0.04%` taker fee, `2 bps` slippage, `0.4%` MMR, wick-aware `LIQUIDATION > STOP_LOSS > TAKE_PROFIT`, `peak_roe_pct`, no same-side pyramiding)
  - `run_lgbm_alpha_baseline(...)`, `run_perp_llm_backtest(...)`, `evaluate_perp_checkpoint(...)` in `ml/eval/perp_backtest.py`
  - `ExportConfig.trading_mode: Literal["auto", "perp", "spot"] = "auto"` in `ml/data/export_sim_logs.py`
  - Auto perp replay + `PerpBacktestEngine` integration in `ml/training/retrain_from_logs.py` with default `eval_timeframe="5m"`

- [ ] **Step 1: Write failing tests for `PerpBacktestEngine` and perp `export_sim_logs`**

Add tests in `ml/tests/test_perp_pipeline.py`:
- `test_perp_backtest_long_short_tp_sl_liquidation_and_no_pyramid`: Verify LONG TP profit, SHORT profit on price drop, liquidation priority over SL on extreme wick, and same-side `OPEN_LONG` while already `LONG` is converted to `HOLD`.
- `test_export_sim_logs_perp_scoring`: Seed a temporary SQLite DB with perp decisions (`OPEN_LONG`, `OPEN_SHORT`, `CLOSE`, `HOLD` + `side` in state JSON), run `export_sim_logs(..., cfg=ExportConfig(trading_mode="auto"))`, assert perp DPO pairs reject same-side long-spam and reward profitable `OPEN_SHORT` and timely `CLOSE`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_perp_pipeline.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `ml/eval/perp_backtest.py` and upgrade `ml/data/export_sim_logs.py` & `ml/training/retrain_from_logs.py`**

- Ensure all existing `ml/tests/test_backtest.py` and `ml/tests/test_retraining.py` tests keep passing untouched!
- In `retrain_from_logs.py`, change default `eval_timeframe="5m"`; if `data/datasets/perp_sft_v1/train.jsonl` exists and exported runs are perp, mix replay from `perp_sft_v1` and evaluate via `evaluate_perp_checkpoint` on `data/futures/{SYMBOL}_{TF}.parquet` (falling back to `5m` futures if requested TF parquet doesn't exist under `data/futures/`).

- [ ] **Step 4: Run entire ML test suite + ruff**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe -q; d:\dev\trading-agent\.venv\Scripts\ruff.exe check .`
Expected: ALL tests PASS, ruff 0 errors.

---

### Task 7: Backend Live Futures Context, No-Pyramiding Guardrail, Alpha Wiring & `peak_roe_pct`

**Files:**
- Create: `backend/app/market/futures_context.py`
- Modify: `backend/app/config.py:30-55`
- Modify: `backend/app/schemas/trading.py:135-155,469-491`
- Modify: `backend/app/engine/guardrails.py:240-310`
- Modify: `backend/app/runtime.py:28-66`
- Modify: `backend/app/main.py:45-275`
- Modify: `backend/app/engine/runner.py:80-482`
- Test: `backend/tests/test_futures_hybrid_runner.py`

**Interfaces:**
- Consumes: `ml.features.state_builder.build_perp_trading_state`, `ml.alpha.features.extract_live_alpha_row`, `ml.alpha.lgbm_signal.AlphaSignalPredictor`
- Produces:
  - `FuturesContextProvider` in `backend/app/market/futures_context.py` (`start()`, `stop()`, `get_snapshot(symbol) -> dict[str, float]`, `get_oi_history(symbol) -> list[tuple[int, float]]`) + public `!forceOrder@arr` local Parquet recorder (`data/futures/liquidations_live.parquet`)
  - `GuardrailConfig.allow_pyramiding: bool = False` (blocks same-side AI adds with `reject_reason="already_in_position"`, while still allowing `CLOSE` and opposite-side close translation!)
  - `RetrainRequest.eval_timeframe: str = "5m"`
  - `Settings.alpha_model_dir: Path`, `Settings.futures_rest_base_url: str = "https://fapi.binance.com"`, `Settings.futures_ws_base_url: str = "wss://fstream.binance.com"`

- [ ] **Step 1: Write failing backend tests in `backend/tests/test_futures_hybrid_runner.py`**

Test:
- `test_no_pyramiding_guardrail_blocks_same_side_but_allows_close_and_flip`: When `position_side == LONG` and `allow_pyramiding=False`, `OPEN_LONG` → `HOLD` (`reject_reason="already_in_position"`), `OPEN_SHORT` → `CLOSE` (100%), `CLOSE` → `CLOSE`.
- `test_futures_context_provider_parses_rest_and_computes_depth_imbalance`: Mock `httpx.AsyncClient` responses for `premiumIndex`, `openInterestHist`, L/S ratios, and `fapi/v1/depth`; verify `get_snapshot("BTCUSDT")` returns exact `funding_bps`, `basis_bps`, `top_pos_ls_ratio`, `global_ls_ratio`, `depth_imb_1pct`, `depth_imb_2pct`, and `get_oi_history("BTCUSDT")` returns sorted `(ts_ms, oi_usdt)`.
- `test_agent_runner_injects_derivatives_alpha_peak_roe_and_isolates_replay`: Run `AgentRunner.run_once()` with a mock model capturing the prompt messages; verify compact perp state JSON contains `d`, `a`, `p.pk` (`peak_roe_pct`), updates `peak_roe_pct` across ticks, and skips `futures_context` when `runtime.market_mode == "replay"`.
- `test_retrain_request_default_timeframe_is_5m`: Assert `RetrainRequest(version_name="perp-v2").eval_timeframe == "5m"`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\dev\trading-agent\backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_futures_hybrid_runner.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `futures_context.py` and wire `config.py`, `schemas/trading.py`, `guardrails.py`, `runtime.py`, `main.py`, and `runner.py`**

Note: Check whether any existing test in `backend/tests/` tests pyramiding (adding to an existing LONG via `evaluate_guardrails`) — if a legacy unit test specifically passes `OPEN_LONG` while already `LONG` expecting an add, either pass `allow_pyramiding=True` in that test or check `backend/tests/test_leveraged_engine.py` before finalizing so we don't break existing assertions unexpectedly! (Wait: let's inspect `backend/tests/` during execution and align cleanly.)

- [ ] **Step 4: Run full backend test suite + ruff**

Run: `cd d:\dev\trading-agent\backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe -q; d:\dev\trading-agent\.venv\Scripts\ruff.exe check .`
Expected: ALL backend tests PASS, ruff 0 errors.

---

### Task 8: Real Data Download, LightGBM + Qwen3-0.6B Leveraged SFT/DPO Training, Speed Benchmark & Live Activation

**Files:**
- Generated data (gitignored): `data/futures/{BTC,ETH,SOL,BNB}USDT_{1m,5m}.parquet`, `data/datasets/perp_sft_v1/`
- Generated artifacts (gitignored): `artifacts/alpha/lgbm_perp_v1/`, `artifacts/adapters/qwen3-0.6b-perp-sft-v1/`, `artifacts/adapters/qwen3-0.6b-perp-dpo-v1/`, `artifacts/eval_reports/qwen3-0.6b-perp-*.json`
- SQLite registration: `data/trading_agent.db` (`model_versions`)

- [ ] **Step 1: Benchmark `Qwen/Qwen3-0.6B` speed on GTX 1650 SUPER (`fp16` + KV Prefix Cache + CUDA Graph)**

Run a short Python benchmark script measuring `latency_ms`, `tokens_per_sec`, `prefix_cache_hits`, `vram_allocated_mb`, and `valid_json` for both `enable_thinking=False` and `enable_thinking=True` (32-token budget). Verify zero NaNs and target speed (`< 500 ms` no-think, `< 900 ms` think).

- [ ] **Step 2: Download 90 days of public Binance Vision USDT-M Futures data (`1m` & `5m`, 4 symbols)**

Run:
```powershell
cd d:\dev\trading-agent; d:\dev\trading-agent\.venv\Scripts\python.exe -m ml.data.fetch_futures_data --symbols BTCUSDT ETHUSDT SOLUSDT BNBUSDT --intervals 1m 5m --days 90
```
Expected: 8 clean Parquet files under `data/futures/` with non-zero OI, funding, basis, L/S ratios, and `bookDepth`.

- [ ] **Step 3: Train LightGBM 3-class Alpha Model + Chronological OOF Predictions**

Run:
```powershell
cd d:\dev\trading-agent; d:\dev\trading-agent\.venv\Scripts\python.exe -m ml.alpha.lgbm_signal --futures-dir data/futures --output-dir artifacts/alpha/lgbm_perp_v1
```
Expected: `artifacts/alpha/lgbm_perp_v1/model.txt`, `metadata.json` (verify out-of-sample directional accuracy/log-loss beats uniform baseline), and OOF predictions saved.

- [ ] **Step 4: Build 4-Class Leveraged SFT + Contrastive Bootstrap DPO Dataset**

Run:
```powershell
cd d:\dev\trading-agent; d:\dev\trading-agent\.venv\Scripts\python.exe -m ml.data.build_perp_dataset --futures-dir data/futures --oof-dir artifacts/alpha/lgbm_perp_v1/oof_predictions --output-dir data/datasets/perp_sft_v1 --max-train-samples 10000 --max-val-samples 1200
```
Expected: Balanced `{OPEN_LONG, OPEN_SHORT, CLOSE, HOLD}` counts, `dpo_train.jsonl` generated, verified max prompt token count `<= 440`.

- [ ] **Step 5: Train `qwen3-0.6b-perp-sft-v1` (LoRA SFT) and `qwen3-0.6b-perp-dpo-v1` (Contrastive LoRA DPO)**

Run SFT (`ml/configs/qwen3_0.6b_perp_sft.yaml`) then DPO (`ml/configs/qwen3_0.6b_perp_dpo.yaml`) on GTX 1650 SUPER (`fp16` + gradient checkpointing), monitoring loss convergence and peak VRAM `< 3.5 GiB`.

- [ ] **Step 6: Evaluate on Held-Out Chronological Test Slice via `PerpBacktestEngine` & Register/Activate Best Checkpoint**

Run `ml.eval.perp_backtest` on `data/futures/BTCUSDT_5m.parquet` (and `1m`) for both `qwen3-0.6b-perp-sft-v1` and `qwen3-0.6b-perp-dpo-v1` vs `lgbm_alpha_baseline`, `base_model`, and `buy_and_hold`. Verify all 4 actions fire (`OPEN_LONG`, `OPEN_SHORT`, `CLOSE`, `HOLD`), `valid_json_rate_pct >= 98%`, and register + activate the winner in SQLite via `ml.scripts.register_checkpoint --activate`.

- [ ] **Step 7: Live End-to-End Smoke Verification**

Run full `pytest` + `ruff` across `ml/` and `backend/`, start backend briefly (or run an end-to-end live decision smoke check against real live Binance Spot + Futures context + LightGBM + activated FP16 Qwen3-0.6B checkpoint) confirming sub-second latency, real `derivatives`/`alpha` populated, valid leveraged decisions, and clean shutdown.
