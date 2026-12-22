# Leveraged Perpetual Paper Trading (5x–100x) & Toggleable Risk Control — Design Spec

**Date:** 2026-12-22  
**Status:** Approved  
**Scope Size:** Project (Engine + DB Migration + Guardrails + REST/WS + ML Contract + UI)

---

## 1. Intent & Why

Unleveraged spot paper trading moves too slowly and cannot profit from downward moves, making fast scalping strategies unviable. The goal is to upgrade the simulator into a **Long + Short USDT-M perpetual paper-trading platform (5x–100x leverage)** built for fast scalping and quick profit capture, paired with a **UI Risk Control toggle and Risk Slider**.

Later, the user will supply liquidation heatmap data, open-leverage position data, and spot price data to retrain the local Qwen3 model for sharper high-leverage entries and exits. This phase builds the leveraged execution engine, risk controls, UI, and future-ready ML state contract so the platform can run leveraged scalping immediately (including with existing `sft-v1` / `dpo-v2` LoRA checkpoints) and ingest the new derivatives features cleanly when provided.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Support **Long + Short** isolated-margin perpetual positions from **5x to 100x** leverage on all watched USDT pairs.
- Provide a **toggleable Risk Control** in the UI:
  - **ON (User-Managed Risk):** A 5-tier **Risk Slider** (`Safe 5x`, `Moderate 15x`, `Balanced 25x`, `High Risk 50x`, `Extreme 100x`, plus fine-grained `5x–100x` leverage adjustment) sets leverage, max margin per trade, max total margin, and automatic tick-level **Take-Profit / Stop-Loss (TP/SL)**.
  - **OFF (AI Full Control):** The LLM decides direction, margin size, leverage (`5x–100x`), and optional TP/SL or manual closes, bounded only by hard safety guardrails in Python.
- Enforce **real-time tick-level liquidation**, **Stop-Loss**, and **Take-Profit** matching inside the existing market event pipeline (`main.py`).
- Preserve **backward compatibility** with existing SQLite runs (non-destructive startup `ALTER TABLE` migration) and existing LoRA checkpoints (`BUY`/`SELL`/`HOLD` mapped cleanly to leveraged actions).
- Reserve an optional `derivatives` slot in `ml/features/state_builder.py` so future liquidation heatmap, open-interest, and spot-basis features plug in without breaking the prompt contract.

### Non-Goals (Deferred to Future Phase)
- Fetching or integrating live liquidation heatmaps, open-interest feeds, or funding-rate APIs (user will supply this data later for training).
- Cross-margin mode or Hedge Mode (simultaneous Long + Short on the same symbol).
- Funding rate payments every 8 hours (irrelevant for sub-hour scalping in this phase; can be added later).
- Full leveraged SFT/DPO retraining (`ml/data/export_sim_logs.py` leveraged reward scoring) and a `PerpBacktestEngine` (`ml/eval/backtest.py`) — deferred until the user supplies the new derivatives dataset. In this phase, `ml/` only receives crash-safe key/action compatibility so existing M4/M5 tests stay green and the **Models & Retrain** modal warns clearly if a user selects leveraged runs before the leveraged retraining pipeline is built.

### Anti-Goals (Must Never Happen)
- **No real trading / API keys:** Strictly public Binance market-data endpoints + local paper simulation (`AGENTS.md` Rule #1).
- **No negative wallet balance:** Isolated margin must cap any single position's loss at its allocated `margin_used`.
- **No silent JSON crashes:** Malformed or out-of-range LLM outputs must always clamp or fall back to `HOLD` deterministically in Python.
- **No breaking existing DB or freezing the UI:** Startup must migrate existing `data/trading_agent.db` safely, and live tick updates must keep the existing 120ms coalesced Zustand pipeline smooth.

---

## 3. Constraints & Non-Negotiable Rules

1. **Simulation Only:** Only Binance public endpoints (`data-api.binance.vision`, `data-stream.binance.vision:443`) and local `PaperSimulator`.
2. **Update `AGENTS.md` Rule #3:** Explicitly update Rule #3 from "Spot-Only in v1" to "Leveraged Paper Perpetuals (v2): Long + Short isolated margin (5x–100x), simulation only".
3. **Deterministic Python Guardrails:** Leverage `[5, 100]`, margin caps, liquidation price, TP/SL triggers, and invalid-JSON fallback (`HOLD`) are enforced in Python, never trusted to the LLM.
4. **Windows 11 + CUDA Native & Decoupled Packages:** Keep `ml/`, `backend/`, and `frontend/` decoupled; no Linux-only hard dependencies.
5. **Locked Frontend Stack:** Next.js App Router + TypeScript, Tailwind CSS, shadcn/ui (BaseUI), KLineChart, Zustand, native WebSocket.

---

## 4. Approaches Considered & Selected

### Approach 1 — Upgrade the Engine In-Place to Isolated-Margin Perps + Dual-Compatible Actions *(Selected)*
Evolve `PaperSimulator`, `guardrails.py`, `main.py`, SQLite tables (additive migration), REST/WS schemas, `ml/features/state_builder.py`, and the Next.js UI directly into a Long + Short leveraged perpetuals engine. Accept both new futures actions (`OPEN_LONG`, `OPEN_SHORT`, `CLOSE`, `HOLD`) and legacy actions (`BUY`, `SELL`, `HOLD`) so existing checkpoints keep working immediately.
- **Trade-off:** Single clean engine and UI without split-brain code paths; Spot mode is retired for new runs while historical spot runs remain readable.

### Approach 2 — Parallel `FuturesSimulator` Alongside Legacy Spot Mode *(Rejected)*
Keep `PaperSimulator` untouched for Spot and build a second simulator, separate DB tables, and a `Spot | Futures` toggle across every API and UI screen.
- **Trade-off:** Preserves Spot A/B comparisons, but doubles simulator, persistence, test, and UI maintenance for a Spot mode the user explicitly no longer wants to trade.

**Why Approach 1:** The user wants orders to be leveraged (not spot), and a single unified isolated-margin engine is faster to build, easier to test rigorously, and cleaner to extend when derivatives training data arrives.

---

## 5. Detailed Design

### 5.1 Risk Control Modes & 5-Tier Risk Slider

Controlled per run (and updatable live via `PATCH /api/v1/agent/config` without restarting):

- `risk_control_enabled: bool = True`
- `risk_profile: Literal["SAFE", "MODERATE", "BALANCED", "HIGH_RISK", "EXTREME"] = "BALANCED"`
- `leverage: int = 25` (clamped strictly to `[5, 100]`)
- `tp_price_pct: float | None = None` (optional override; defaults to tier preset when Risk Control is ON)
- `sl_price_pct: float | None = None` (optional override; defaults to tier preset when Risk Control is ON)

#### Preset Risk Tiers (Default Call — Builder May Expose as Shared Config Constant)

| Step | `risk_profile` | Default Leverage | `max_margin_pct` (per trade) | `max_total_margin_pct` (portfolio) | Default `tp_price_pct` (≈ ROE %) | Default `sl_price_pct` (≈ ROE %) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | `SAFE` | **5x** | 15% | 40% | `0.80%` (+4.0% ROE) | `0.50%` (-2.5% ROE) |
| 1 | `MODERATE` | **15x** | 20% | 50% | `0.40%` (+6.0% ROE) | `0.27%` (-4.0% ROE) |
| 2 | `BALANCED` | **25x** | 25% | 60% | `0.40%` (+10.0% ROE) | `0.24%` (-6.0% ROE) |
| 3 | `HIGH_RISK` | **50x** | 30% | 75% | `0.30%` (+15.0% ROE) | `0.20%` (-10.0% ROE) |
| 4 | `EXTREME` | **100x** | 35% | 85% | `0.25%` (+25.0% ROE) | `0.15%` (-15.0% ROE) |

> **Safety invariant:** Every tier's `sl_price_pct` is strictly less than the isolated liquidation distance `((1 / leverage) - mmr)` (at 100x with `mmr = 0.004`, liquidation distance is `0.60%` vs `0.15%` SL). If the user customizes `leverage` manually while Risk Control is ON, `sl_price_pct` is clamped to at most `0.75 * ((1 / leverage) - mmr)` so SL always fires before liquidation.

#### Behavior Comparison (AI Agent vs. Manual Orders)
- **Scope of Risk Control (Builder Call):** Risk Control strictly governs **autonomous AI agent decisions** (`guardrails.py`) and **pre-fills** the default leverage and TP/SL inputs in the Manual Order panel. Manual paper orders (`POST /api/v1/runs/{run_id}/orders`) remain free to customize leverage (`5x–100x`), margin size (up to 100% of available cash), and optional TP/SL so the user can freely test manual trades.
- **When `risk_control_enabled = True` (ON):**
  - The configured `leverage` (from the slider tier or fine-grained 5x–100x override) overrides any LLM-suggested leverage.
  - `size_pct` (fraction of available wallet balance allocated as isolated margin) is clamped to `[0.05, tier.max_margin_pct]`. Total locked margin across open positions cannot exceed `total_equity * tier.max_total_margin_pct`.
  - Every AI-opened/added position automatically receives `take_profit_price` and `stop_loss_price` calculated from `avg_entry_price` using `tp_price_pct` and `sl_price_pct` (direction-aware: Long TP above / SL below; Short TP below / SL above).
  - Changing the slider live applies to **new orders** immediately and persists to the active `Run` row in SQLite (existing open positions keep their original entry margin/leverage and TP/SL so an open trade isn't silently altered mid-flight).
- **When `risk_control_enabled = False` (OFF — AI Full Control):**
  - The AI decides `action`, `size_pct` (clamped only to hard safety bounds `[0.05, 0.90]`, max total margin `0.95`), `leverage` (clamped to `[5, 100]`, default `20` if omitted by a legacy checkpoint), and optional `tp_pct` / `sl_pct` (price %; if `None` or `0`, no auto TP/SL is set and the AI decides when to close).
  - Real-time **liquidation** remains always active on every tick regardless of toggle state.

---

### 5.2 Isolated-Margin Perpetuals Accounting (`backend/app/engine/simulator.py`)

#### Fee & Slippage Defaults (Default Call)
- Taker fee (MARKET orders, TP/SL triggers, liquidations): `0.0004` (`0.04%`, matching USDT-M futures VIP0 taker, configurable via `settings.default_taker_fee_rate`, fallback alias `default_fee_rate`).
- Maker fee (resting LIMIT fills): `0.0002` (`0.02%`, configurable via `settings.default_maker_fee_rate`).
- Default slippage: `2.0 bps` (`settings.default_slippage_bps = 2.0`) for liquid USDT-M futures.
- Maintenance Margin Rate (`mmr`): `0.004` (`0.4%`, configurable constant on `PaperSimulator`).

#### Position State (One Net Position per Symbol)
```python
class PositionSide(StrEnum):
    FLAT = "FLAT"
    LONG = "LONG"
    SHORT = "SHORT"

@dataclass
class PositionState:
    symbol: str
    side: PositionSide = PositionSide.FLAT
    qty: float = 0.0                  # Always >= 0 (base asset quantity)
    avg_entry_price: float = 0.0
    leverage: int = 1                 # 5..100 for leveraged positions
    margin_used: float = 0.0          # Isolated collateral locked for this position
    liquidation_price: float | None = None
    take_profit_price: float | None = None
    stop_loss_price: float | None = None
```

#### Exact Formulas
1. **Direction Sign:** `d = +1.0` if `side == LONG`, `-1.0` if `side == SHORT`.
2. **Opening a Position (Market or Marketable Limit):**
   - Fill price:
     - `OPEN_LONG`: `ask_price * (1 + slippage_bps / 10_000)` (tick-rounded).
     - `OPEN_SHORT`: `bid_price * (1 - slippage_bps / 10_000)` (tick-rounded).
   - Given `margin_budget <= available_cash_usdt` and `leverage L ∈ [5, 100]`:
     - `target_margin = margin_budget / (1.0 + L * fee_rate)`
     - `raw_qty = (target_margin * L) / fill_price`
     - `qty = floor_qty_to_step(raw_qty, filters.step_size)` (validate `min_qty` and `qty * fill_price >= min_notional`)
     - `notional = qty * fill_price`
     - `margin_allocated = notional / L`
     - `open_fee = notional * fee_rate`
     - Total wallet deduction: `margin_allocated + open_fee` (verified `<= available_cash_usdt + 1e-9`).
     - Deduct from `self.cash_usdt`; lock `margin_allocated` into `pos.margin_used`.
3. **Adding to an Existing Same-Side Position:**
   - `new_qty = old_qty + add_qty`
   - `avg_entry_price = (old_qty * old_entry + add_qty * fill_price) / new_qty`
   - `margin_used = old_margin + margin_allocated`
   - `effective_leverage = max(1, round((new_qty * avg_entry_price) / margin_used))` (clamped `[5, 100]` when leveraged)
   - Recompute `liquidation_price` (and TP/SL if provided).
4. **Liquidation Price (Isolated):**
   - `LONG`: `liq_price = avg_entry_price * (1.0 - (1.0 / leverage) + mmr)`
   - `SHORT`: `liq_price = avg_entry_price * (1.0 + (1.0 / leverage) - mmr)`
   - Guard: `liq_price > 0` for LONG.
5. **Unrealized PnL, ROE %, and Total Equity:**
   - `unrealized_pnl = d * (mark_price - avg_entry_price) * qty`
   - `roe_pct = (unrealized_pnl / margin_used) * 100.0` (if `margin_used > 0` else `0.0`)
   - `position_equity = max(0.0, margin_used + unrealized_pnl)`
   - `total_equity = cash_usdt + sum(position_equity for open positions)`
   - `used_margin_usdt = sum(margin_used for open positions)`
   - `total_notional_usdt = sum(qty * mark_price for open positions)`
   - `holdings_value` remains populated as `sum(position_equity)` (or `used_margin_usdt + unrealized_pnl`) so `EquitySnapshot` (`cash_usdt + holdings_value == total_equity`) and existing equity-curve charts preserve exact accounting continuity!
   - `cash_pct = cash_usdt / total_equity`, `position_pct = used_margin_usdt / total_equity` (margin utilization ratio in `[0, 1]`).
6. **Closing (Full or Partial, including TP/SL):**
   - Fill price:
     - Closing `LONG` (sell): `bid_price * (1 - slippage_bps / 10_000)` (or exact trigger price for TP/SL/limit).
     - Closing `SHORT` (buy-to-cover): `ask_price * (1 + slippage_bps / 10_000)` (or exact trigger price for TP/SL/limit).
   - `close_ratio = min(1.0, close_qty / pos.qty)`
   - `released_margin = pos.margin_used * close_ratio`
   - `gross_pnl = d * (fill_price - pos.avg_entry_price) * close_qty`
   - `close_fee = (close_qty * fill_price) * fee_rate`
   - **Isolated margin floor:** `net_return = max(0.0, released_margin + gross_pnl - close_fee)`; `realized_pnl = net_return - released_margin` (so loss on a closed slice never exceeds `released_margin`, and `cash_usdt` never drops below 0).
   - Credit `self.cash_usdt += net_return`; accumulate `self.realized_pnl += realized_pnl`.
   - Update `closed_trade_count += 1` and `win_count += 1` if `realized_pnl > 0`.
   - If remaining qty `<= 1e-12`, reset position to `FLAT` (zero out `qty`, `margin_used`, `avg_entry_price`, `liquidation_price`, `take_profit_price`, `stop_loss_price`).
7. **Opposite-Side Order Handling:**
   - If an `OPEN_SHORT` order arrives while `LONG` (or `OPEN_LONG` while `SHORT`):
     - **Reject on manual order unless `reduce_only` or explicit close?** Better UX & zero confusion: **Auto-close opposite position first, then open the requested side** if `not reduce_only`? Wait — even cleaner and safer for 50x–100x leverage:
     - **Default Call (One-Way Perp Behavior):**
       - On **explicit `CLOSE` / `reduce_only=True`** (or Positions tab `Close` button): closes the open position (full or partial) to `FLAT`.
       - On **AI `OPEN_SHORT` while `LONG` (or `OPEN_LONG` while `SHORT`)**: closes the existing position cleanly to `FLAT` first (avoiding accidental double-fee reversals on a single noisy tick unless the next tick confirms, OR wait — if the AI explicitly asks for `OPEN_SHORT` while `LONG`, closing to `FLAT` first is safest and produces clean 1-order-per-decision DB attribution via `Decision.executed_order_id`!).
       - Let's make that explicit: **1 order per AI decision** — if holding `LONG` and AI outputs `OPEN_SHORT` (or legacy `SELL`), `guardrails.py` translates it to `CLOSE` (100% of open position) so `Decision.executed_order_id` points cleanly to the single closing order, and the next tick can open `SHORT` from `FLAT`. For **manual orders**, placing `Open Short` while `LONG` closes the existing Long first if `reduce_only=True`, or returns a clear `opposite_position_open` rejection telling the user to close the existing Long first (with a 1-click `Close` button right in the Manual panel & Positions tab). This avoids unexpected double-fee flips at 100x and keeps `Order` <-> `Decision` 1:1.
8. **Resting Limit Orders (`OPEN`):**
   - Opening limit order (`OPEN_LONG` or `OPEN_SHORT`, `reduce_only=False`) reserves its `margin_budget` from `available_cash_usdt` and stores `leverage`, `position_side`, `take_profit_price`, `stop_loss_price`.
   - Closing limit order (`reduce_only=True`) reserves `qty` from `pos.qty` (just like spot limit sell did).
   - Crossing conditions on live ticks (`match_open_orders`):
     - `BUY` (Open Long or Close Short): fills when `ask <= limit_price` or `low <= limit_price`.
     - `SELL` (Open Short or Close Long): fills when `bid >= limit_price` or `high >= limit_price`.
9. **Tick-Level Risk Checks (`check_position_triggers` called in `main.py` `_on_market_event`):**
   - **Run Lifecycle & Feed-Mode Isolation (Builder Call):**
     - Each `Run` and `PaperSimulator` records its originating `feed_mode` (`"live"` or `"replay"`).
     - `_on_market_event` only runs limit matching and liquidation/TP/SL checks for simulators whose `run_status in ("RUNNING", "PAUSED")` **and** `sim.feed_mode == runtime.market_mode`.
     - **`PAUSED`** freezes only new AI decision ticks; open leveraged positions remain live to market price ticks (realistic exchange behavior so Liquidation / TP / SL still execute). **`STOPPED`** runs are evicted from `runtime.simulators` and never ticked.
     - Switching **Live ↔ Replay** leaves runs from the other feed mode untouched (isolated by `feed_mode`), so price discontinuities between Live and Replay never cause false liquidations or TP fills.
     - Calling **Replay `seek`** (jumping to a different historical window) skips trigger evaluation on the seek transition tick (updates mark price only after seek if no position is open, or requires/auto-skips trigger firing across the artificial gap) — specifically, `ParquetReplayProvider.seek_preset()` emits a normal market refresh only for future ticks after seek, and `_on_market_event` ignores trigger evaluation on the first tick immediately following a seek.
   - Runs under `limit_match_lock` on every eligible `market.ticker` and `market.kline` event for any simulator with an open position on `event.symbol`.
   - Strict priority order (conservative / pessimistic on replay bars):
     1. **Liquidation:**
        - `LONG`: `(low_px or price) <= pos.liquidation_price`
        - `SHORT`: `(high_px or price) >= pos.liquidation_price`
        - Action: Force-close 100% at `liq_price`, `cash_delta = 0.0`, `realized_pnl = -pos.margin_used`, `order_type = OrderType.LIQUIDATION`, `status = FILLED`.
     2. **Stop-Loss** (if `stop_loss_price` set):
        - `LONG`: `(low_px or price) <= pos.stop_loss_price`
        - `SHORT`: `(high_px or price) >= pos.stop_loss_price`
        - Action: Close 100% at `stop_loss_price` with taker fee, `order_type = OrderType.STOP_LOSS`.
     3. **Take-Profit** (if `take_profit_price` set):
        - `LONG`: `(high_px or price) >= pos.take_profit_price`
        - `SHORT`: `(low_px or price) <= pos.take_profit_price`
        - Action: Close 100% at `take_profit_price` with taker fee, `order_type = OrderType.TAKE_PROFIT`.
   - Every trigger persists `Order`, `Trade`, `Position` (now `FLAT`), `EquitySnapshot`, and broadcasts `sim.order_update`, `sim.trade`, `sim.portfolio` over WebSocket.

---

### 5.3 Guardrails & Dual-Compatible Action Parsing (`backend/app/engine/guardrails.py`)

#### Expanded Schemas (`backend/app/schemas/trading.py`)
- `Action`: `OPEN_LONG`, `OPEN_SHORT`, `CLOSE`, `HOLD` (plus legacy aliases `BUY`, `SELL` normalized during parsing).
- `OrderType`: `MARKET`, `LIMIT`, `TAKE_PROFIT`, `STOP_LOSS`, `LIQUIDATION`.
- `PositionSide`: `FLAT`, `LONG`, `SHORT`.
- `RiskProfile`: `SAFE`, `MODERATE`, `BALANCED`, `HIGH_RISK`, `EXTREME`.
- `AgentIntent`:
  ```python
  class AgentIntent(BaseModel):
      action: str  # Validated & normalized to Action
      size_pct: float = 0.0
      leverage: int | None = None
      tp_pct: float | None = None  # Price % (e.g., 0.40 means 0.40%)
      sl_pct: float | None = None  # Price % (e.g., 0.24 means 0.24%)
      confidence: float = 0.0
      reason: str = ""
  ```

#### Legacy Action Normalization (Zero-Downtime Checkpoint Compatibility)
| Raw LLM Action | Current Position | Normalized Action |
| :--- | :--- | :--- |
| `OPEN_LONG` | `FLAT` or `LONG` | `OPEN_LONG` |
| `OPEN_LONG` | `SHORT` | `CLOSE` (100% close first; next tick opens Long) |
| `OPEN_SHORT` | `FLAT` or `SHORT` | `OPEN_SHORT` |
| `OPEN_SHORT` | `LONG` | `CLOSE` (100% close first; next tick opens Short) |
| `BUY` *(legacy)* | `FLAT` or `LONG` | `OPEN_LONG` |
| `BUY` *(legacy)* | `SHORT` | `CLOSE` |
| `SELL` *(legacy)* | `LONG` | `CLOSE` |
| `SELL` *(legacy)* | `FLAT` or `SHORT` | `OPEN_SHORT` |
| `CLOSE` | `LONG` or `SHORT` | `CLOSE` |
| `CLOSE` | `FLAT` | `HOLD` (`no_position_to_close`) |
| `HOLD` | Any | `HOLD` |

#### Guardrail Resolution (`GuardrailDecision`)
Outputs resolved `action`, `size_pct`, `leverage` (`int` in `[5, 100]`), `tp_price_pct: float | None`, `sl_price_pct: float | None`, `confidence`, `reason`, `valid_json`, `was_modified`, `original_action`, `reject_reason`.
- Checks: cooldown (`cooldown_bars=0` or `1` — default `0` for fast leveraged scalping when closing/taking profit, `1` only for re-opening after a stop/close if desired; default call: **cooldown never blocks `CLOSE`**, and defaults to `cooldown_bars=0` for fast scalping), available cash vs `min_order_usdt`, total margin utilization cap, and `sl_price_pct < 0.75 * ((1 / leverage) - mmr)` safety clamp.

---

### 5.4 SQLite Schema & Safe Startup Migration (`backend/app/db/`)

Add columns to ORM models (`backend/app/db/models.py`) and run an idempotent `_migrate_sqlite_schema(conn)` inside `init_db()` (`backend/app/db/database.py`) that inspects `PRAGMA table_info(<table>)` and executes `ALTER TABLE <table> ADD COLUMN ...` only for missing columns:

- **`runs`**:
  - `feed_mode: str` (default `"live"`)
  - `risk_control_enabled: bool` (default `True`)
  - `risk_profile: str` (default `"BALANCED"`)
  - `leverage: int` (default `25`)
  - `tp_price_pct: float | None` (default `None`)
  - `sl_price_pct: float | None` (default `None`)
- **`positions`**:
  - `side: str` (default `"LONG"`)
  - `leverage: int` (default `1`)
  - `margin_used: float` (default `0.0`)
  - `liquidation_price: float | None` (default `None`)
  - `take_profit_price: float | None` (default `None`)
  - `stop_loss_price: float | None` (default `None`)
- **`orders`**:
  - `position_side: str | None` (default `None`)
  - `leverage: int` (default `1`)
  - `reduce_only: bool` (default `False`)
- **`trades`**:
  - `position_side: str | None` (default `None`)
  - `leverage: int` (default `1`)
  - `margin_released: float` (default `0.0`)
- **`decisions`**:
  - `leverage: int | None` (default `None`)
  - `tp_pct: float | None` (default `None`)
  - `sl_pct: float | None` (default `None`)

`AppRuntime.get_or_load_simulator()` rehydrates `side`, `leverage`, `margin_used`, `liquidation_price`, `take_profit_price`, `stop_loss_price` on open `Position` rows and counts closed trades using `Trade.margin_released > 0` (with fallback to `side == "SELL"` for legacy spot runs).

---

### 5.5 REST & WebSocket API Updates

- **`POST /api/v1/agent/start` & `POST /api/v1/agent/reset`** (`AgentStartRequest`):
  - Add optional fields: `risk_control_enabled: bool = True`, `risk_profile: RiskProfile = "BALANCED"`, `leverage: int = Field(default=25, ge=5, le=100)`, `tp_price_pct: float | None = None`, `sl_price_pct: float | None = None`.
- **`PATCH /api/v1/agent/config`** (`AgentConfigUpdateRequest`):
  - Add optional live-updatable fields: `risk_control_enabled`, `risk_profile`, `leverage`, `tp_price_pct`, `sl_price_pct`. Persists to active `Run` row immediately and takes effect on the very next decision tick without restarting the run.
- **`POST /api/v1/runs/{run_id}/orders`** (`PlaceOrderRequest`):
  - Add `position_side: Literal["LONG", "SHORT"] | None = None` (inferred from `BUY`→`LONG`, `SELL`→`SHORT` if omitted), `leverage: int = Field(default=25, ge=5, le=100)`, `margin_usdt: float | None = None`, `reduce_only: bool = False`, `take_profit_price: float | None = None`, `stop_loss_price: float | None = None`.
  - When `size_pct` is provided on an opening order, it specifies fraction of `available_cash_usdt` used as **isolated margin** (notional = `margin * leverage`).
- **`POST /api/v1/runs/{run_id}/positions/{symbol}/close`** *(New)*:
  - One-click market close of the open position on `symbol` (optional `size_pct: float = 1.0`), persists `Order`/`Trade`/`Position`/`EquitySnapshot`, and broadcasts WS events.
- **WebSocket Events**: Existing event types (`sim.order_update`, `sim.trade`, `sim.portfolio`, `agent.decision`) carry the enriched schemas seamlessly — no breaking WS protocol changes.

---

### 5.6 ML State Contract & Prompt Updates (`ml/`)

- **`ml/features/state_builder.py`**:
  - **Uniform Leveraged Prompt with Legacy-Action Tolerance (Builder Call):** All models receive the new leveraged scalping `SYSTEM_PROMPT` (`OPEN_LONG | OPEN_SHORT | CLOSE | HOLD`, optional `leverage`, `tp_pct`, `sl_pct`), keeping prompt + state compact (`<380` tokens total so Qwen3 CUDA Graph prefill remains fast). Sending the leveraged prompt uniformly lets `Qwen/Qwen3-0.6B` base trade Long + Short + Leverage immediately, while Section 5.3's legacy action mapper ensures that even if `sft-v1`/`dpo-v2` emit legacy `BUY`/`SELL` JSON, they still execute cleanly with zero crashes.
  - Accept optional `risk_config: Mapping[str, Any] | None = None` and `derivatives: Mapping[str, Any] | None = None` in `build_trading_state()`:
    - `portfolio` compact dict keeps `position_pct` (aliased to margin utilization `margin_pct`) and `unrealized_pnl_pct` (aliased to `roe_pct`) alongside `side`, `leverage`, `liq_dist_pct`, `bars_in_position`, `last_action` — preserving zero-crash compatibility with existing `ml/data/` helpers (`build_sft_dataset.py`, `export_sim_logs.py`) while giving the model full leveraged context.
    - `risk`: `{"managed": bool, "profile": str, "leverage": int}` (omitted if `None`).
    - `derivatives`: omitted when `None` (0 extra tokens today); structured extension hook for future `{"liq_heatmap_bias", "liq_clusters", "open_interest_chg_pct", "long_short_ratio", "spot_basis_bps"}`.
  - Keep `build_messages()` signature backward-compatible (`build_messages(state, system_prompt=...)`).
- **`ml/eval/backtest.py`, `ml/data/build_sft_dataset.py`, & `ml/data/export_sim_logs.py` (Crash-Safe Compatibility Only in This Phase):**
  - Update `parse_decision_json()` to accept both legacy (`BUY`/`SELL`/`HOLD`) and futures (`OPEN_LONG`/`OPEN_SHORT`/`CLOSE`/`HOLD`) actions plus optional `leverage`/`tp_pct`/`sl_pct`.
  - Use safe `.get()` defaults in `generate_grounded_reason()` and `export_sim_logs.py` so reading leveraged run rows never raises `KeyError`, and keep all existing M4/M5 tests green.
  - Show a concise note in `ModelModal.tsx` when selecting leveraged runs that full leveraged SFT/DPO retraining will be enabled once the derivatives dataset is integrated.

---

### 5.7 Frontend CEX UI Updates (`frontend/`)

1. **`PnlHeader.tsx`**:
   - Replace `"Spot Long-Only"` with `"Perp Isolated · 5x–100x"` and show a compact live badge for the run's active leverage & risk mode (e.g., `25x Balanced` or `AI Auto Risk`).
   - Update equity breakdown subtitle to `Avail ${cash} · Margin ${usedMargin}`.
2. **`AgentPanel.tsx` (`AgentControlsSection`)**:
   - Add a **Risk Control** panel (directly below Thinking Mode):
     - Header row with **Risk Control** switch (`ON = User Risk`, `OFF = AI Auto`).
     - When **ON**:
       - 5-step **Risk Slider** (`<input type="range" min={0} max={4} step={1} />` with accessible labels & color accent: Emerald `Safe 5x` → Sky `Moderate 15x` → Amber `Balanced 25x` → Orange `High Risk 50x` → Red `Extreme 100x`).
       - Fine-grained **Leverage** slider/stepper (`5x` to `100x`, synced when clicking a tier, customizable between tiers).
       - Compact 3-stat readout pill: `Max Margin 25% · TP +0.40% (+10% ROE) · SL -0.24% (-6% ROE)`.
     - When **OFF**:
       - Clear compact banner: `"AI decides leverage (5x–100x), margin size, and exits. Tick liquidation protection stays active."`
     - All changes sync immediately to `PATCH /api/v1/agent/config` when a run is active/paused, and feed into `Start Run` / `Reset`.
3. **`AgentPanel.tsx` (`ManualOrderSection`)**:
   - Header displays `Perp Isolated · 0.04% taker` (or `Limit · 0.02% maker`).
   - Replace `Buy / Sell` buttons with **`Open Long`** (green) / **`Open Short`** (red).
   - Add compact **Leverage selector** (`5x`, `15x`, `25x`, `50x`, `100x` chips + custom input, defaulting to the Risk Slider leverage).
   - Add optional **TP % / SL %** quick inputs (auto-prefilled from active Risk Slider when Risk Control is ON, clearable).
   - Order preview box shows: `Margin Cost`, `Notional (Lev × Margin)`, `Est. Qty`, and **`Est. Liq. Price`** (highlighted in amber/red).
   - If the active symbol already has an open position, show a quick **`Close <SIDE> <SYMBOL>`** action button.
4. **`ActivityTabs.tsx` (`Positions`, `Orders`, `Trades`, `Decisions`)**:
   - **Positions** table columns: `Pair`, `Side & Lev` (`LONG 25x` green / `SHORT 50x` red badge), `Qty / Notional`, `Margin`, `Entry`, `Mark`, `Liq. Price`, `TP / SL`, `Unrealized PnL (ROE %)`, `Action` (`Close` button calling `POST /runs/{id}/positions/{symbol}/close`).
   - **Orders / Trades / Decisions** tables: render `OPEN_LONG`, `OPEN_SHORT`, `CLOSE`, `TAKE_PROFIT`, `STOP_LOSS`, `LIQUIDATION` badges cleanly alongside leverage tags (`25x`).
5. **`tradingStore.ts` (`applyMarkPricesToPortfolio`)**:
   - Update client-side mark-to-market interpolation between WS portfolio ticks to use `direction * (mark - avg_entry_price) * qty`, `roe_pct = (uPnl / margin_used) * 100`, and `total_equity = cash_usdt + sum(max(0, margin_used + uPnl))` so live PnL ticks match the backend to the penny.

---

## 6. Decisions Left to the Builder

- Exact Tailwind styling, slider track gradient, and accessibility attributes for the Risk Slider (following `modern-web-guidance` best practices and existing CEX dark palette in `globals.css`).
- Exact helper decomposition inside `simulator.py`, `guardrails.py`, and `database.py` migration code.
- Adding comprehensive unit & integration tests covering: Long & Short PnL math, isolated margin liquidation floor, TP/SL/Liquidation tick priority order, Risk Control ON vs OFF guardrails, legacy `BUY`/`SELL` checkpoint compatibility, SQLite startup migration on an existing spot DB, and `PATCH /agent/config` live risk updates.
- Updating `AGENTS.md` (Rule #3) and `docs/` references after implementation.
