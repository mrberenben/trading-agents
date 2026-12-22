# Leveraged Perpetual Paper Trading (5x–100x) & Toggleable Risk Control Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the Trading Agents paper-trading simulator, guardrails, ML state contract, REST/WS API, and Next.js CEX UI from spot long-only to Long + Short isolated-margin USDT-M perpetual trading (5x–100x) with a toggleable UI Risk Control switch and 5-tier Risk Slider.

**Architecture:** Evolve `PaperSimulator` in-place to isolated-margin Long + Short accounting with tick-level Liquidation → Stop-Loss → Take-Profit triggers in `main.py`, additive non-destructive SQLite `ALTER TABLE` startup migrations in `init_db()`, dual-compatible action parsing (`OPEN_LONG`/`OPEN_SHORT`/`CLOSE`/`HOLD` plus legacy `BUY`/`SELL`) in `guardrails.py`, a compact leveraged + future-derivatives-ready state builder in `ml/`, and live-synced Risk Control + Risk Slider + Perp order/position UI in Next.js.

**Tech Stack:** Python 3.12 (`FastAPI`, `Pydantic v2`, `SQLAlchemy 2` async SQLite WAL, `pytest`, `ruff`), `ml` standalone package, Next.js App Router + TypeScript + Tailwind CSS + shadcn/ui (BaseUI) + Zustand (`pnpm`).

**Spec:** [2026-12-22-leveraged-perps-risk-slider-design.md](file:///d:/dev/trading-agent/docs/superpowers/specs/2026-12-22-leveraged-perps-risk-slider-design.md)

## Global Constraints
- **Simulation Only (`AGENTS.md` Rule #1):** Never integrate authenticated exchange trading APIs, API keys, or real orders. Use Binance public market-data-only endpoints + local paper engine only.
- **Deterministic Guardrails (`AGENTS.md` Rule #2):** Leverage clamped strictly to `[5, 100]`, margin caps, liquidation math, SL-before-liquidation bounds, and invalid-JSON fallback (`HOLD`) enforced in Python.
- **Windows 11 + CUDA Native (`AGENTS.md` Rule #4):** No Linux-only packages; use PowerShell 5.1 syntax (`;` + `$LASTEXITCODE`) and shared venv `d:\dev\trading-agent\.venv\Scripts\pytest.exe`.
- **Decoupled Packages:** `ml/` must never import from `backend/`; `backend/` imports inference/feature builders from `ml/`.
- **Locked Frontend Stack:** Next.js App Router, TypeScript, Tailwind CSS, shadcn/ui (BaseUI), KLineChart, Zustand, native WebSocket. Run `modern-web-guidance` checks before frontend UI edits.
- **Non-Destructive DB Migration:** Existing `data/trading_agent.db` spot runs must remain readable after startup `init_db()`.

## Review Focus
1. **100x custom leverage with SL wider than liquidation distance:** When Risk Control is ON and leverage is set to 100x (`mmr=0.004`, liq distance `0.60%`), `sl_price_pct` must be clamped to `<= 0.75 * ((1 / leverage) - mmr)` (`0.45%`) so SL always triggers before liquidation — pinned in Task 3.
2. **Extreme price gap beyond liquidation price (isolated margin floor):** If a candle gaps past `liquidation_price`, liquidation forfeits only `pos.margin_used` (`realized_pnl = -margin_used`, `cash_delta = 0`), leaving wallet `cash_usdt` untouched and never negative — pinned in Task 2.
3. **Live ↔ Replay switching & Replay seek with an open leveraged position:** Runs are isolated by `feed_mode` (`"live"` vs `"replay"`) so ticks from another feed never trigger liquidations/TP/SL, and Replay `seek` skips trigger evaluation on the synthetic jump — pinned in Task 5.
4. **Upgrading a pre-existing v1 spot SQLite database:** Running `init_db()` against a database with legacy v1 tables must add all new columns idempotently via `ALTER TABLE` and load old runs without error — pinned in Task 1.
5. **Legacy spot LoRA checkpoints (`sft-v1` / `dpo-v2`) under Risk Control OFF:** Raw JSON `{"action":"BUY","size_pct":0.3,"confidence":0.7,"reason":"..."}` omitting `leverage`/`tp_pct`/`sl_pct` must normalize cleanly to `OPEN_LONG` with default `leverage=20`, `tp_price_pct=None`, `sl_price_pct=None` — pinned in Task 3.

---

## File Map

| File | Responsibility |
| :--- | :--- |
| `backend/app/config.py` | Futures fee defaults (`taker=0.0004`, `maker=0.0002`), slippage (`2.0 bps`), `mmr=0.004`, `default_leverage=25` |
| `backend/app/schemas/trading.py` | `PositionSide`, `RiskProfile`, `RISK_PROFILES`, `get_risk_preset`, expanded `Action`/`OrderType`, perp request/response schemas |
| `backend/app/db/models.py` & `database.py` | Perp columns on `Run`/`Position`/`Order`/`Trade`/`Decision` + idempotent `_migrate_sqlite_schema()` |
| `backend/app/engine/simulator.py` | Isolated-margin Long/Short `PaperSimulator`, liquidation & TP/SL trigger matching, persistence helpers |
| `backend/app/engine/guardrails.py` | Dual-compatible action normalization, Risk Control ON vs OFF clamping, SL-before-liquidation clamp |
| `ml/features/state_builder.py` | Leveraged `SYSTEM_PROMPT`, extended `portfolio` (with legacy aliases), optional `risk` & `derivatives` hooks |
| `ml/eval/backtest.py`, `ml/data/build_sft_dataset.py`, `ml/data/export_sim_logs.py` | Crash-safe futures action parsing & `.get()` guards keeping M4/M5 tests green |
| `backend/app/runtime.py`, `main.py`, `engine/runner.py` | `feed_mode` isolation, post-seek skip flag, tick-level Liquidation/SL/TP persistence & WS broadcast, runner risk wiring |
| `backend/app/api/agent.py` & `runs.py` | Risk config on `/agent/start`, `/agent/reset`, `PATCH /agent/config`; leveraged `/runs/{id}/orders`; `POST /runs/{id}/positions/{symbol}/close` |
| `frontend/src/lib/types.ts`, `api.ts`, `store/tradingStore.ts` | Perp TS types, `closePosition` API/store action, Long/Short mark-to-market interpolation |
| `frontend/src/components/PnlHeader.tsx`, `AgentPanel.tsx`, `ActivityTabs.tsx`, `ModelModal.tsx` | Risk Control toggle + 5-tier Risk Slider + 5x–100x leverage + Open Long/Short manual panel + Perp Positions table with Close + retrain notice |
| `AGENTS.md` | Update Rule #3 to Leveraged Paper Perpetuals (v2, simulation-only) |

---

### Task 1: Risk Profiles, Schemas, Config, and SQLite Startup Migration

**Files:**
- Modify: `backend/app/config.py:39-44`
- Modify: `backend/app/schemas/trading.py:1-349`
- Modify: `backend/app/db/models.py:42-169`
- Modify: `backend/app/db/database.py:61-100`
- Test: `backend/tests/test_db.py`

**Interfaces:**
- Produces in `backend/app/config.py`: `settings.default_taker_fee_rate = 0.0004`, `settings.default_maker_fee_rate = 0.0002`, `settings.default_slippage_bps = 2.0`, `settings.default_maintenance_margin_rate = 0.004`, `settings.default_leverage = 25` (keep `default_fee_rate = 0.0004` alias).
- Produces in `backend/app/schemas/trading.py`:
  - `PositionSide(StrEnum)`: `FLAT`, `LONG`, `SHORT`
  - `RiskProfile(StrEnum)`: `SAFE`, `MODERATE`, `BALANCED`, `HIGH_RISK`, `EXTREME`
  - `RiskPreset(BaseModel)`: `profile`, `leverage`, `max_margin_pct`, `max_total_margin_pct`, `tp_price_pct`, `sl_price_pct`
  - `RISK_PROFILES: dict[RiskProfile, RiskPreset]` & `get_risk_preset(profile: RiskProfile | str) -> RiskPreset`
  - `Action(StrEnum)`: `OPEN_LONG`, `OPEN_SHORT`, `CLOSE`, `HOLD`, `BUY`, `SELL`
  - `OrderType(StrEnum)`: `MARKET`, `LIMIT`, `TAKE_PROFIT`, `STOP_LOSS`, `LIQUIDATION`
  - Updated `AgentIntent`, `GuardrailConfig`, `GuardrailDecision`, `PositionOut`, `PortfolioSummary`, `CreateRunRequest`, `PlaceOrderRequest`, `ClosePositionRequest`, `RunOut`, `OrderOut`, `TradeOut`, `DecisionOut`, `AgentStartRequest`, `AgentConfigUpdateRequest`.
- Produces in `backend/app/db/database.py`: `_migrate_sqlite_schema(sync_conn) -> None` invoked inside `init_db()`.

- [ ] **Step 1: Write failing migration & risk-preset tests in `backend/tests/test_db.py`**

```python
@pytest.mark.asyncio
async def test_init_db_migrates_legacy_spot_schema_without_losing_rows(tmp_path):
    db_file = tmp_path / "legacy_spot.db"
    # Create legacy v1 tables without perp columns and insert a legacy run + position
    import sqlite3
    conn = sqlite3.connect(db_file)
    conn.executescript("""
        CREATE TABLE model_versions (id INTEGER PRIMARY KEY, name TEXT UNIQUE, base_model TEXT, adapter_path TEXT, training_type TEXT, metrics_json TEXT, is_active BOOLEAN, created_at DATETIME);
        CREATE TABLE runs (id INTEGER PRIMARY KEY, symbol TEXT, timeframe TEXT, model_version_id INTEGER, thinking_enabled BOOLEAN, initial_capital FLOAT, status TEXT, started_at DATETIME, ended_at DATETIME);
        CREATE TABLE positions (run_id INTEGER, symbol TEXT, qty FLOAT, avg_entry_price FLOAT, updated_at DATETIME, PRIMARY KEY (run_id, symbol));
        CREATE TABLE orders (id INTEGER PRIMARY KEY, run_id INTEGER, symbol TEXT, side TEXT, order_type TEXT, status TEXT, requested_qty FLOAT, filled_qty FLOAT, limit_price FLOAT, avg_fill_price FLOAT, fee_usdt FLOAT, reject_reason TEXT, created_at DATETIME, filled_at DATETIME);
        CREATE TABLE trades (id INTEGER PRIMARY KEY, run_id INTEGER, order_id INTEGER, symbol TEXT, side TEXT, qty FLOAT, price FLOAT, fee_usdt FLOAT, realized_pnl FLOAT, executed_at DATETIME);
        CREATE TABLE decisions (id INTEGER PRIMARY KEY, run_id INTEGER, symbol TEXT, timestamp DATETIME, state_json TEXT, prompt_text TEXT, thinking_text TEXT, raw_output TEXT, action TEXT, size_pct FLOAT, confidence FLOAT, valid_json BOOLEAN, latency_ms FLOAT, executed_order_id INTEGER);
        INSERT INTO runs (id, symbol, timeframe, thinking_enabled, initial_capital, status, started_at) VALUES (1, 'BTCUSDT', '1m', 0, 10000.0, 'STOPPED', '2026-01-01 00:00:00');
        INSERT INTO positions (run_id, symbol, qty, avg_entry_price, updated_at) VALUES (1, 'BTCUSDT', 0.1, 60000.0, '2026-01-01 00:00:00');
    """)
    conn.commit()
    conn.close()

    eng, sf = create_engine_and_sessionmaker(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    await init_db(target_engine=eng, session_factory=sf, sync_adapters=False)
    async with sf() as session:
        run = await session.get(Run, 1)
        pos = await session.get(Position, (1, "BTCUSDT"))
        assert run is not None
        assert run.feed_mode == "live"
        assert run.risk_control_enabled is True
        assert run.risk_profile == "BALANCED"
        assert run.leverage == 25
        assert pos is not None
        assert pos.side == "LONG"
        assert pos.leverage == 1
        assert pos.margin_used == 0.0
    await eng.dispose()


def test_risk_profile_presets_respect_liquidation_safety():
    from app.schemas.trading import RISK_PROFILES, RiskProfile
    mmr = 0.004
    assert RISK_PROFILES[RiskProfile.SAFE].leverage == 5
    assert RISK_PROFILES[RiskProfile.MODERATE].leverage == 15
    assert RISK_PROFILES[RiskProfile.BALANCED].leverage == 25
    assert RISK_PROFILES[RiskProfile.HIGH_RISK].leverage == 50
    assert RISK_PROFILES[RiskProfile.EXTREME].leverage == 100
    for preset in RISK_PROFILES.values():
        liq_dist_pct = ((1.0 / preset.leverage) - mmr) * 100.0
        assert preset.sl_price_pct < liq_dist_pct
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\dev\trading-agent\backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_db.py -v`
Expected: FAIL (missing `RiskProfile`, `RISK_PROFILES`, `Run.leverage`, migration).

- [ ] **Step 3: Update `backend/app/config.py`, `backend/app/schemas/trading.py`, `backend/app/db/models.py`, and `backend/app/db/database.py`**

- In `config.py`: set `default_fee_rate=0.0004`, `default_taker_fee_rate=0.0004`, `default_maker_fee_rate=0.0002`, `default_slippage_bps=2.0`, `default_maintenance_margin_rate=0.004`, `default_leverage=25`.
- In `schemas/trading.py`: define exact enums, `RISK_PROFILES` matching Section 5.1 table (`SAFE 5x/15%/40%/0.80/0.50`, `MODERATE 15x/20%/50%/0.40/0.27`, `BALANCED 25x/25%/60%/0.40/0.24`, `HIGH_RISK 50x/30%/75%/0.30/0.20`, `EXTREME 100x/35%/85%/0.25/0.15`), `get_risk_preset()`, `ClosePositionRequest(size_pct: float = Field(default=1.0, gt=0.0, le=1.0))`, and add perp fields to `PositionOut`, `PortfolioSummary`, `RunOut`, `OrderOut`, `TradeOut`, `DecisionOut`, `AgentStartRequest`, `AgentConfigUpdateRequest`, `PlaceOrderRequest`, `CreateRunRequest` (all with backward-compatible defaults).
- In `db/models.py`: add columns from Spec Section 5.4 (`Run.feed_mode`, `risk_control_enabled`, `risk_profile`, `leverage`, `tp_price_pct`, `sl_price_pct`; `Position.side`, `leverage`, `margin_used`, `liquidation_price`, `take_profit_price`, `stop_loss_price`; `Order.position_side`, `leverage`, `reduce_only`; `Trade.position_side`, `leverage`, `margin_released`; `Decision.leverage`, `tp_pct`, `sl_pct`).
- In `db/database.py`: implement `_migrate_sqlite_schema(sync_conn)` checking `PRAGMA table_info(table)` for each of the 5 tables and issuing `ALTER TABLE <table> ADD COLUMN <col> <sql_def>` only when missing; call `await conn.run_sync(_migrate_sqlite_schema)` immediately after `Base.metadata.create_all` in `init_db()`.

- [ ] **Step 4: Run tests to verify pass**

Run: `cd d:\dev\trading-agent\backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_db.py -v`
Expected: All tests in `test_db.py` PASS.

- [ ] **Step 5: Commit**

```powershell
git add backend/app/config.py backend/app/schemas/trading.py backend/app/db/models.py backend/app/db/database.py backend/tests/test_db.py
git commit -m "feat(backend): add leveraged perp schemas, risk profiles, and sqlite migration"
```

---

### Task 2: Isolated-Margin Long + Short Perpetual Simulator (`PaperSimulator`)

**Files:**
- Modify: `backend/app/engine/simulator.py:1-1008`
- Test: `backend/tests/test_simulator.py`

**Interfaces:**
- Consumes: `PositionSide`, `Action`, `OrderSide`, `OrderType`, `OrderStatus`, `PositionOut`, `PortfolioSummary` from Task 1.
- Produces in `backend/app/engine/simulator.py`:
  - `PositionState(symbol, side=PositionSide.FLAT, qty=0.0, avg_entry_price=0.0, leverage=1, margin_used=0.0, liquidation_price=None, take_profit_price=None, stop_loss_price=None)`
  - `OpenOrderState(order_id, symbol, side, limit_price, qty, reserved_cash=0.0, reserved_qty=0.0, position_side=None, leverage=1, reduce_only=False, take_profit_price=None, stop_loss_price=None, created_at=None)`
  - `FillResult(..., position_side: PositionSide | None = None, leverage: int = 1, reduce_only: bool = False, margin_released: float = 0.0)`
  - `PaperSimulator.__init__(..., fee_rate=0.0004, maker_fee_rate=0.0002, slippage_bps=2.0, maintenance_margin_rate=0.004, feed_mode="live")`
  - `compute_liquidation_price(side: PositionSide, entry_price: float, leverage: int, mmr: float = 0.004) -> float`
  - `PaperSimulator.open_position(symbol, side: PositionSide, price, margin_usdt, leverage, filters=None, take_profit_price=None, stop_loss_price=None, order_type=OrderType.MARKET, timestamp=None) -> FillResult`
  - `PaperSimulator.close_position(symbol, price, qty=None, size_pct=1.0, filters=None, order_type=OrderType.MARKET, apply_slippage=True, timestamp=None) -> FillResult`
  - `PaperSimulator.check_position_triggers(symbol, mark_price, low_price=None, high_price=None, timestamp=None) -> list[FillResult]` (priority: `LIQUIDATION` > `STOP_LOSS` > `TAKE_PROFIT`)
  - `PaperSimulator.execute_action(action, size_pct, bid_price, ask_price, symbol=None, leverage=25, tp_price_pct=None, sl_price_pct=None, filters=None, timestamp=None) -> FillResult | None`
  - Updated `prepare_limit_order`, `register_open_order`, `match_open_orders`, `persist_fill`, `persist_limit_fill`.

- [ ] **Step 1: Write failing perp simulator tests in `backend/tests/test_simulator.py`**

Add tests covering every formula and Review Focus #2:
```python
def test_open_and_close_long_short_isolated_margin_exact_pnl():
    # Open 25x LONG with $1,000 margin at $50,000 (0 slippage, 0.04% taker fee)
    # Verify margin_allocated + open_fee == 1000, qty == (margin_allocated * 25) / 50000
    # Verify unrealized PnL & ROE% at $50,500 (+1% price => ~+25% ROE)
    # Close LONG at $50,500 => verify exact cash_usdt, realized_pnl, flat state
    # Open 50x SHORT at $50,000, mark drops to $49,500 (+1% favorable => ~+50% ROE)
    # Close SHORT => verify positive realized_pnl and flat state

def test_liquidation_trigger_forfeits_isolated_margin_and_never_makes_cash_negative():
    # Start with $10,000, open 100x LONG with $1,000 margin at $100,000
    # liq_price = 100_000 * (1 - 0.01 + 0.004) = 99_400
    # Simulate extreme gap candle low=90_000 (Review Focus #2)
    # check_position_triggers returns LIQUIDATION fill, realized_pnl == -margin_used
    # Remaining cash_usdt == ~9_000 (untouched wallet balance, strictly >= 0), position FLAT

def test_tick_trigger_priority_liquidation_over_sl_over_tp():
    # Open 50x LONG with SL and TP; candle spanning low <= liq_price and high >= tp_price
    # Assert LIQUIDATION fires; separate test with low <= sl_price and high >= tp_price asserts STOP_LOSS fires;
    # separate test with high >= tp_price and low > sl_price asserts TAKE_PROFIT fires.

def test_opposite_side_open_rejected_and_resting_perp_limit_fills_with_maker_fee():
    # Open LONG, then call open_position(SHORT) => REJECTED("opposite_position_open")
    # Place resting LIMIT OPEN_SHORT when FLAT, cross high >= limit_price => fills with maker_fee_rate (0.02%)
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\dev\trading-agent\backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_simulator.py -v`
Expected: FAIL (missing `open_position`, `close_position`, `check_position_triggers`).

- [ ] **Step 3: Implement isolated-margin Long + Short `PaperSimulator` in `backend/app/engine/simulator.py`**

Implement the exact Section 5.2 equations:
- `compute_liquidation_price(side, entry_price, leverage, mmr)`: LONG `entry * (1 - 1/L + mmr)`, SHORT `entry * (1 + 1/L - mmr)`.
- `open_position()` & `close_position()` with `floor_qty_to_step`, `round_price_to_tick`, isolated margin floor `net_return = max(0.0, released_margin + gross_pnl - close_fee)`, same-side weighted-avg addition, and `opposite_position_open` rejection.
- Keep thin backward-compatible wrappers `execute_market_buy` / `execute_market_sell` delegating to `open_position(LONG, leverage=1)` / `close_position` (or update existing spot tests if appropriate — better: keep `execute_market_buy(..., leverage=1)` / `execute_market_sell` working so existing spot-style unit tests keep passing while new tests verify 5x–100x perps!).
- `check_position_triggers()` enforcing `LIQUIDATION` > `STOP_LOSS` > `TAKE_PROFIT`, returning `[FillResult]` and resetting position to `FLAT`.
- `get_portfolio_summary()` populating `side`, `leverage`, `margin_used`, `notional_value`, `liquidation_price`, `take_profit_price`, `stop_loss_price`, `roe_pct`, `used_margin_usdt`, `total_notional_usdt`, and `holdings_value = sum(max(0.0, margin_used + uPnl))` so `cash_usdt + holdings_value == total_equity`.
- `persist_fill()` and `persist_limit_fill()` persisting the new `Order`, `Trade`, and `Position` columns.

- [ ] **Step 4: Run tests to verify pass**

Run: `cd d:\dev\trading-agent\backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_simulator.py -v`
Expected: All tests in `test_simulator.py` PASS.

- [ ] **Step 5: Commit**

```powershell
git add backend/app/engine/simulator.py backend/tests/test_simulator.py
git commit -m "feat(engine): upgrade PaperSimulator to isolated-margin Long+Short perpetuals"
```

---

### Task 3: Leveraged Guardrails & Dual-Compatible Action Parsing

**Files:**
- Modify: `backend/app/engine/guardrails.py:1-255`
- Test: `backend/tests/test_guardrails.py`

**Interfaces:**
- Consumes: `Action`, `PositionSide`, `RiskProfile`, `RISK_PROFILES`, `get_risk_preset`, `AgentIntent`, `GuardrailConfig`, `GuardrailDecision`, `PortfolioSummary` from Task 1.
- Produces in `backend/app/engine/guardrails.py`:
  - `normalize_action(raw_action: str, current_side: PositionSide) -> Action` (implements Section 5.3 table)
  - `clamp_sl_before_liquidation(sl_price_pct: float | None, leverage: int, mmr: float = 0.004) -> float | None`
  - `evaluate_guardrails(raw_output, portfolio, config=None, bars_since_last_trade=None, last_trade_action=None, symbol_filters=None) -> GuardrailDecision` supporting `config.risk_control_enabled`, `config.risk_profile`, `config.leverage`, `config.tp_price_pct`, `config.sl_price_pct`.

- [ ] **Step 1: Write failing guardrail tests in `backend/tests/test_guardrails.py`**

Add tests pinning Review Focus #1 and #5 plus Risk Control ON/OFF:
```python
def test_risk_control_on_overrides_llm_leverage_margin_and_clamps_sl_before_liquidation():
    # Risk Control ON, EXTREME profile, leverage=100, user custom sl_price_pct=0.90 (wider than 0.60% liq dist!)
    # LLM asks for OPEN_LONG size_pct=0.80, leverage=10, tp_pct=2.0, sl_pct=1.0
    # Assert decision.leverage == 100, decision.size_pct <= 0.35 (EXTREME max_margin_pct),
    # decision.sl_price_pct == pytest.approx(0.45, abs=1e-4) (0.75 * (1% - 0.4%)) — Review Focus #1

def test_risk_control_off_lets_ai_choose_leverage_and_handles_legacy_checkpoint_buy_sell():
    # Risk Control OFF; legacy checkpoint outputs {"action":"BUY","size_pct":0.3,"confidence":0.8,"reason":"bounce"}
    # While FLAT => normalized to OPEN_LONG, leverage=20 (default), tp_price_pct=None, sl_price_pct=None — Review Focus #5
    # While LONG and legacy outputs SELL => normalized to CLOSE (size_pct=1.0)
    # While FLAT and legacy outputs SELL => normalized to OPEN_SHORT, leverage=20
    # When AI outputs OPEN_SHORT with leverage=150 => clamped to 100; leverage=2 => clamped to 5

def test_opposite_side_ai_action_translates_to_close_and_cooldown_never_blocks_close():
    # Holding LONG with bars_since_last_trade=0, cooldown_bars=1:
    # AI outputs OPEN_SHORT => translates cleanly to CLOSE (100%), not blocked by cooldown
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\dev\trading-agent\backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_guardrails.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement leveraged guardrails in `backend/app/engine/guardrails.py`**

- Parse `AgentIntent` accepting `OPEN_LONG`, `OPEN_SHORT`, `CLOSE`, `HOLD`, `BUY`, `SELL` and optional `leverage`, `tp_pct`, `sl_pct`.
- Implement `normalize_action()` per Section 5.3 table (including translating `OPEN_SHORT` while `LONG` → `CLOSE` and `OPEN_LONG` while `SHORT` → `CLOSE` for clean 1-order-per-decision attribution).
- Enforce Risk Control ON (tier leverage/margin caps + auto TP/SL + `clamp_sl_before_liquidation`) vs Risk Control OFF (AI controls leverage clamped `[5, 100]` defaulting to `20`, margin clamped `[0.05, 0.90]`, total margin `<= 0.95`, optional `tp_pct`/`sl_pct` with `clamp_sl_before_liquidation` if SL provided).
- Never block `CLOSE` via cooldown; default `GuardrailConfig.cooldown_bars = 0`.

- [ ] **Step 4: Run tests to verify pass**

Run: `cd d:\dev\trading-agent\backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_guardrails.py -v`
Expected: All tests in `test_guardrails.py` PASS.

- [ ] **Step 5: Commit**

```powershell
git add backend/app/engine/guardrails.py backend/tests/test_guardrails.py
git commit -m "feat(guardrails): add leveraged risk control modes and dual-compatible action parsing"
```

---

### Task 4: ML State Builder, Leveraged Prompt, & Crash-Safe ML Compatibility

**Files:**
- Modify: `ml/features/state_builder.py:1-90`
- Modify: `ml/eval/backtest.py:106-165`
- Modify: `ml/data/build_sft_dataset.py` (safe `.get()` in `generate_grounded_reason`)
- Modify: `ml/data/export_sim_logs.py` (safe `.get()` & futures action handling)
- Test: `ml/tests/test_indicators.py`, `ml/tests/test_backtest.py`, `ml/tests/test_retraining.py`

**Interfaces:**
- Produces in `ml/features/state_builder.py`:
  - `SYSTEM_PROMPT` (leveraged Long + Short scalping contract)
  - `build_trading_state(symbol, timeframe, candles, portfolio=None, bids=None, asks=None, recent_bars=3, current_price=None, risk_config=None, derivatives=None) -> dict[str, Any]`
  - `build_messages(state, system_prompt=SYSTEM_PROMPT) -> list[dict[str, str]]`
- Produces in `ml/eval/backtest.py`: `parse_decision_json(raw_output)` recognizing `BUY`, `SELL`, `HOLD`, `OPEN_LONG`, `OPEN_SHORT`, `CLOSE` + optional `leverage`, `tp_pct`, `sl_pct`.

- [ ] **Step 1: Write failing ML tests in `ml/tests/test_indicators.py` and `ml/tests/test_backtest.py`**

```python
def test_build_trading_state_leveraged_portfolio_risk_and_optional_derivatives():
    state = build_trading_state(
        symbol="BTCUSDT",
        timeframe="1m",
        candles=sample_candles,
        portfolio={
            "cash_pct": 0.75, "position_pct": 0.25, "side": "LONG",
            "leverage": 25, "unrealized_pnl_pct": 8.5, "liq_dist_pct": 3.6,
            "bars_in_position": 2, "last_action": "OPEN_LONG",
        },
        risk_config={"managed": True, "profile": "BALANCED", "leverage": 25},
        derivatives=None,
    )
    assert "derivatives" not in state
    assert state["portfolio"]["side"] == "LONG"
    assert state["portfolio"]["leverage"] == 25
    assert state["portfolio"]["position_pct"] == 0.25
    assert state["risk"]["managed"] is True
    assert estimate_token_count(serialize_state(state)) < 380

    state_with_deriv = build_trading_state(
        symbol="BTCUSDT", timeframe="1m", candles=sample_candles,
        derivatives={"liq_heatmap_bias": 0.62, "open_interest_chg_pct": 1.4},
    )
    assert state_with_deriv["derivatives"]["liq_heatmap_bias"] == 0.62

def test_parse_decision_json_accepts_futures_and_legacy_actions():
    parsed, valid, err = parse_decision_json(
        '{"action":"OPEN_SHORT","size_pct":0.25,"leverage":50,"tp_pct":0.3,"sl_pct":0.2,"confidence":0.8,"reason":"rejection"}'
    )
    assert valid is True and err is None
    assert parsed["action"] == "OPEN_SHORT" and parsed["leverage"] == 50
```

- [ ] **Step 2: Run ML tests to verify failure**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_indicators.py tests/test_backtest.py -v`
Expected: FAIL.

- [ ] **Step 3: Update `ml/features/state_builder.py`, `ml/eval/backtest.py`, `ml/data/build_sft_dataset.py`, and `ml/data/export_sim_logs.py`**

- Update `SYSTEM_PROMPT` in `state_builder.py` for leveraged Long/Short scalping (`OPEN_LONG | OPEN_SHORT | CLOSE | HOLD`, optional `leverage`, `tp_pct`, `sl_pct`).
- Extend `build_trading_state()` with `side`, `leverage`, `liq_dist_pct`, `position_pct` (aliased from `margin_pct` if passed), `unrealized_pnl_pct` (aliased from `roe_pct` if passed), optional `risk`, and optional `derivatives` (omitted when `None`).
- Update `parse_decision_json()` in `ml/eval/backtest.py` and safe `.get()` reads in `build_sft_dataset.py` & `export_sim_logs.py` so leveraged state/decision rows never raise `KeyError`.

- [ ] **Step 4: Run full ML test suite & ruff**

Run: `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe -q; if ($LASTEXITCODE -eq 0) { d:\dev\trading-agent\.venv\Scripts\ruff.exe check . }`
Expected: All ML tests PASS and ruff reports `All checks passed!`.

- [ ] **Step 5: Commit**

```powershell
git add ml/features/state_builder.py ml/eval/backtest.py ml/data/build_sft_dataset.py ml/data/export_sim_logs.py ml/tests/
git commit -m "feat(ml): add leveraged state contract, derivatives hook, and crash-safe parsing"
```

---

### Task 5: Runtime, Tick-Level Liquidation/TP/SL, AgentRunner, and REST/WS API

**Files:**
- Modify: `backend/app/runtime.py:28-237`
- Modify: `backend/app/main.py:69-185`
- Modify: `backend/app/engine/runner.py:249-425`
- Modify: `backend/app/api/agent.py:75-372`
- Modify: `backend/app/api/runs.py:94-292`, `415-494`
- Test: `backend/tests/test_api_and_ws.py`, `backend/tests/test_agent_runner.py`, `backend/tests/test_replay.py`

**Interfaces:**
- Consumes: Task 1 schemas/DB, Task 2 `PaperSimulator`, Task 3 `evaluate_guardrails`, Task 4 `build_trading_state`.
- Produces:
  - `POST /api/v1/agent/start` & `/reset` accepting `risk_control_enabled`, `risk_profile`, `leverage`, `tp_price_pct`, `sl_price_pct` and tagging `Run.feed_mode = runtime.market_mode`.
  - `PATCH /api/v1/agent/config` updating live risk fields (`risk_control_enabled`, `risk_profile`, `leverage`, `tp_price_pct`, `sl_price_pct`) on the active `Run` row without restart.
  - `POST /api/v1/runs/{run_id}/orders` supporting `position_side`, `leverage`, `margin_usdt`, `reduce_only`, `take_profit_price`, `stop_loss_price`.
  - `POST /api/v1/runs/{run_id}/positions/{symbol}/close` for one-click position close.
  - `AppRuntime.run_statuses: dict[int, str]` & `AppRuntime.skip_trigger_once: set[int]` for `feed_mode` isolation, `PAUSED` tick exposure, `STOPPED` eviction, and Replay `seek` jump protection.

- [ ] **Step 1: Write failing API, Runner, and Feed-Isolation tests**

Add tests in `backend/tests/test_api_and_ws.py`, `backend/tests/test_agent_runner.py`, and `backend/tests/test_replay.py`:
```python
def test_manual_leveraged_long_short_and_close_endpoint():
    # Create run, POST /runs/{id}/orders (BUY/LONG, leverage=25, size_pct=0.2, take_profit_price, stop_loss_price)
    # Verify OrderOut.leverage == 25, PortfolioSummary.positions[0].side == "LONG", liquidation_price > 0
    # POST /runs/{id}/positions/BTCUSDT/close => returns FILLED order, position now empty

def test_live_patch_agent_config_updates_risk_slider_and_toggle():
    # Start run with risk_control_enabled=True, risk_profile="BALANCED", leverage=25
    # PATCH /agent/config with risk_profile="HIGH_RISK", leverage=50 => RunOut reflects HIGH_RISK & 50
    # PATCH /agent/config with risk_control_enabled=False => RunOut reflects risk_control_enabled=False

def test_feed_mode_isolation_and_replay_seek_prevent_false_liquidation():
    # Open 50x LONG in a "live" run; switch provider to "replay" with huge price drop => live run NOT liquidated (Review Focus #3)
    # In replay run with open 50x LONG, call control_replay(action="seek", preset="start") => next tick does NOT falsely liquidate
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cd d:\dev\trading-agent\backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_api_and_ws.py tests/test_agent_runner.py tests/test_replay.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement runtime, tick trigger wiring, runner, and REST endpoints**

- `runtime.py`: rehydrate perp `Position` fields (`side`, `leverage`, `margin_used`, `liquidation_price`, `take_profit_price`, `stop_loss_price`), `feed_mode`, `Order` perp metadata, and closed trade count (`margin_released > 0 or side == "SELL"`); on `control_replay(action="seek")`, mark active replay simulator IDs in `self.skip_trigger_once`.
- `main.py`: in `_on_market_event`, skip simulators where `sim.feed_mode != runtime.market_mode` or run is `STOPPED`; if `sim.run_id in runtime.skip_trigger_once`, consume the flag and update mark price without firing Liquidation/TP/SL on the synthetic seek jump; otherwise run `sim.check_position_triggers(...)` (and `match_open_orders(...)`) under `limit_match_lock`, persist each trigger via `persist_fill`, and broadcast `sim.order_update`, `sim.trade`, `sim.portfolio`.
- `runner.py`: build `GuardrailConfig` from the active `Run`'s `risk_control_enabled`, `risk_profile`, `leverage`, `tp_price_pct`, `sl_price_pct`; pass leveraged `portfolio_context` + `risk_config` into `build_trading_state`; pass `leverage`, `tp_price_pct`, `sl_price_pct` to `sim.execute_action`; persist `Decision.leverage`, `tp_pct`, `sl_pct`.
- `agent.py` & `runs.py`: wire risk fields into `/agent/start`, `/agent/reset`, `PATCH /agent/config`, evict stopped simulators from `runtime.simulators` on `/agent/stop`; upgrade `POST /runs/{run_id}/orders` to leveraged `open_position`/`close_position`/`prepare_limit_order`; add `POST /runs/{run_id}/positions/{symbol}/close`; include `leverage` & `position_side` in `/runs/{run_id}/export`.

- [ ] **Step 4: Run full backend test suite & ruff**

Run: `cd d:\dev\trading-agent\backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe -q; if ($LASTEXITCODE -eq 0) { d:\dev\trading-agent\.venv\Scripts\ruff.exe check . }`
Expected: All backend tests PASS and ruff reports `All checks passed!`.

- [ ] **Step 5: Commit**

```powershell
git add backend/app/ backend/tests/
git commit -m "feat(api): wire leveraged triggers, feed isolation, risk config, and close endpoint"
```

---

### Task 6: Frontend Types, Store, Risk Slider, Perp Order Panel, and Positions UI

**Files:**
- Modify: `frontend/src/lib/types.ts`
- Modify: `frontend/src/lib/api.ts`
- Modify: `frontend/src/store/tradingStore.ts`
- Modify: `frontend/src/components/PnlHeader.tsx`
- Modify: `frontend/src/components/AgentPanel.tsx`
- Modify: `frontend/src/components/ActivityTabs.tsx`
- Modify: `frontend/src/components/ModelModal.tsx`

**Interfaces:**
- Consumes: Task 5 REST/WS contracts (`PATCH /agent/config`, `POST /agent/start`, `POST /runs/{id}/orders`, `POST /runs/{id}/positions/{symbol}/close`, enriched `PortfolioSummary`/`PositionOut`/`RunOut`/`OrderOut`/`TradeOut`/`DecisionOut`).
- Produces:
  - `RISK_TIERS` constant matching Spec Section 5.1 (`SAFE 5x`, `MODERATE 15x`, `BALANCED 25x`, `HIGH_RISK 50x`, `EXTREME 100x`).
  - `api.closePosition(runId, symbol, sizePct?)` and `useTradingStore().closePosition(symbol)`.
  - Risk Control toggle + 5-step Risk Slider + fine `5x–100x` leverage control in `AgentPanel.tsx`.
  - Leveraged `Open Long` / `Open Short` + Est. Liq. Price manual order panel in `AgentPanel.tsx`.
  - Leveraged `Positions` table with `Side & Lev`, `Margin`, `Liq. Price`, `TP / SL`, `PnL (ROE %)`, and `Close` button in `ActivityTabs.tsx`.

- [ ] **Step 1: Consult `modern-web-guidance` skill before writing HTML/CSS/client JS**

Read `C:\Users\eren\.gemini\config\plugins\modern-web-guidance-plugin\skills\modern-web-guidance\SKILL.md` for accessible range slider & form controls best practices.

- [ ] **Step 2: Update `types.ts`, `api.ts`, and `tradingStore.ts`**

- Add `PositionSide`, `RiskProfile`, `RISK_TIERS`, `ClosePositionRequest`, and new fields on `PositionOut`, `PortfolioSummary`, `RunOut`, `OrderOut`, `TradeOut`, `DecisionOut`, `AgentStartRequest`, `AgentConfigUpdateRequest`, `PlaceOrderRequest`.
- Add `api.closePosition(runId, symbol, sizePct = 1.0)` in `api.ts`.
- Update `applyMarkPricesToPortfolio` in `tradingStore.ts` for directional Long/Short PnL (`dir * (mark - avg_entry_price) * qty`), `roe_pct`, and `total_equity = cash_usdt + sum(max(0, margin_used + uPnl))`; add `closePosition(symbol)` action + `closingSymbol: string | null` loading state.

- [ ] **Step 3: Update `PnlHeader.tsx`, `AgentPanel.tsx`, `ActivityTabs.tsx`, and `ModelModal.tsx`**

- `PnlHeader.tsx`: `"Perp Isolated · 5x–100x"`, active leverage/risk-mode badge (`25x Balanced` or `AI Auto Risk`), equity subtitle `Avail ${cash} · Margin ${usedMargin}`.
- `AgentPanel.tsx` (`AgentControlsSection`): add **Risk Control** card with `Switch` (`ON = User Risk` / `OFF = AI Auto`), accessible 5-step **Risk Slider** (`Safe 5x` → `Extreme 100x`) with dynamic color accent, fine `5x–100x` leverage input/slider, live readout (`Max Margin · TP · SL`), syncing immediately via `updateAgentConfig` (using derived server-synced state without `set-state-in-effect`).
- `AgentPanel.tsx` (`ManualOrderSection`): `Open Long` / `Open Short` toggle, leverage chips (`5x`, `15x`, `25x`, `50x`, `100x`) + custom `5..100` input pre-filled from Risk Slider, optional TP % / SL % inputs, preview showing `Margin Cost`, `Notional`, `Est. Qty`, and `Est. Liq. Price`, plus quick `Close <SIDE> <SYMBOL>` button when a position is open.
- `ActivityTabs.tsx`: update `Positions` table with `Side & Lev`, `Qty / Notional`, `Margin`, `Entry`, `Mark`, `Liq. Price`, `TP / SL`, `Unrealized PnL (ROE %)`, and `Close` button; render `OPEN_LONG`, `OPEN_SHORT`, `CLOSE`, `TAKE_PROFIT`, `STOP_LOSS`, `LIQUIDATION` badges and leverage pills in `Orders`, `Trades`, and `Decisions`.
- `ModelModal.tsx`: show concise info banner in Retrain tab noting leveraged SFT/DPO retraining unlocks once derivatives training data is added.

- [ ] **Step 4: Lint and production build frontend**

Run: `cd d:\dev\trading-agent\frontend; pnpm run lint; if ($LASTEXITCODE -eq 0) { pnpm run build }`
Expected: 0 lint errors, 0 warnings, production Next.js build succeeds cleanly.

- [ ] **Step 5: Commit**

```powershell
git add frontend/src/
git commit -m "feat(frontend): add risk control toggle, 5x-100x risk slider, and leveraged perp UI"
```

---

### Task 7: Documentation Update & End-to-End Verification

**Files:**
- Modify: `AGENTS.md` (Rule #3)

- [ ] **Step 1: Update `AGENTS.md` Rule #3**

Update Rule #3 from "Spot-Only in v1" to:
`3. **Leveraged Paper Perpetuals (v2)**: Long + Short isolated-margin simulation (5x–100x, USDT-margined), strictly simulated with no real exchange trading APIs.`

- [ ] **Step 2: Run full test & lint sweep across all 3 packages**

Run:
- `cd d:\dev\trading-agent\backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe -q; d:\dev\trading-agent\.venv\Scripts\ruff.exe check .`
- `cd d:\dev\trading-agent\ml; d:\dev\trading-agent\.venv\Scripts\pytest.exe -q; d:\dev\trading-agent\.venv\Scripts\ruff.exe check .`
- `cd d:\dev\trading-agent\frontend; pnpm run lint; pnpm run build`
Expected: 100% passing across backend, ml, and frontend with zero lint errors.

- [ ] **Step 3: Live browser verification**

Start backend (`uvicorn app.main:app --port 8000`) and frontend (`pnpm run dev`) temporarily, delegate to the `browser` subagent to open `http://localhost:3000`, verify:
1. Header shows `Perp Isolated · 5x–100x`.
2. Risk Control toggle switches cleanly between User Risk (showing 5-tier Risk Slider + 5x–100x leverage + TP/SL readout) and AI Auto Risk.
3. Moving Risk Slider updates leverage & TP/SL readout live.
4. Placing a manual `Open Long` (e.g., 25x) and `Open Short` (after closing) displays `LONG 25x` / `SHORT`, `Margin`, `Liq. Price`, `TP / SL`, `Unrealized PnL (ROE %)`, and one-click `Close` closes the position cleanly with realized PnL.
Stop the temporary servers afterward.

- [ ] **Step 4: Commit**

```powershell
git add AGENTS.md
git commit -m "docs: update AGENTS.md Rule 3 for v2 leveraged paper perpetuals"
```
