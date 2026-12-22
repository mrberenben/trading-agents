# Vercel-Inspired shadcn/ui Workstation & Real-Time AI Activity Stream — Design Spec

**Date:** 2026-12-22  
**Status:** Approved  
**Scope:** Full frontend UI redesign on official `shadcn/ui` (Base UI + Tailwind v4 CSS variables) + minimal additive backend `agent.status` WebSocket lifecycle event.

---

## 1. Intent & Why

The current frontend looks noisy and "AI-slop"-heavy: muddy blue-slate Binance-clone surfaces (`#0b0e14`, `#11161f`, `#171e2b`), five competing accent colors (`#f0b90b` yellow, `sky-400` cyan, orange, neon green, neon red), hand-rolled pseudo-UI primitives without an actual `shadcn/ui` installation, arbitrary Tailwind hex classes scattered across every component, and a cramped 4-column workstation where the right rail stacks 1,000+ lines of AI config, risk sliders, and manual trading controls vertically.

More importantly, when the autonomous trading agent is running, the user cannot *feel* it working in real time — decisions appear silently inside a hidden bottom table tab, and there is no live feedback while the model is analyzing market state or generating reasoning.

This redesign replaces the entire UI with a fresh, restrained **Vercel / Geist-inspired** design system built on **official `shadcn/ui` (Base UI + Tailwind v4)** using **strictly semantic CSS-variable utility classes**, and elevates the autonomous agent to a first-class, real-time **AI Activity & Thinking Stream** on the left side of the workstation.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Official `shadcn/ui` Setup (`base-nova`)**: Initialize `frontend/components.json` via the official `shadcn` CLI (`style: "base-nova"`, `baseColor: "neutral"`, `cssVariables: true`, `@base-ui/react`) and replace all hand-rolled UI elements (buttons, badges, inputs, selects, switches, sliders, tabs, modals, tables, checkboxes, alerts, dropdowns, collapsibles, separators) with real `shadcn/ui` components in `frontend/src/components/ui/`.
2. **Strict CSS-Variable-Only Styling**: Every component className uses semantic CSS-variable Tailwind utilities (`bg-background`, `text-foreground`, `bg-card`, `text-card-foreground`, `bg-muted`, `text-muted-foreground`, `border-border`, `bg-primary`, `text-primary-foreground`, `text-positive`, `bg-positive/10`, `text-negative`, `text-warning`, `text-info`, etc.). **Zero** arbitrary hex color classes (`text-[#...]`, `bg-[#...]`, `border-[#...]`) and **zero** raw Tailwind color palette utilities (`amber-*`, `sky-*`, `emerald-*`, `rose-*`, `zinc-*`, `slate-*`, `white/*`, `black/*`) in component JSX.
3. **Vercel / Geist Monochrome Aesthetic + Theme Toggle**: Crisp neutral monochrome dark default (deep neutral black canvas, subtle elevated card surfaces, 1px hairline borders, high-contrast neutral primary CTAs) with full light-mode support via `next-themes` (`attribute="class"`) and a clean theme toggle in the top bar. Color is reserved strictly for semantic trading meaning (long/up/profit, short/down/loss, warning/liquidation/replay, AI inference indicator).
4. **Real-Time AI Activity Stream (Left Panel)**: Replace the static left Markets sidebar with a live, Antigravity-style conversational/timeline **Agent Activity** panel showing live agent phases (`Analyzing market & Futures data…`, `Thinking / Inferring…` with elapsed timer and LightGBM alpha context), collapsible `<think>` reasoning disclosures, readable action & reason cards, execution badges, and cycle countdowns.
5. **Interactive Market Switcher Dropdown**: Turn the `BTC/USDT` label in the chart header into a clickable shadcn `DropdownMenu` market selector displaying all watched pairs with live price, 24h change %, 24h volume, search/filter, and an open-position indicator dot.
6. **Clean Tabbed Execution Rail**: Split the overloaded right `AgentPanel` into clean **`AI Agent`** and **`Manual`** tabs so neither workflow scrolls endlessly or clutters the other.
7. **Zero Performance Regression**: Preserve all M2/M6 frontend optimizations — imperative rAF-coalesced `KLineChart` live updates (zero React re-renders per tick), `@tanstack/react-virtual` + `Set<number>` stable-slot `OrderBook`, and 120ms batched WS coalescing in `tradingStore.ts`.

### Non-Goals
- No changes to the paper-trading math, guardrails, leverage bounds, or database schema.
- No token-by-token LLM streaming from PyTorch (the local CUDA Graph FP16 loop finishes in ~2.0–2.5s; live phase events + elapsed timer provide instant feedback without sacrificing `tok/s` throughput or breaking CUDA Graph capture).
- No authenticated exchange trading APIs or real order placement (strictly simulation only per `AGENTS.md`).

### Anti-Goals (What Would Make This a Failure)
- Leaving hardcoded hex classes (`text-[#0ecb81]`, `bg-[#0d1118]`) or `amber-*`/`sky-*` utilities anywhere in `frontend/src/components/**` or `frontend/src/app/**`.
- Re-introducing "crypto casino" visual noise: neon gradients, excessive glowing badges, colored icon boxes on every header, or cramped multi-line rows.
- Breaking live WebSocket updates, replay mode controls, manual limit/market orders, model activation/retraining modal, or `KLineChart` / `OrderBook` smoothness.
- Using Radix UI instead of Base UI (the repo locks `shadcn/ui (BaseUI)` and already depends on `@base-ui/react`).

---

## 3. Approaches Considered

| Approach | Summary | Tradeoffs | Verdict |
| :--- | :--- | :--- | :--- |
| **Approach A: 4-Zone Vercel Terminal** | Keep left Markets rail, center Chart + Activity, Order Book, tabbed right rail. | Familiar CEX layout, all 4 pairs always visible, but left rail still spends ~215px on 4 static ticker rows while live AI activity stays buried in a bottom tab. | Rejected |
| **Approach B: 3-Zone Ultra-Minimal Dashboard** | Remove left rail completely; pair switcher in header. | Maximum chart width, very Vercel-like, but user still can't see the AI agent working live without switching bottom tabs. | Rejected |
| **Approach C: 4-Zone Live AI Workstation (Selected)** | Replace left Markets rail with a real-time **AI Activity & Thinking Stream** (Antigravity chat/timeline style); turn the **`BTC/USDT`** chart label into a rich Market Selector dropdown; tab the right rail into **`AI Agent` \| `Manual`**; rebuild entirely on official `shadcn/ui` (`base-nova`) + CSS-variable-only tokens. | Makes the core value proposition (autonomous local AI agent) viscerally visible and alive while preserving instant pair switching, spacious charts, and clean Vercel minimalism. | **Selected by User** |

---

## 4. Design Architecture

### 4.1 Official `shadcn/ui` & CSS Variable Token System

1. **CLI Initialization**:
   - Initialize `frontend/components.json` using `pnpx shadcn@latest init` configured for Next.js App Router (`src/`), `style: "base-nova"`, `baseColor: "neutral"`, `cssVariables: true`, `@base-ui/react`, `lucide` icons, and `src/app/globals.css`.
   - Install `next-themes` in `frontend/package.json` (plus any peer dependency added by `shadcn init`, e.g., `tw-animate-css` / `shadcn`).
   - Add official shadcn/ui Base UI components via `pnpx shadcn@latest add`:
     - `button`, `badge`, `card`, `input`, `label`, `select`, `switch`, `slider`, `tabs`, `dialog`, `table`, `separator`, `dropdown-menu`, `collapsible`, `alert`, `checkbox`, `scroll-area`, `tooltip`.
   - Remove hand-rolled legacy styling from the old `src/components/ui/*` files by replacing them with the generated shadcn Base UI components (adding only clean semantic variants backed strictly by CSS variables where needed, e.g., `Button` variants `positive` / `negative` and `Badge` variants `positive` / `negative` / `warning` / `info`).

2. **Semantic Token Contract (`frontend/src/app/globals.css`)**:
   - Follow `https://ui.shadcn.com/docs/theming` (`@import "tailwindcss";`, `@import "shadcn/tailwind.css";`, `@custom-variant dark (&:is(.dark *));`, `@theme inline { ... }`).
   - Standard shadcn tokens in `:root` (Light) and `.dark` (Dark — default):
     - `--background`, `--foreground`, `--card`, `--card-foreground`, `--popover`, `--popover-foreground`
     - `--primary`, `--primary-foreground`, `--secondary`, `--secondary-foreground`
     - `--muted`, `--muted-foreground`, `--accent`, `--accent-foreground`
     - `--destructive`, `--destructive-foreground`, `--border`, `--input`, `--ring`, `--radius: 0.5rem`
   - Vercel / Geist neutral tuning:
     - **Dark (`.dark`, default)**: Pure deep neutral canvas (`oklch(0.105 0 0)`), subtle card surface (`oklch(0.145 0 0)`), recessed surface (`oklch(0.125 0 0)`), crisp hairline border (`oklch(1 0 0 / 10%)`), crisp white foreground (`oklch(0.985 0 0)`), clean muted foreground (`oklch(0.65 0 0)`), white primary CTA (`oklch(0.985 0 0)` / `oklch(0.12 0 0)` text).
     - **Light (`:root`)**: Pure white canvas (`oklch(1 0 0)`), crisp off-white surface (`oklch(0.985 0 0)`), subtle hairline border (`oklch(0.90 0 0)`), deep neutral foreground (`oklch(0.145 0 0)`), near-black primary CTA (`oklch(0.16 0 0)` / `oklch(0.985 0 0)` text).
   - **Domain Semantic Tokens** mapped into `@theme inline` so Tailwind generates `text-positive`, `bg-positive`, `border-positive/30`, `text-negative`, `bg-negative`, `text-warning`, `bg-warning`, `text-info`, `bg-info`, `bg-surface`, `text-risk-safe`, etc.:
     - `--surface` (recessed panels, code/trace blocks, segmented tracks)
     - `--positive` / `--positive-foreground` (crisp emerald/green, WCAG >= 4.5:1 on both dark and light backgrounds)
     - `--negative` / `--negative-foreground` (crisp crimson/red, WCAG >= 4.5:1 on both dark and light backgrounds)
     - `--warning` / `--warning-foreground` (restrained amber for replay / paused / liquidation price)
     - `--info` / `--info-foreground` (restrained blue for AI thinking / benchmark overlay)
     - `--risk-safe`, `--risk-moderate`, `--risk-balanced`, `--risk-high`, `--risk-extreme` (replaces `accentHex` in `RISK_TIERS` — `RiskTierSpec` exposes a `tokenKey` / semantic class map rather than raw hex strings).
   - **Browser UI & Accessibility (Modern Web Guidance)**:
     - Keep `:root { color-scheme: light dark; }` with `.dark { color-scheme: dark; }` and `.light { color-scheme: light; }` so native scrollbars and UA controls adapt automatically without FOUC.
     - Retain accessible thin scrollbars using `var(--border)` / `var(--muted-foreground)` with the `@supports not (scrollbar-color: auto)` WebKit fallback.
     - Never rely on color alone for states: pair direction/status with clear text labels or icons (`+`/`-`, `LONG`/`SHORT`, `Live`/`Paused`).

3. **Runtime Theme Sync for Canvas & SVG Charts (`frontend/src/lib/theme.ts`)**:
   - `KLineChart` renders onto an HTML `<canvas>` and accepts resolved color strings. Rather than hardcoding hex literals in `PriceChart.tsx`, create a small helper `resolveChartTheme()` that reads computed CSS variables (`--background`, `--card`, `--border`, `--muted-foreground`, `--foreground`, `--positive`, `--negative`, `--accent`) from `document.documentElement` via `getComputedStyle` (converting `oklch(...)` safely to resolved CSS color strings supported by Canvas 2D — or via a 1x1 canvas/CSS color normalizer if needed for `rgba` alpha fills).
   - `PriceChart.tsx` subscribes to `useTheme().resolvedTheme` and calls `chart.setStyles(resolveChartTheme())` whenever light/dark mode toggles, keeping charts 100% synchronized with `globals.css`.
   - `EquityCurveChart.tsx` uses CSS variables directly in SVG (`stroke="var(--positive)"`, `stroke="var(--negative)"`, `stroke="var(--info)"`, `stroke="var(--border)"`, `fill="var(--muted-foreground)"`) and updates cleanly across light and dark modes with zero hex literals.

---

### 4.2 Workstation Layout (Approach C)

```text
+---------------------------------------------------------------------------------+
| Header Row 1 (48px): [▲ Trading Agents · Paper Sim]  Run #15 · 25x Balanced     |
|                      [Live | Replay]   ● Live Feed   [Models]   [☀/☾ Theme]     |
| Header Row 2 (44px): Equity $9,771.48 | Unrealized +$9.35 | All-Time -$228.52   |
|                      | Realized -$106.50 | Win Rate 52.6%                       |
| [Optional Replay Row — shown only when mode === "replay"]                       |
+--------------------+------------------------------------+-----------+-----------+
| Agent Activity     | [BTC/USDT ▾] $95,420.10 -1.98%     | OrderBook | [AI|Man]  |
| ● Running · 12s    | 24h High/Low/Vol   [1m 5m 15m 1h]  |           | Model     |
| [All | Actions]    |                                    |   Asks    | Pair / TF |
|                    |          KLineChart Canvas         |           | Cycle/Cap |
| 14:20:05 · HOLD    |                                    |  Spread   | Thinking  |
| ▸ Thought (1.8s)   |------------------------------------|           | Risk Ctrl |
|   Choppy range...  | [Positions|Equity|Open|Orders|...] |   Bids    |  Sliders  |
|                    |                                    |           |           |
| 14:21:05 · LONG 25x|   Clean shadcn Table with          |           | [Start]   |
| ▾ Thought process  |   generous spacing & sticky thead  |           | [Pause]   |
|   OI surging +...  |                                    |           | [Stop/Rst]|
|   Filled #42       |                                    |           |           |
|                    |                                    |           |           |
| [Live Working Bar: |                                    |           |           |
|  ◌ Thinking BTC...]|                                    |           |           |
+--------------------+------------------------------------+-----------+-----------+
```

- **Desktop Grid**: `lg:grid-cols-[290px_minmax(0,1fr)_225px_285px] xl:grid-cols-[320px_minmax(0,1fr)_245px_305px]` inside a clean full-viewport `h-screen` shell (`bg-background text-foreground`) with crisp `1px` `border-border` pane dividers — no nested boxes-inside-boxes or muddy background mismatches.
- **Mobile / Tablet Stack**: Graceful vertical flow (`grid-cols-1`) with clean min-heights so every pane remains usable on narrow viewports.

---

### 4.3 Component Breakdown

#### 1. `PnlHeader.tsx` (Vercel-Style Two-Row Top Bar)
- **Row 1 (Navigation Bar)**:
  - Left: Minimalist monochrome geometric brand mark (`bg-foreground text-background` small square/triangle mark), `Trading Agents` title, subtle `outline` `Badge` (`Paper Sim`), and quiet muted metadata (`Run #N · 25x Balanced` or `AI Auto Risk`).
  - Right:
    - Clean `Live` | `Replay` segmented switcher (`bg-muted` track, `bg-background text-foreground shadow-xs` active pill).
    - Calm connection status pill (small semantic status dot + `Live Feed` / `20x Replay` / `Reconnecting` / `Disconnected`).
    - `Models` button (`variant="outline" size="sm"`) opening `ModelModal` directly from the top bar as well as from the right rail.
    - `ModeToggle` (`ThemeToggle.tsx`) using shadcn `Button` (`variant="ghost" size="icon"`) with `Sun` / `Moon` icon transition via `next-themes`.
- **Row 2 (KPI Strip)**:
  - Clean `bg-card/50` horizontal strip with 5 evenly spaced KPIs (`Total Equity`, `Unrealized PnL`, `All-Time PnL`, `Realized PnL`, `Win Rate`) separated by subtle vertical `Separator` hairlines, `tabular-nums`, semantic `text-positive` / `text-negative` only on non-zero signed values.
- **Row 3 (Conditional Replay Control Bar)**:
  - Clean recessed `bg-surface border-t border-border` bar when `isReplay`, using shadcn `Button` (`size="xs"`) for Pause/Resume, speed chips (`10x 20x 30x 60x`), interval, window preset (`Peak Volatility`, `Recent`, `Start`), bar progress, and `Return to Live`.

#### 2. `AgentStreamPanel.tsx` (NEW — Left Pane, Replaces `AssetSidebar.tsx`)
- **Purpose**: Make the autonomous AI agent feel tangibly alive and inspectable, modeled after an Antigravity / Vercel AI chat timeline.
- **Header**:
  - Title `Agent Activity`, live status badge (`Thinking`, `Analyzing`, `Running`, `Paused`, `Idle`), active model checkpoint caption (`qwen3-0.6b-perp-sft-v2`), and a tiny 2-option filter (`All` | `Actions`) so users can optionally hide `HOLD` turns when scanning trades.
- **Chronological Message Feed** (scrollable area, oldest-to-newest flowing downward like a chat stream; auto-scrolls to bottom when user is near the bottom, and shows a floating `Jump to latest` pill button if the user scrolls up to read older turns):
  - Each `DecisionOut` renders as a clean **Agent Turn**:
    - **Turn Meta**: timestamp (`HH:MM:SS`), symbol (`BTCUSDT`), signal bias pill parsed safely from `state_json` (`BULL` / `BEAR` / `NEUT`, if available), and latency (`2.1s`).
    - **Collapsible Reasoning Block** (shadcn `Collapsible`):
      - Present when `thinking_text` is non-empty.
      - Trigger row: subtle muted button `Thought process` with chevron — collapsed by default on older turns, expandable on click to reveal clean monospace reasoning text inside a `bg-surface border-l-2 border-border` prose block.
    - **Decision & Reason Card**:
      - Action `Badge`: `OPEN LONG 25x` (`positive`), `OPEN SHORT 25x` (`negative`), `CLOSE` (`warning`), `HOLD` (`secondary`).
      - Human-readable **Reason** text parsed safely from `raw_output` JSON (`reason` / `r` field); falls back cleanly to a concise summary if malformed/fallback JSON.
      - Compact metadata row: `Size 25%` · `Conf 78%` · execution status (`Filled #42` if `executed_order_id`, `Fallback` badge if `!valid_json`), plus optional tiny `Raw` toggle to inspect the exact JSON payload inline.
- **Live Activity Footer (Pinned at bottom of the feed when agent is `RUNNING`)**:
  - **`phase === "analyzing"`**: Subtle animated pulse dot (`bg-info`) + `Analyzing BTCUSDT market & Futures state…`
  - **`phase === "inferring"`**: Live card with `Loader2` / animated indicator + `Thinking · qwen3-0.6b-perp-sft-v2` + live ticking elapsed timer (`0.8s`, `1.2s`, `1.9s…`), plus a compact single-line context strip showing what the model is currently looking at (`$95,420 · α L 58% / S 19% / F 23% · BULL`).
  - **`phase === "idle"` while `RUNNING`**: Quiet footer bar `Watching BTCUSDT · next cycle in 14s` with a subtle hairline progress bar synced to `decision_interval_sec`.
  - **When `IDLE` / `PAUSED` / `STOPPED`**: Minimal status footer (`Agent paused` / `Ready — start a run to stream live decisions`).

#### 3. `MarketSelector.tsx` (NEW — Inside `PriceChart.tsx` `ChartHeader`)
- Turns the `BTC/USDT` heading into a crisp, interactive Vercel-style dropdown button (`BTC/USDT ▾`, `hover:bg-accent rounded-md px-2 py-1`) backed by shadcn `DropdownMenu`.
- Dropdown content (`w-72 bg-popover border-border`):
  - Search `Input` (`Filter markets…`, stops propagation on keydown so typing works smoothly inside the menu).
  - List of all watched pairs (`marketOrder`) showing:
    - Left: `BTC` `/USDT` + subtle open-position indicator dot (`bg-positive` for LONG, `bg-negative` for SHORT) + 24h volume (`Vol 968.29M`).
    - Right: live `Price` (`tabular-nums`) + `24h %` (`text-positive` / `text-negative`).
  - Active pair displays a crisp `Check` icon; selecting a pair calls `selectSymbol(sym)`.
- `AssetSidebar.tsx` is deleted once `MarketSelector.tsx` and `AgentStreamPanel.tsx` are wired in.

#### 4. `PriceChart.tsx` & `EquityCurveChart.tsx`
- `PriceChart.tsx`:
  - Uses `MarketSelector` in `ChartHeader`, clean inline 24h stats (`24h Chg`, `24h High`, `24h Low`, `24h Vol`), understated fill count badge, and shadcn timeframe toggle pills (`1m 5m 15m 1h 4h 1d`).
  - Preserves exact zero-rerender `ChartCanvas` imperative architecture (`subscribeLiveKline` + rAF coalescing + `tradeExecutionMarker` overlays).
  - Applies dynamic CSS-variable-derived KLineChart styles on init and whenever `resolvedTheme` changes.
- `EquityCurveChart.tsx`:
  - Restyled with CSS variables (`var(--positive)`, `var(--negative)`, `var(--info)`, `var(--border)`, `var(--muted-foreground)`), clean shadcn `Badge` for Alpha, accessible keyboard arrow inspection preserved.

#### 5. `OrderBook.tsx`
- Preserves `@tanstack/react-virtual`, `Set<number>` stable slot indices, `contain: "strict"`, and GPU `scaleX` depth bars.
- Restyled with `bg-background` / `bg-card`, hairline `border-border`, `bg-negative/12` ask depth bars, `bg-positive/12` bid depth bars, and a clean monochrome mid-price & spread bar.

#### 6. `ActivityTabs.tsx`
- Migrated to official shadcn `Tabs` (`variant="line"` or crisp underline tab bar) and official shadcn `Table` (`Table`, `TableHeader`, `TableBody`, `TableRow`, `TableHead`, `TableCell`).
- Keeps all 6 views (`Positions`, `Equity Curve`, `Open Orders`, `Order History`, `Trade History`, `AI Decision Log` with CSV/JSONL export & expandable `<think>` + raw output rows).
- All action buttons (`Close`, `Cancel`, `Export CSV`, `Export JSONL`) use official shadcn `Button` (`variant="outline" size="xs"`).

#### 7. `AgentPanel.tsx` (Right Execution Rail — Tabbed `AI Agent` | `Manual`)
- Top-level shadcn `Tabs` with full-width segmented `TabsList` (`AI Agent` | `Manual`).
- **`AI Agent` Tab**:
  - Compact status row (`IDLE` / `RUNNING` / `PAUSED` / `STOPPED` + `CUDA` / `INFERRING` badge + `Models` button).
  - Clean form grid using shadcn `Label`, `Select`, `Input` for Model Checkpoint, Target Pair, Timeframe, Decision Cycle, Start Capital.
  - `Thinking Mode` card (`bg-surface border-border rounded-lg`) with shadcn `Switch` (updated caption: `<think> trace (32 tok budget)` matching our actual Qwen3 budget).
  - `Risk Control` card with shadcn `Switch` + official shadcn `Slider` (Base UI) for the 5-tier Risk Profile (`Safe` / `Mod` / `Bal` / `High` / `Max`) and Fine Leverage (`5x–100x`), with clean 3-col metrics (`Max Margin`, `Auto TP`, `Auto SL`). Zero inline `accentHex` styles — risk tier badges use semantic CSS-variable classes (`text-risk-safe`, etc.).
  - Action buttons: high-contrast primary `Start Run` / `Resume` (`Button variant="default"`), plus `Pause`, `Stop`, `Reset` (`Button variant="secondary"` / `"outline"`).
- **`Manual` Tab**:
  - Clean `Market` | `Limit` segmented toggle, `Open Long` | `Open Short` selector, leverage chips (`5x 15x 25x 50x 100x`), limit price + offset buttons (when `LIMIT`), TP/SL % inputs, available margin + size presets (`10% 25% 50% 100%`), order summary card (`Margin Cost`, `Notional`, `Est. Qty`, `Est. Liq. Price`), primary `positive`/`negative` submit button, quick `Close Position` button when open, and shadcn `Alert` for order feedback.

#### 8. `ModelModal.tsx`
- Migrated from native `<dialog className="cex-modal">` to official shadcn `Dialog` (`Dialog`, `DialogContent`, `DialogHeader`, `DialogTitle`, `DialogDescription`).
- Uses shadcn `Tabs`, `Table`, `Checkbox`, `Select`, `Input`, `Button`, `Badge`, `Alert`.
- Updates the stale VRAM/retrain info note to accurately describe automatic leveraged perpetual / spot log routing (`ml/training/retrain_from_logs.py`).

---

### 4.4 Minimal Additive Backend Event (`agent.status`)

To make the left **Agent Activity** panel genuinely real-time while inference runs (instead of only updating *after* a decision finishes), add a lightweight, strictly non-breaking WS broadcast in `backend/app/engine/runner.py`:

- **Event type**: `"agent.status"`
- **Payload (`AgentLiveStatusEvent`)**:
  ```json
  {
    "run_id": 15,
    "symbol": "BTCUSDT",
    "timeframe": "5m",
    "phase": "analyzing" | "inferring" | "idle",
    "is_inferring": true,
    "model_name": "qwen3-0.6b-perp-sft-v2",
    "thinking_enabled": false,
    "mark_price": 95420.1,
    "alpha_signal": { "pl": 0.58, "ps": 0.19, "pf": 0.23, "eb": 0.42 },
    "signal_bias": "BULL",
    "next_cycle_sec": 15,
    "started_at_ms": 1766374800000
  }
  ```
- **Emission points in `AgentRunner.run_once()` / `_run_once_locked()`**:
  1. Immediately on entering `_run_once_locked()` after validating `run.status == "RUNNING"` and `feed_mode` match: broadcast `phase: "analyzing"`, `is_inferring: true`.
  2. Immediately after `extract_live_alpha_row` + `alpha_predictor.predict_row` + `build_perp_trading_state` (just before `await asyncio.to_thread(model.predict, ...)`): broadcast `phase: "inferring"`, `is_inferring: true`, including `mark_price`, `alpha_signal`, `signal_bias` (`state["sig"]["b"]`), `model_name`, and `thinking_enabled`.
  3. In `run_once()`'s `finally:` block: broadcast `phase: "idle"`, `is_inferring: false`, `next_cycle_sec: self._decision_interval_sec`.
- **Frontend handling (`tradingStore.ts`)**:
  - Add `agentLivePhase: AgentLiveStatusEvent | null` to Zustand state.
  - On `agent.status` WS event: update `agentLivePhase` (filtered by active `run_id` if present) and sync `agentStatus.is_inferring`.
  - On `pauseAgent` / `stopAgent` / `resetAgent`: clear `agentLivePhase` cleanly.

---

## 5. Verification Strategy

1. **Static CSS-Variable Audit**:
   - Run automated regex check across `frontend/src/app/**` and `frontend/src/components/**` verifying:
     - Zero arbitrary hex classes (`#[0-9a-fA-F]{3,8}`) inside JSX/TSX `className`s.
     - Zero raw Tailwind palette color utilities (`(bg|text|border|ring|outline|fill|stroke)-(amber|sky|emerald|rose|zinc|slate|gray|neutral|red|green|blue|yellow|orange|white|black)(-[0-9]+|\/[0-9]+)?`) in JSX/TSX files.
     - Zero `accentHex` inline styles in components.
2. **Frontend Lint & Production Build**:
   - `cd frontend && pnpm run lint && pnpm run build` passes with zero errors and zero warnings.
3. **Backend Unit Tests**:
   - Add a focused test in `backend/tests/test_futures_hybrid_runner.py` verifying `agent.status` broadcasts (`analyzing` → `inferring` → `idle`) during `AgentRunner.run_once()`.
   - Run full `backend/` `pytest` + `ruff check` to confirm zero regressions.
4. **Live Browser Visual & Interactive Verification**:
   - Start backend + frontend dev servers and verify in the built-in browser subagent:
     - Clean Vercel monochrome dark theme rendering + live Light/Dark theme toggle (confirming `KLineChart` & `EquityCurveChart` re-theme too).
     - Left `Agent Activity` panel rendering live decisions, collapsible `<think>` reasoning, parsed reason prose, live `analyzing`/`inferring` indicator when agent runs, and countdown bar.
     - Clicking `BTC/USDT ▾` opens the Market Selector dropdown, filters pairs, and switches active symbol cleanly.
     - Right rail `AI Agent` | `Manual` tab switching, Base UI risk & leverage sliders, `ModelModal` shadcn Dialog opening/closing cleanly.
     - Zero console errors, zero horizontal overflow clipping at 1280px & 1440px.

---

## 6. What Is Left to the Builder

- Exact spacing, typography scale (`text-xs` / `text-[11px]` / `text-sm`), and subtle hover/transition polish within the Vercel/Geist neutral aesthetic.
- Exact OKLCH decimal tuning for `--positive`, `--negative`, `--warning`, `--info`, and `--risk-*` to ensure WCAG AA contrast (>= 4.5:1 text, >= 3:1 UI boundaries) in both light and dark modes.
- Internal helper decomposition (e.g., `parseDecisionReason()` helper in `frontend/src/lib/format.ts` or inside `AgentStreamPanel.tsx`).
- Choosing whether `ModelModal` re-uses the existing `Select` wrapper or shadcn's composable `Select` primitives directly across forms.
