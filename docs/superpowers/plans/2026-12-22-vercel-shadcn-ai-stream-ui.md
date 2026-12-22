# Vercel-Inspired shadcn/ui Workstation & Real-Time AI Activity Stream Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the Trading Agents frontend on official `shadcn/ui` (`base-nova` / Base UI + Tailwind v4 CSS variables) with a clean Vercel/Geist monochrome aesthetic, a real-time Antigravity-style AI Activity & Thinking stream on the left, a `BTC/USDT ▾` dropdown Market Selector, a tabbed `AI Agent | Manual` right rail, and a minimal additive backend `agent.status` WebSocket event.

**Architecture:** The backend `AgentRunner` emits lightweight `agent.status` WS lifecycle frames (`analyzing` → `inferring` → `idle`) during each decision cycle without changing any existing API or trading math. The frontend initializes official `shadcn/ui` (`base-nova`, `neutral`, `cssVariables: true`) with semantic OKLCH design tokens in `globals.css`, switches themes via `next-themes`, dynamically syncs `KLineChart` and `EquityCurveChart` from computed CSS variables, replaces `AssetSidebar` with `AgentStreamPanel` + `MarketSelector`, and preserves all zero-rerender chart and virtualized `OrderBook` optimizations.

**Tech Stack:** Next.js 16 (App Router, TypeScript), Tailwind CSS v4, official `shadcn/ui` (`base-nova`, `@base-ui/react`), `next-themes`, `lucide-react`, `klinecharts`, `@tanstack/react-virtual`, Zustand, FastAPI + pytest (Python 3.12).

**Spec:** [docs/superpowers/specs/2026-12-22-vercel-shadcn-ai-stream-ui-design.md](../specs/2026-12-22-vercel-shadcn-ai-stream-ui-design.md)

## Global Constraints

- **Official `shadcn/ui` Base UI only**: Use `style: "base-nova"` (`@base-ui/react`) initialized via `pnpx shadcn@latest init` and components added via `pnpx shadcn@latest add`. Do NOT install Radix UI primitives.
- **Strictly CSS-variable utility classes in JSX/TSX**: Zero arbitrary hex color classes (`text-[#...]`, `bg-[#...]`, `border-[#...]`) and zero raw Tailwind palette classes (`amber-*`, `sky-*`, `emerald-*`, `rose-*`, `zinc-*`, `slate-*`, `gray-*`, `neutral-*`, `red-*`, `green-*`, `blue-*`, `yellow-*`, `orange-*`, `white/*`, `black/*`) across `frontend/src/app/**` and `frontend/src/components/**`. Zero `accentHex` inline styles.
- **Simulation Only (`AGENTS.md`)**: Never integrate authenticated exchange trading APIs or real order placement.
- **Preserve Performance Optimizations**: Keep `OrderBook`'s `@tanstack/react-virtual` + `Set<number>` stable slots + GPU `scaleX` depth bars, `PriceChart`'s imperative rAF-coalesced `subscribeLiveKline`, and `tradingStore`'s 120ms WS coalescing untouched.
- **Windows PowerShell 5.1**: Use `;` + `$LASTEXITCODE` (never `&&`/`||`), and run backend Python tools from `d:\dev\trading-agent\.venv\Scripts\`.

## Review Focus

1. **`agent.status` stuck in `"inferring"` on error/early return**: `AgentRunner.run_once()` must always emit `phase: "idle", is_inferring: false` in its `finally:` block even when candles are missing or `model.predict()` raises, so the UI never freezes on "Thinking…". (Pinned in Task 1 test.)
2. **Malformed or legacy `raw_output` / `state_json` in `AgentStreamPanel`**: Truncated fallback outputs or older spot runs without `sig`/`alpha` must parse safely via try/catch and display crisp fallback text without throwing. (Pinned in Task 3 helper + verification.)
3. **Canvas `oklch()` / alpha resolution on Dark ↔ Light theme toggle**: `resolveChartTheme()` must resolve computed CSS colors cleanly into Canvas-safe strings (including translucent volume/overlay fills) and re-apply styles via `chart.setStyles(...)` whenever `resolvedTheme` changes. (Pinned in Task 2 & Task 4.)
4. **`DropdownMenu` keyboard focus theft inside `MarketSelector`**: Typing in the search `<Input>` inside the Base UI dropdown must stop `onKeyDown` propagation so menu typeahead doesn't steal keystrokes. (Pinned in Task 3 & Task 6 browser check.)
5. **SSR hydration mismatch / FOUC on theme toggle**: `<html>` must include `suppressHydrationWarning`, `ThemeProvider` must use `attribute="class" defaultTheme="dark" enableSystem disableTransitionOnChange`, and `ThemeToggle` must switch icons via CSS classes (`dark:scale-0` / `dark:scale-100`). (Pinned in Task 2 & Task 6 browser check.)

---

### Task 1: Backend Real-Time `agent.status` WebSocket Lifecycle Broadcasts (TDD)

**Files:**
- Modify: `backend/app/engine/runner.py:249-410`
- Test: `backend/tests/test_futures_hybrid_runner.py`

**Interfaces:**
- Consumes: `WebSocketHub.broadcast_sim_event(event_type: str, data: dict)` in `backend/app/api/ws.py`.
- Produces: Additive WebSocket event `"agent.status"` with payload:
  ```python
  {
      "run_id": int,
      "symbol": str,
      "timeframe": str,
      "phase": "analyzing" | "inferring" | "idle",
      "is_inferring": bool,
      "model_name": str | None,
      "thinking_enabled": bool,
      "mark_price": float | None,
      "alpha_signal": {"pl": float, "ps": float, "pf": float, "eb": float} | None,
      "signal_bias": str | None,  # "BULL" | "BEAR" | "NEUT"
      "next_cycle_sec": int,
      "started_at_ms": int,
  }
  ```

- [ ] **Step 1: Write failing backend tests for `agent.status` lifecycle emissions (happy path + exception/early-return `idle` guarantee)**

Add two async tests to `backend/tests/test_futures_hybrid_runner.py`:
1. `test_agent_runner_broadcasts_live_status_phases_in_order`: Spy on `ws_hub.broadcast_sim_event`, execute `runner.run_once(run.id)` with a stub model, and assert `"agent.status"` events fire in exact order `["analyzing", "inferring", "idle"]` with `is_inferring == [True, True, False]`, `"inferring"` carrying `mark_price > 0`, `alpha_signal` (`pl/ps/pf`), `signal_bias in {"BULL", "BEAR", "NEUT"}`, and `"idle"` carrying `next_cycle_sec == runner.decision_interval_sec`.
2. `test_agent_runner_emits_idle_status_even_when_predict_fails`: Stub model raises `RuntimeError("boom")` during `predict()`, run `pytest.raises(RuntimeError)` around `runner.run_once(run.id)`, and assert the final `"agent.status"` event still has `phase == "idle"` and `is_inferring is False`.

- [ ] **Step 2: Run new tests to verify they fail**

Run: `cd backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe tests/test_futures_hybrid_runner.py -k "broadcasts_live_status or emits_idle_status" -v`  
Expected: FAIL because `"agent.status"` is not emitted yet.

- [ ] **Step 3: Implement `_broadcast_agent_status()` and emit `analyzing`, `inferring`, and `idle` in `backend/app/engine/runner.py`**

In `AgentRunner`:
- Add helper `async def _broadcast_agent_status(self, *, run_id: int, symbol: str, timeframe: str, phase: str, is_inferring: bool, model_name: str | None = None, thinking_enabled: bool = False, mark_price: float | None = None, alpha_signal: dict[str, float] | None = None, signal_bias: str | None = None, started_at_ms: int | None = None) -> None` that safely broadcasts `"agent.status"` via `self.ws_hub.broadcast_sim_event(...)`.
- In `run_once(self, run_id: int)`: track `status_ctx: dict[str, Any]` (updated inside `_run_once_locked` with `symbol`, `timeframe`, `model_name`, `thinking_enabled`, `started_at_ms`) and emit `phase="idle", is_inferring=False` inside `finally:` whenever `analyzing` was broadcast (or unconditionally with fallback symbol/timeframe) so no failure path can strand the UI in `"inferring"`.
- In `_run_once_locked(self, run_id: int)`:
  1. Emit `phase="analyzing", is_inferring=True` right after validating `run.status == "RUNNING"` and `run_feed_mode == self.runtime.market_mode`.
  2. Resolve `model_name` from `ModelVersion` (return `(base_model, adapter_path, model_name)` or resolve alongside `_resolve_model_spec`) and emit `phase="inferring", is_inferring=True` right before `await asyncio.to_thread(model.predict, ...)` with `mark_price`, `alpha_signal`, `signal_bias=state.get("sig", {}).get("b")`, `model_name`, and `thinking_enabled=bool(run.thinking_enabled)`.

- [ ] **Step 4: Run backend test suite & ruff check**

Run: `cd backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe -v; if ($LASTEXITCODE -eq 0) { d:\dev\trading-agent\.venv\Scripts\ruff.exe check app tests }`  
Expected: All backend tests pass (44+ passed) and `ruff` reports 0 errors.

---

### Task 2: Official `shadcn/ui` (`base-nova`) Initialization, Vercel CSS-Variable Token System & Theme Infrastructure

**Files:**
- Create: `frontend/components.json`
- Create: `frontend/src/components/ThemeProvider.tsx`
- Create: `frontend/src/components/ThemeToggle.tsx`
- Create: `frontend/src/lib/theme.ts`
- Create/Replace: `frontend/src/components/ui/{button,badge,card,input,label,select,switch,slider,tabs,dialog,table,separator,dropdown-menu,collapsible,alert,checkbox,scroll-area,tooltip}.tsx`
- Modify: `frontend/package.json` (install `next-themes` + `shadcn` init deps)
- Modify: `frontend/src/app/globals.css`
- Modify: `frontend/src/lib/types.ts` (replace `accentHex` in `RISK_TIERS` with semantic token keys + add `AgentLiveStatusEvent` to `WSEventEnvelope`)
- Modify: `frontend/src/store/tradingStore.ts` (handle `agent.status` WS event + `agentLivePhase` state)

**Interfaces:**
- Produces:
  - Semantic CSS variables in `globals.css` mapped via `@theme inline`: `--background`, `--foreground`, `--card`, `--card-foreground`, `--popover`, `--popover-foreground`, `--primary`, `--primary-foreground`, `--secondary`, `--secondary-foreground`, `--muted`, `--muted-foreground`, `--accent`, `--accent-foreground`, `--destructive`, `--destructive-foreground`, `--border`, `--input`, `--ring`, `--surface`, `--surface-foreground`, `--positive`, `--positive-foreground`, `--negative`, `--negative-foreground`, `--warning`, `--warning-foreground`, `--info`, `--info-foreground`, `--risk-safe`, `--risk-moderate`, `--risk-balanced`, `--risk-high`, `--risk-extreme`.
  - Official Base UI shadcn components in `frontend/src/components/ui/*` (with clean CSS-variable semantic variants on `Button`: `default | secondary | outline | ghost | destructive | positive | negative` and `Badge`: `default | secondary | outline | destructive | positive | negative | warning | info`).
  - `resolveChartTheme(): DeepPartial<Styles>` and `resolveTradeMarkerColors(): { buyColor: string; buyBg: string; buyText: string; sellColor: string; sellBg: string; sellText: string }` in `frontend/src/lib/theme.ts`.
  - `RiskTierSpec.toneClass` / `RiskTierSpec.badgeClass` / `RiskTierSpec.sliderClass` (or `tone: "safe" | "moderate" | "balanced" | "high" | "extreme"`) replacing `accentHex` in `frontend/src/lib/types.ts`.
  - `AgentLiveStatusEvent` type in `frontend/src/lib/types.ts` and `agentLivePhase: AgentLiveStatusEvent | null` in `useTradingStore`.

- [ ] **Step 1: Initialize official `shadcn/ui` (`base-nova`) and install `next-themes` in `frontend/`**

Run:
`cd frontend; pnpm add next-themes; pnpx shadcn@latest init --defaults -y -f`  
Then add all required official Base UI components via CLI:
`cd frontend; pnpx shadcn@latest add button badge card input label select switch slider tabs dialog table separator dropdown-menu collapsible alert checkbox scroll-area tooltip -y -o`  
Verify `frontend/components.json` exists with `"style": "base-nova"` and `"cssVariables": true`.

- [ ] **Step 2: Author Vercel / Geist Monochrome CSS-Variable Token System in `frontend/src/app/globals.css`**

Keep `@import "tailwindcss";`, `@import "shadcn/tailwind.css";`, `@custom-variant dark (&:is(.dark *));`, and `@theme inline { ... }` generated by shadcn, and add:
- Crisp Vercel neutral light (`:root`) and dark (`.dark`) OKLCH tokens.
- Semantic trading tokens (`--surface`, `--positive`, `--positive-foreground`, `--negative`, `--negative-foreground`, `--warning`, `--warning-foreground`, `--info`, `--info-foreground`, `--risk-safe`, `--risk-moderate`, `--risk-balanced`, `--risk-high`, `--risk-extreme`) mapped into `@theme inline` so `text-positive`, `bg-positive/10`, `border-positive/30`, `text-negative`, `text-warning`, `text-info`, `bg-surface`, `text-risk-safe`, etc. are first-class Tailwind utilities.
- Accessible `color-scheme: light dark` on `:root` (`color-scheme: dark` on `.dark`, `color-scheme: light` on `.light`), thin themed scrollbars with `@supports not (scrollbar-color: auto)` WebKit fallback, and `.tabular-nums` helper.
- Remove obsolete `.cex-modal`, `.cex-slider`, and `.cex-tab` legacy CSS hacks (all replaced by official shadcn Base UI components).

- [ ] **Step 3: Add clean CSS-variable semantic variants to generated `Button` & `Badge`**

In `frontend/src/components/ui/button.tsx` and `frontend/src/components/ui/badge.tsx`:
- Add `positive` (`bg-positive text-positive-foreground hover:bg-positive/90`) and `negative` (`bg-negative text-negative-foreground hover:bg-negative/90`) variants to `Button` (and `xs` size if not already generated).
- Add `positive`, `negative`, `warning`, `info` variants to `Badge` using strictly `bg-positive/12 text-positive border-positive/25` etc. (zero hex or raw Tailwind colors).

- [ ] **Step 4: Create `ThemeProvider.tsx`, `ThemeToggle.tsx`, and `src/lib/theme.ts`**

- `frontend/src/components/ThemeProvider.tsx`: thin `"use client"` wrapper around `NextThemesProvider` from `next-themes`.
- `frontend/src/components/ThemeToggle.tsx`: uses shadcn `Button` (`variant="ghost" size="icon-sm"` or `size="icon"`) toggling between `dark` and `light` via `useTheme()` with `Sun` / `Moon` CSS transition (`dark:scale-0` / `dark:scale-100`) and accessible `sr-only` label (zero hydration mismatch).
- `frontend/src/lib/theme.ts`: exports `resolveCssColor(varName: string, alpha?: number): string` (resolves `var(--...)` via `getComputedStyle(document.documentElement)` + offscreen canvas 1x1 rgba sampler when alpha is requested so `oklch(...)` works identically in Canvas 2D across browsers), `resolveChartTheme(): DeepPartial<Styles>`, and `resolveTradeMarkerColors()`.

- [ ] **Step 5: Update `frontend/src/lib/types.ts` and `frontend/src/store/tradingStore.ts`**

- In `types.ts`:
  - Replace `accentHex: string` on `RiskTierSpec` with `tone: "safe" | "moderate" | "balanced" | "high" | "extreme"`.
  - Add `AgentLivePhase = "analyzing" | "inferring" | "idle"` and `AgentLiveStatusEvent` interface.
  - Add `{ type: "agent.status"; ts: number; data: AgentLiveStatusEvent }` to `WSEventEnvelope`.
- In `tradingStore.ts`:
  - Add `agentLivePhase: AgentLiveStatusEvent | null` (initial `null`) and `lastCycleCompletedAtMs: number | null`.
  - Handle `case "agent.status":` in `handleWSEvent`: filter by active `run_id` if present, update `agentLivePhase`, set `lastCycleCompletedAtMs = Date.now()` when transitioning to `"idle"`, and sync `agentStatus.is_inferring = event.data.is_inferring`.
  - Clear `agentLivePhase: null` on `pauseAgent`, `stopAgent`, `resetAgent`.

- [ ] **Step 6: Verify shadcn components & types compile**

Run: `cd frontend; npx tsc --noEmit src/components/ThemeProvider.tsx src/components/ThemeToggle.tsx src/lib/theme.ts src/lib/types.ts src/store/tradingStore.ts` (note: full `pnpm run build` runs once consumers are migrated in Tasks 3–5).

---

### Task 3: Real-Time `AgentStreamPanel` (Left Pane) & `MarketSelector` Dropdown

**Files:**
- Create: `frontend/src/components/AgentStreamPanel.tsx`
- Create: `frontend/src/components/MarketSelector.tsx`
- Delete: `frontend/src/components/AssetSidebar.tsx`

**Interfaces:**
- Consumes: `useTradingStore` (`decisions`, `orders`, `agentStatus`, `agentLivePhase`, `lastCycleCompletedAtMs`, `activeSymbol`, `markets`, `marketOrder`, `portfolio`, `selectSymbol`), `Collapsible`, `Badge`, `Button`, `DropdownMenu`, `Input`, `Separator` from `@/components/ui/*`.
- Produces:
  - `AgentStreamPanel` (default/named memoized component for left workstation pane).
  - `MarketSelector` (named memoized component embedded in `PriceChart`'s `ChartHeader`).
  - `parseDecisionMeta(dec: DecisionOut)` internal pure helper safely extracting `{ reason: string | null; signalBias: "BULL" | "BEAR" | "NEUT" | null; alpha: { pl: number; ps: number; pf: number } | null }` with try/catch guards against malformed or legacy spot JSON.

- [ ] **Step 1: Implement `frontend/src/components/AgentStreamPanel.tsx`**

Build the Antigravity-style live AI Activity feed using **strictly CSS-variable classes**:
- **Header**: `Agent Activity` title, live status `Badge` (`Analyzing` / `Thinking` / `Running` / `Paused` / `Idle`), active checkpoint name (`text-muted-foreground font-mono text-[11px]`), and a compact `All` | `Actions` segmented filter (`bg-muted` track, `bg-background text-foreground` active pill).
- **Chronological Stream** (`flex-1 overflow-y-auto cex-scroll` ordered oldest → newest so new turns append at the bottom like an AI chat, auto-scrolling when within 48px of bottom, plus a clean floating `Jump to latest` `Button` when scrolled up):
  - Empty state when `decisions.length === 0` and not inferring: calm Vercel-style empty state explaining that starting a run streams live market analysis, `<think>` reasoning, and trade actions here.
  - Each `DecisionOut` turn:
    - Top meta row: timestamp (`formatTime(dec.timestamp)`), `dec.symbol`, optional `BULL`/`BEAR`/`NEUT` bias pill, and latency (`(dec.latency_ms / 1000).toFixed(1)s` or `ms`).
    - Collapsible `Thought process` (`Collapsible` + `CollapsibleTrigger` + `CollapsibleContent`) rendered whenever `dec.thinking_text` is truthy — crisp muted chevron trigger expanding a clean `bg-surface border-l-2 border-border` monospace block.
    - Action & Reason block: semantic `Badge` (`OPEN LONG 25x` → `positive`, `OPEN SHORT 25x` → `negative`, `CLOSE` → `warning`, `HOLD` → `secondary`), parsed `reason` text (`text-foreground text-xs leading-relaxed`), compact stats (`Conf 78% · Size 25%` + `Filled #id` / `Fallback` badge), and optional tiny `Raw` toggle to inspect `dec.raw_output` inline.
- **Pinned Live Working Footer**:
  - When `agentLivePhase?.phase === "analyzing"`: animated status dot (`bg-info`) + `Analyzing {symbol} candles, book & Futures positioning…`
  - When `agentLivePhase?.phase === "inferring"`: live working card (`bg-card border border-border rounded-lg p-2.5`) with subtle spinner (`Loader2 animate-spin text-info`), `Thinking · {model_name}`, live 100ms ticking elapsed timer (`1.4s`), and compact single-line context strip (`${mark_price} · α L 58% / S 19% / F 23% · BULL`).
  - When `runStatus === "RUNNING"` and idle: calm countdown row (`Monitoring {symbol} · next cycle in {remainingSec}s`) with a thin hairline progress track (`bg-muted` / `bg-foreground/40`) synced to `decision_interval_sec`.
  - When `PAUSED` / `IDLE` / `STOPPED`: understated single-line muted footer status.

- [ ] **Step 2: Implement `frontend/src/components/MarketSelector.tsx` and delete `AssetSidebar.tsx`**

Build `MarketSelector`:
- Trigger: clean interactive button (`BTC/USDT ▾` with `ChevronDown`, `hover:bg-accent rounded-md px-2 py-1`) inside shadcn `DropdownMenuTrigger`.
- Content (`w-72 p-1.5`):
  - Search `Input` (`placeholder="Filter markets…"`, `onKeyDown={(e) => e.stopPropagation()}` so Base UI menu typeahead never steals typing).
  - Scrollable list of filtered `marketOrder` items; each item shows `base/quote`, open-position indicator dot (`bg-positive` for LONG, `bg-negative` for SHORT), 24h volume, live `Price` (`tabular-nums`), 24h `%` (`text-positive` / `text-negative`), and `Check` icon on active pair.
- Delete obsolete `frontend/src/components/AssetSidebar.tsx`.

---

### Task 4: Vercel Header (`PnlHeader`), Theme-Synced Charts (`PriceChart`, `EquityCurveChart`), Monochrome `OrderBook` & Root Shell

**Files:**
- Modify: `frontend/src/app/layout.tsx`
- Modify: `frontend/src/app/page.tsx`
- Modify: `frontend/src/components/PnlHeader.tsx`
- Modify: `frontend/src/components/PriceChart.tsx`
- Modify: `frontend/src/components/EquityCurveChart.tsx`
- Modify: `frontend/src/components/OrderBook.tsx`

**Interfaces:**
- Consumes: `ThemeProvider`, `ThemeToggle`, `AgentStreamPanel`, `MarketSelector`, `ModelModal`, `resolveChartTheme()`, `resolveTradeMarkerColors()`, official shadcn `Button`, `Badge`, `Separator`, `Alert`.
- Produces: Complete Vercel-styled workstation shell with Approach C 4-zone grid (`AgentStreamPanel` | `PriceChart + ActivityTabs` | `OrderBook` | `AgentPanel`) and live light/dark chart re-theming.

- [ ] **Step 1: Update `frontend/src/app/layout.tsx` and `frontend/src/app/page.tsx`**

- In `layout.tsx`:
  - Remove hardcoded dark-only `themeColor` & `className="... dark ..."` on `<html>`; add `suppressHydrationWarning`.
  - Use `bg-background text-foreground font-sans selection:bg-foreground selection:text-background` on `<body>`.
  - Wrap `{children}` in `<ThemeProvider attribute="class" defaultTheme="dark" enableSystem disableTransitionOnChange>`.
- In `page.tsx`:
  - Replace hardcoded `bg-[var(--bg-canvas)]` & `#f6465d` error banner with `bg-background text-foreground` and shadcn `Alert` (`variant="destructive"`).
  - Mount the Approach C 4-zone grid: `grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[290px_minmax(0,1fr)_225px_285px] xl:grid-cols-[320px_minmax(0,1fr)_245px_305px]` with `<AgentStreamPanel />` in Zone 1, `<PriceChart />` + `<ActivityTabs />` in Zone 2, `<OrderBook />` in Zone 3, and `<AgentPanel />` in Zone 4.
  - Lift `modelModalOpen` state (or pass an `onOpenModels` callback into `PnlHeader` and `AgentPanel`) so the top bar `Models` button and right rail `Models` button both open `ModelModal` cleanly without duplicating modal instances.

- [ ] **Step 2: Redesign `frontend/src/components/PnlHeader.tsx` (Two-Row Vercel Header)**

- **Row 1 (48px Nav Bar)**: Monochrome geometric brand mark (`bg-foreground text-background`), `Trading Agents`, `Badge variant="outline"` (`Paper Sim`), subtle muted run summary (`Run #N · 25x Balanced` or `AI Auto Risk`), `Live | Replay` segmented switcher, subtle status pill (semantic dot + label), `Models` `Button variant="outline" size="sm"`, and `<ThemeToggle />`.
- **Row 2 (KPI Strip)**: Clean `bg-card/50 border-t border-border` strip with the 5 portfolio metrics (`Total Equity`, `Unrealized PnL`, `All-Time PnL`, `Realized PnL`, `Win Rate`) separated by vertical `Separator`s, `tabular-nums`, semantic `text-positive` / `text-negative` / `text-foreground`.
- **Row 3 (Conditional Replay Bar)**: Clean `bg-surface border-t border-border` bar using shadcn `Button size="xs"` controls (zero `amber-*` or `#0ecb81` classes).

- [ ] **Step 3: Update `frontend/src/components/PriceChart.tsx` and `frontend/src/components/EquityCurveChart.tsx`**

- In `PriceChart.tsx`:
  - Embed `<MarketSelector />` in `ChartHeader` in place of the static `<h1>BTC/USDT</h1>`.
  - Replace all hardcoded hex/amber classes in `ChartHeader` and `ChartCanvas` with semantic CSS-variable utilities (`bg-background`, `bg-card`, `bg-surface`, `text-foreground`, `text-muted-foreground`, `text-positive`, `text-negative`, `border-border`).
  - Read `const { resolvedTheme } = useTheme();` in `ChartCanvas`, initialize KLineChart with `resolveChartTheme()`, re-apply `chart.setStyles(resolveChartTheme())` in a `useEffect` on `resolvedTheme`, and have `tradeExecutionMarker` read `resolveTradeMarkerColors()` dynamically so Light/Dark switching re-themes candles, axes, gridlines, crosshair, and fill markers seamlessly.
  - Preserve `subscribeLiveKline` + rAF coalescing verbatim (zero React re-renders per kline tick).
- In `EquityCurveChart.tsx`:
  - Replace every hex/sky/amber class and SVG literal with CSS variables (`stroke="var(--positive)"`, `stroke="var(--negative)"`, `stroke="var(--info)"`, `stroke="var(--border)"`, `fill="var(--muted-foreground)"`, `stroke="var(--background)"`) and semantic Tailwind classes.

- [ ] **Step 4: Restyle `frontend/src/components/OrderBook.tsx`**

- Preserve `@tanstack/react-virtual`, `Set<number>` stable slot indexes, `contain: "strict"`, and GPU `scaleX` depth bars 100% intact.
- Replace all hardcoded hex/white/var(--bg-*) classes with `bg-card`, `bg-surface`, `border-border`, `hover:bg-accent/50`, `bg-negative/12`, `bg-positive/12`, `text-positive`, `text-negative`, `text-foreground`, `text-muted-foreground`.

---

### Task 5: Tabbed Right Rail (`AgentPanel`), shadcn `ActivityTabs` & shadcn `ModelModal`

**Files:**
- Modify: `frontend/src/components/AgentPanel.tsx`
- Modify: `frontend/src/components/ActivityTabs.tsx`
- Modify: `frontend/src/components/ModelModal.tsx`

**Interfaces:**
- Consumes: Official shadcn `Tabs`, `Table`, `Dialog`, `Slider`, `Switch`, `Select`, `Input`, `Label`, `Button`, `Badge`, `Alert`, `Checkbox`, `Separator` from `@/components/ui/*`.
- Produces: Clean tabbed `AgentPanel` (`AI Agent` | `Manual`), shadcn `Table`-based `ActivityTabs`, and shadcn `Dialog`-based `ModelModal` — all 100% CSS-variable-only.

- [ ] **Step 1: Refactor `frontend/src/components/AgentPanel.tsx` into Tabbed `AI Agent` | `Manual` Rail**

- Accept optional `onOpenModels?: () => void` prop (wired to shared `ModelModal` in `page.tsx`).
- Top-level shadcn `Tabs` (`defaultValue="agent"`) with clean full-width segmented `TabsList` (`AI Agent` | `Manual`).
- **`AI Agent` Tab**:
  - Header row: status `Badge`s (`CUDA` / `INFERRING` / `RUNNING` / `PAUSED` / `IDLE`) + `Models & Retrain` ghost/outline button.
  - Model Checkpoint, Target Pair, Timeframe, Decision Cycle, Start Capital using official shadcn `Label`, `Select`, and `Input`.
  - `Thinking Mode` card (`bg-surface border border-border rounded-lg p-3`) with shadcn `Switch` and updated subtitle `<think> trace (32 tok budget)`.
  - `Risk Control` card (`bg-surface border border-border rounded-lg p-3`) with shadcn `Switch` + official shadcn Base UI `Slider` for 5-tier Risk Profile (`min={0} max={4} step={1}`) and Fine Leverage (`min={5} max={100} step={1}`) + 5-tier quick chip row + 3-col `Max Margin` / `Auto TP` / `Auto SL` summary — using semantic `text-risk-safe`..`text-risk-extreme`, `text-positive`, `text-negative` (ZERO inline `style={{ color: ... }}`!).
  - Lifecycle buttons: primary `Button variant="default"` (`Start Run` / `Resume`), `Button variant="secondary"` (`Pause`), `Button variant="outline"` (`Stop`, `Reset`).
- **`Manual` Tab**:
  - `Market` | `Limit` toggle, `Open Long` | `Open Short` toggle (semantic `bg-positive text-positive-foreground` / `bg-negative text-negative-foreground` when active), leverage chips (`5x 15x 25x 50x 100x`), limit price + offset chips, TP/SL inputs, available margin + size presets (`10% 25% 50% 100%`), order summary card (`bg-surface border border-border`), submit `Button variant={positionSide === "LONG" ? "positive" : "negative"}`, quick `Close Position` outline button when active, and shadcn `Alert` for `lastOrderFeedback`.

- [ ] **Step 2: Migrate `frontend/src/components/ActivityTabs.tsx` to Official shadcn `Tabs` & `Table`**

- Replace hand-styled `<table>` elements with shadcn `Table`, `TableHeader`, `TableBody`, `TableRow`, `TableHead`, `TableCell` while preserving `tabIndex={0}` + `role="region"` keyboard scrollability and sticky `<thead>` headers per Modern Web Guidance.
- Replace inline `<button>` Close/Cancel/Export controls with shadcn `Button` (`variant="outline" size="xs"`).
- Replace all `amber-*`, `sky-*`, `#0ecb81`, `#f6465d`, `var(--bg-*)` classes with strict semantic CSS-variable tokens (`bg-card`, `bg-surface`, `text-foreground`, `text-muted-foreground`, `text-positive`, `text-negative`, `text-warning`, `text-info`, `border-border`).

- [ ] **Step 3: Migrate `frontend/src/components/ModelModal.tsx` to Official shadcn `Dialog`**

- Replace `<dialog ref={dialogRef} className="cex-modal">` and manual `showModal()`/`closedBy` boilerplate with official shadcn Base UI `Dialog`, `DialogContent`, `DialogHeader`, `DialogTitle`, `DialogDescription` (handles top-layer rendering, Esc/outside light dismiss, focus trapping, and scroll lock natively).
- Migrate tables to shadcn `Table`, run selection checkboxes to shadcn `Checkbox`, banners/errors to shadcn `Alert`, selects to shadcn `Select`, and all buttons/badges to official shadcn `Button` & `Badge`.
- Update the stale retrain info copy so it accurately reflects automatic leveraged perpetual & spot log routing (`retrain_from_logs.py`) + GPU VRAM isolation.
- Remove every hardcoded hex, `amber-*`, `sky-*`, and `var(--bg-*)` class.

---

### Task 6: CSS-Variable Audit, Production Build, Backend Checks & Live Browser Verification

**Files:**
- Verify all modified files across `frontend/` and `backend/`.

- [ ] **Step 1: Run automated CSS-variable-only static audit**

Run a PowerShell regex scan across `frontend/src/app` and `frontend/src/components` checking for:
1. Any arbitrary hex color class (`\[#[0-9a-fA-F]{3,8}\]`) or hex color literal (`#[0-9a-fA-F]{3,8}`) inside TSX files.
2. Any raw Tailwind color palette class (`\b(bg|text|border|ring|outline|fill|stroke)-(amber|sky|emerald|rose|zinc|slate|gray|neutral|red|green|blue|yellow|orange|white|black)(-[0-9]+|/[0-9]+)?\b`).
3. Any `accentHex` reference remaining anywhere in `frontend/src`.
Expected: **0 matches** (excluding `globals.css` if needed — note `globals.css` itself uses `oklch(...)` tokens only, zero hex!).

- [ ] **Step 2: Run Frontend ESLint + Next.js Production Build**

Run: `cd frontend; pnpm run lint; if ($LASTEXITCODE -eq 0) { pnpm run build }`  
Expected: 0 lint errors, 0 TypeScript errors, clean Next.js production build.

- [ ] **Step 3: Run Backend Full Test Suite & Ruff Check**

Run: `cd backend; d:\dev\trading-agent\.venv\Scripts\pytest.exe; if ($LASTEXITCODE -eq 0) { d:\dev\trading-agent\.venv\Scripts\ruff.exe check app tests }`  
Expected: All backend tests pass, 0 ruff errors.

- [ ] **Step 4: Live Browser Visual & Interactive Verification**

Start backend (`uvicorn app.main:app --port 8000`) and frontend (`pnpm run dev`) as daemons, then invoke the `browser` subagent to open `http://localhost:3000` and verify:
1. Crisp Vercel monochrome dark aesthetic loads with zero console/page errors and zero clipped columns at 1280px & 1440px.
2. Left `Agent Activity` panel renders cleanly (live feed / empty state + status footer); if an existing run has decisions, collapsible `Thought process` expands cleanly and action/reason cards are readable.
3. Clicking `BTC/USDT ▾` opens the Market Selector dropdown, typing `"ETH"` filters smoothly without losing focus, and selecting `ETH/USDT` updates chart + order book.
4. Right rail toggles smoothly between `AI Agent` and `Manual` tabs; risk & leverage Base UI sliders respond; `Models` button opens the shadcn `Dialog` cleanly and closes on `Escape` / outside click.
5. Clicking the Theme Toggle switches cleanly to Vercel Light Mode (including `KLineChart` & `EquityCurveChart` re-theming) and back to Dark Mode.
6. Stop temporary dev server daemons cleanly after verification passes.
