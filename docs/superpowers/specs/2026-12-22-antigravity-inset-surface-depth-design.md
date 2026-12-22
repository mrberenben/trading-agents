# Antigravity Inset Surface Depth Design (Short Spec)

**Date**: 2026-12-22
**Status**: Approved (Approach 1)
**Scope**: Pure visual surface & depth refinement — **zero layout or zone changes**.

## Intent & Constraints
- Keep all 4 existing workstation zones in their exact positions (`AgentStreamPanel` left, `PriceChart` + `ActivityTabs` center, `OrderBook` mid-right, `AgentPanel` right, `PnlHeader` top).
- Replace the flat 4-gray edge-to-edge appearance with the **Antigravity two-base-color inset depth effect**:
  1. **Recessed Under-Surface (`bg-sidebar`)**: Outer viewport shell, `PnlHeader`, and the left `AgentStreamPanel` sit flush on the deeper/recessed base color without harsh boxy `border-r` walls.
  2. **Elevated Main Surface (`bg-background` + `rounded-2xl` + `border-border` + `.surface-elevated`)**: Everything to the right of the left sidebar (`PriceChart` + `ActivityTabs` + `OrderBook` + `AgentPanel`) sits inside one unified elevated rounded sheet visibly floating on top of the under-surface with breathing margin around the rounded edges.
- Strictly official `shadcn/ui` + CSS-variable utility classes only (`bg-sidebar`, `bg-background`, `bg-surface`, `border-border`, etc.) — zero hex literals or raw Tailwind palette classes.
- Maintain WCAG AA (>= 4.5:1 text contrast, >= 3:1 UI boundary contrast) and Forced Colors Mode compatibility (explicit `border` alongside layered `box-shadow`).

## Approaches Considered
- **Approach 1 (Selected)**: Left `AgentStreamPanel` + top `PnlHeader` on the recessed `bg-sidebar` under-surface; `[PriceChart + ActivityTabs | OrderBook | AgentPanel]` unified inside one elevated `rounded-2xl` `bg-background` main surface on top of it. Matches user intent ("left sidebar looks like under surface and main is top of it") while keeping trading surfaces unified.
- **Approach 2 (Not Selected)**: Both left `AgentStreamPanel` and right `AgentPanel` recessed on `bg-sidebar` with only center `[Chart + Tabs | OrderBook]` elevated. Deferred in favor of Approach 1.

## Files Touched
- `frontend/src/app/globals.css`: Two-base-color OKLCH tokens for light/dark (`--sidebar` vs `--background`/`--card`), `--radius: 0.625rem`, `--elevated-shadow` layered depth utility.
- `frontend/src/app/page.tsx`: Outer `bg-sidebar` shell + elevated `rounded-2xl` container around Zones 2–4 (exact same responsive column widths).
- `frontend/src/components/PnlHeader.tsx`: Flush recessed `bg-sidebar` top bar + streamlined KPI ribbon + rounded replay pill bar.
- `frontend/src/components/AgentStreamPanel.tsx`: Recessed `bg-sidebar` surface, borderless right edge, rounded turn hover & rounded live status capsule.
- `frontend/src/components/PriceChart.tsx`, `ActivityTabs.tsx`, `OrderBook.tsx`, `AgentPanel.tsx`: Unified `bg-background` elevated surface + quiet internal hairline dividers (`border-border/75`) + softer `rounded-xl` inner wells.
