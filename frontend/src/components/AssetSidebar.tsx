"use client";

import { memo, useMemo, useState } from "react";
import { Search } from "lucide-react";
import { Input } from "@/components/ui/input";
import { formatCompactVolume, formatPercent, formatPrice } from "@/lib/format";
import type { PositionOut } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

const EMPTY_POSITIONS: PositionOut[] = [];

interface AssetRowProps {
  symbol: string;
  isActive: boolean;
  isHeld: boolean;
}

/** Atomic per-symbol subscriber so one pair's tick only re-renders its own row */
const AssetRow = memo(function AssetRow({ symbol, isActive, isHeld }: AssetRowProps) {
  const m = useTradingStore((s) => s.markets[symbol]);
  const selectSymbol = useTradingStore((s) => s.selectSymbol);

  const base = m?.base_asset || symbol.replace(/USDT$/, "");
  const quote = m?.quote_asset || "USDT";
  const pct = m?.change_24h_pct ?? 0;
  const isUp = pct >= 0;

  return (
    <button
      type="button"
      onClick={() => void selectSymbol(symbol)}
      aria-current={isActive ? "true" : undefined}
      className={cn(
        "grid w-full cursor-pointer grid-cols-[1fr_auto_auto] items-center gap-2 border-b border-[var(--border-subtle)]/50 px-2.5 py-2 text-left transition-colors hover:bg-[var(--bg-elevated)] focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-amber-400",
        isActive && "bg-[#1a2233] border-l-2 border-l-amber-400 pl-2",
      )}
    >
      <div className="min-w-0">
        <div className="flex items-center gap-1.5">
          <span className="text-xs font-semibold text-[var(--text-primary)]">{base}</span>
          <span className="text-[10px] text-[var(--text-muted)]">/{quote}</span>
          {isHeld ? (
            <span
              title="Open paper position"
              className="h-1.5 w-1.5 rounded-full bg-amber-400"
            />
          ) : null}
        </div>
        <div className="font-mono text-[10px] text-[var(--text-muted)] tabular-nums">
          Vol {m ? formatCompactVolume(m.quote_volume_24h) : "--"}
        </div>
      </div>

      <div className="text-right font-mono text-xs font-medium text-[var(--text-primary)] tabular-nums">
        {m ? formatPrice(m.price) : "--"}
      </div>

      <div
        className={cn(
          "w-14 rounded px-1.5 py-0.5 text-right font-mono text-[11px] font-medium tabular-nums",
          isUp
            ? "bg-[var(--color-up-soft)] text-[var(--color-up)]"
            : "bg-[var(--color-down-soft)] text-[var(--color-down)]",
        )}
      >
        {m ? formatPercent(pct) : "--"}
      </div>
    </button>
  );
});

export const AssetSidebar = memo(function AssetSidebar() {
  const [query, setQuery] = useState("");
  const activeSymbol = useTradingStore((s) => s.activeSymbol);
  const marketOrder = useTradingStore((s) => s.marketOrder);
  const positions = useTradingStore((s) => s.portfolio?.positions ?? EMPTY_POSITIONS);

  const heldSymbols = useMemo(
    () => new Set(positions.filter((p) => p.qty > 0).map((p) => p.symbol)),
    [positions],
  );

  const filteredSymbols = useMemo(() => {
    const q = query.trim().toUpperCase();
    if (!q) return marketOrder;
    return marketOrder.filter((sym) => sym.includes(q));
  }, [marketOrder, query]);

  return (
    <aside className="flex h-full flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-panel)]">
      <div className="border-b border-[var(--border-subtle)] p-2.5">
        <div className="mb-2 flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
            Spot Markets
          </h2>
          <span className="font-mono text-[10px] text-[var(--text-muted)]">
            {filteredSymbols.length} pairs
          </span>
        </div>
        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
          <Input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter pair…"
            aria-label="Search markets"
            className="h-7 pl-7 text-xs"
          />
        </div>
      </div>

      {/* Column headers */}
      <div className="grid grid-cols-[1fr_auto_auto] gap-2 border-b border-[var(--border-subtle)] px-2.5 py-1.5 text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
        <span>Pair</span>
        <span className="text-right">Price</span>
        <span className="w-14 text-right">24h</span>
      </div>

      {/* Pair list */}
      <div className="flex-1 overflow-y-auto cex-scroll">
        {filteredSymbols.map((sym) => (
          <AssetRow
            key={sym}
            symbol={sym}
            isActive={sym === activeSymbol}
            isHeld={heldSymbols.has(sym)}
          />
        ))}

        {filteredSymbols.length === 0 ? (
          <div className="px-3 py-6 text-center text-xs text-[var(--text-muted)]">
            No matching pairs
          </div>
        ) : null}
      </div>
    </aside>
  );
});
