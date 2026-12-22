"use client";

import { memo, useMemo, useState } from "react";
import { Check, ChevronDown, Search } from "lucide-react";
import { CryptoIcon } from "@/components/CryptoIcon";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { formatCompactVolume, formatPercent, formatPrice } from "@/lib/format";
import type { PositionOut } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

const EMPTY_POSITIONS: PositionOut[] = [];

const MarketOptionRow = memo(function MarketOptionRow({
  symbol,
  isActive,
  positionSide,
  onSelect,
}: {
  symbol: string;
  isActive: boolean;
  positionSide: "LONG" | "SHORT" | null;
  onSelect: (sym: string) => void;
}) {
  const m = useTradingStore((s) => s.markets[symbol]);
  const base = m?.base_asset || symbol.replace(/USDT$/, "");
  const quote = m?.quote_asset || "USDT";
  const pct = m?.change_24h_pct ?? 0;
  const isUp = pct >= 0;

  return (
    <DropdownMenuItem
      onClick={() => onSelect(symbol)}
      className={cn(
        "flex cursor-pointer items-center justify-between gap-3 rounded-md px-2 py-2",
        isActive && "bg-accent",
      )}
    >
      <div className="flex min-w-0 items-center gap-2.5">
        <CryptoIcon symbol={symbol} className="size-5" />
        <div className="min-w-0 leading-tight">
          <div className="flex items-center gap-1.5">
            <span className="text-xs font-semibold text-foreground">{base}</span>
            <span className="text-[10px] text-muted-foreground">/{quote}</span>
            {positionSide ? (
              <span
                title={`Open ${positionSide} position`}
                className={cn(
                  "size-1.5 rounded-full",
                  positionSide === "LONG" ? "bg-positive" : "bg-negative",
                )}
              />
            ) : null}
            {isActive ? (
              <Check className="size-3 text-muted-foreground" />
            ) : null}
          </div>
          <div className="font-mono text-[10px] text-muted-foreground tabular-nums">
            Vol {m ? formatCompactVolume(m.quote_volume_24h) : "--"}
          </div>
        </div>
      </div>

      <div className="text-right font-mono leading-tight tabular-nums">
        <div className="text-xs font-medium text-foreground">
          {m ? formatPrice(m.price) : "--"}
        </div>
        <div
          className={cn(
            "text-[10px] font-medium",
            isUp ? "text-positive" : "text-negative",
          )}
        >
          {m ? formatPercent(pct) : "--"}
        </div>
      </div>
    </DropdownMenuItem>
  );
});

export const MarketSelector = memo(function MarketSelector() {
  const activeSymbol = useTradingStore((s) => s.activeSymbol);
  const marketOrder = useTradingStore((s) => s.marketOrder);
  const positions = useTradingStore((s) => s.portfolio?.positions ?? EMPTY_POSITIONS);
  const selectSymbol = useTradingStore((s) => s.selectSymbol);

  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");

  const positionSideBySymbol = useMemo(() => {
    const map = new Map<string, "LONG" | "SHORT">();
    for (const p of positions) {
      if (p.qty > 0 && (p.side === "LONG" || p.side === "SHORT")) {
        map.set(p.symbol, p.side);
      }
    }
    return map;
  }, [positions]);

  const filteredSymbols = useMemo(() => {
    const q = query.trim().toUpperCase().replace(/\//g, "");
    if (!q) return marketOrder;
    return marketOrder.filter((sym) => sym.includes(q));
  }, [marketOrder, query]);

  const base = activeSymbol.replace(/USDT$/, "");

  const handleSelect = (sym: string) => {
    setOpen(false);
    setQuery("");
    void selectSymbol(sym);
  };

  const handleOpenChange = (nextOpen: boolean) => {
    setOpen(nextOpen);
    if (!nextOpen) {
      setQuery("");
    }
  };

  return (
    <DropdownMenu open={open} onOpenChange={handleOpenChange}>
      <DropdownMenuTrigger
        aria-label={`Select market pair, current ${activeSymbol}`}
        className="inline-flex cursor-pointer items-center gap-2 rounded-lg px-2 py-1 text-left transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <CryptoIcon symbol={activeSymbol} className="size-5" />
        <span className="text-sm font-semibold tracking-tight text-foreground">
          {base}
          <span className="font-normal text-muted-foreground">/USDT</span>
        </span>
        <ChevronDown className="size-3.5 text-muted-foreground" />
      </DropdownMenuTrigger>

      <DropdownMenuContent align="start" sideOffset={6} className="w-72 p-1.5">
        <div className="relative mb-1.5 px-0.5">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
          <Input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (
                e.key !== "Escape" &&
                e.key !== "ArrowDown" &&
                e.key !== "ArrowUp" &&
                e.key !== "Tab"
              ) {
                e.stopPropagation();
              }
            }}
            placeholder="Filter markets…"
            aria-label="Filter markets"
            className="h-7 pl-7 text-xs"
          />
        </div>

        <div className="max-h-64 overflow-y-auto cex-scroll">
          {filteredSymbols.length === 0 ? (
            <div className="px-3 py-5 text-center text-xs text-muted-foreground">
              No matching pairs
            </div>
          ) : (
            filteredSymbols.map((sym) => (
              <MarketOptionRow
                key={sym}
                symbol={sym}
                isActive={sym === activeSymbol}
                positionSide={positionSideBySymbol.get(sym) ?? null}
                onSelect={handleSelect}
              />
            ))
          )}
        </div>
      </DropdownMenuContent>
    </DropdownMenu>
  );
});
