"use client";

import { memo, useEffect, useMemo, useRef } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { formatPrice, formatQty, getPriceDecimals } from "@/lib/format";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

const ROW_HEIGHT = 22;
const MAX_LEVELS = 20;

interface DepthLevel {
  price: number;
  qty: number;
  total: number;
}

interface IndexedBookSide {
  /** Stable slot index Set (0..N-1) so virtual row indices/keys never churn */
  slotIndexes: Set<number>;
  /** O(1) price lookup Set for active levels on this side */
  priceSet: Set<number>;
  /** Slot index -> level data */
  bySlot: Map<number, DepthLevel>;
  maxTotal: number;
}

function buildIndexedSide(
  levels: [number, number][],
  reverseDisplay: boolean,
): IndexedBookSide {
  const sliced = levels.slice(0, MAX_LEVELS);
  const cumulative: DepthLevel[] = [];
  const priceSet = new Set<number>();

  let running = 0;
  for (const [price, qty] of sliced) {
    running += qty;
    priceSet.add(price);
    cumulative.push({ price, qty, total: running });
  }

  const ordered = reverseDisplay ? cumulative.reverse() : cumulative;
  const slotIndexes = new Set<number>();
  const bySlot = new Map<number, DepthLevel>();

  for (let i = 0; i < ordered.length; i += 1) {
    slotIndexes.add(i);
    bySlot.set(i, ordered[i]);
  }

  return {
    slotIndexes,
    priceSet,
    bySlot,
    maxTotal: running,
  };
}

interface VirtualRowProps {
  side: "ask" | "bid";
  price: number;
  qty: number;
  total: number;
  ratio: number;
  decimals: number;
  offsetY: number;
}

const OrderBookRow = memo(function OrderBookRow({
  side,
  price,
  qty,
  total,
  ratio,
  decimals,
  offsetY,
}: VirtualRowProps) {
  const clampedRatio = ratio > 1 ? 1 : ratio < 0 ? 0 : ratio;

  return (
    <div
      style={{
        position: "absolute",
        top: 0,
        left: 0,
        width: "100%",
        height: `${ROW_HEIGHT}px`,
        transform: `translate3d(0, ${offsetY}px, 0)`,
        contain: "layout style paint",
      }}
      className="grid grid-cols-3 items-center gap-1 px-2.5 font-mono text-[11px] tabular-nums hover:bg-white/[0.03]"
    >
      {/* GPU-composited scaleX depth bar: zero layout reflow */}
      <div
        aria-hidden="true"
        style={{
          transform: `scaleX(${clampedRatio})`,
          transformOrigin: "right center",
          willChange: "transform",
        }}
        className={cn(
          "pointer-events-none absolute inset-y-0 right-0 w-full",
          side === "ask" ? "bg-[#f6465d]/14" : "bg-[#0ecb81]/14",
        )}
      />
      <span
        className={cn(
          "relative",
          side === "ask" ? "text-[var(--color-down)]" : "text-[var(--color-up)]",
        )}
      >
        {formatPrice(price, decimals)}
      </span>
      <span className="relative text-right text-[var(--text-primary)]">
        {formatQty(qty)}
      </span>
      <span className="relative text-right text-[var(--text-secondary)]">
        {formatQty(total)}
      </span>
    </div>
  );
});

interface VirtualSideListProps {
  side: "ask" | "bid";
  indexed: IndexedBookSide;
  maxTotal: number;
  decimals: number;
  pinToBottom?: boolean;
}

const VirtualSideList = memo(function VirtualSideList({
  side,
  indexed,
  maxTotal,
  decimals,
  pinToBottom = false,
}: VirtualSideListProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const pinnedOnceRef = useRef(false);
  const count = indexed.slotIndexes.size;

  const virtualizer = useVirtualizer({
    count,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_HEIGHT,
    overscan: 6,
    // Fixed stable index keys backed by slotIndexes Set so DOM nodes never unmount/remount
    getItemKey: (index) => index,
  });

  // For asks, scroll to the bottom on initial fill so lowest ask sits immediately above the spread
  useEffect(() => {
    if (!pinToBottom) return;
    const el = scrollRef.current;
    if (!el) return;
    if (count === 0) {
      pinnedOnceRef.current = false;
      return;
    }
    if (!pinnedOnceRef.current) {
      pinnedOnceRef.current = true;
      el.scrollTop = el.scrollHeight;
    }
  }, [pinToBottom, count]);

  const virtualItems = virtualizer.getVirtualItems();

  return (
    <div
      ref={scrollRef}
      className="min-h-0 flex-1 overflow-y-auto cex-scroll"
      style={{ contain: "strict" }}
    >
      {count === 0 ? (
        <div className="py-6 text-center text-[11px] text-[var(--text-muted)]">
          Waiting for {side === "ask" ? "asks" : "bids"}…
        </div>
      ) : (
        <div
          style={{
            height: `${virtualizer.getTotalSize()}px`,
            width: "100%",
            position: "relative",
          }}
        >
          {virtualItems.map((vRow) => {
            const level = indexed.bySlot.get(vRow.index);
            if (!level) return null;
            return (
              <OrderBookRow
                key={vRow.key}
                side={side}
                price={level.price}
                qty={level.qty}
                total={level.total}
                ratio={maxTotal > 0 ? level.total / maxTotal : 0}
                decimals={decimals}
                offsetY={vRow.start}
              />
            );
          })}
        </div>
      )}
    </div>
  );
});

const MidPriceSpreadBar = memo(function MidPriceSpreadBar({
  decimals,
}: {
  decimals: number;
}) {
  const price = useTradingStore((s) => s.markets[s.activeSymbol]?.price);
  const change24h = useTradingStore((s) => s.markets[s.activeSymbol]?.change_24h_pct ?? 0);
  const spread = useTradingStore((s) => s.orderBook?.spread);
  const spreadBps = useTradingStore((s) => s.orderBook?.spread_bps);

  const isUp = change24h >= 0;

  return (
    <div className="flex shrink-0 items-center justify-between border-y border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2.5 py-1.5">
      <span
        className={cn(
          "font-mono text-sm font-bold tabular-nums",
          isUp ? "text-[var(--color-up)]" : "text-[var(--color-down)]",
        )}
      >
        {price !== undefined ? formatPrice(price, decimals) : "--"}
      </span>
      <span className="font-mono text-[10px] text-[var(--text-secondary)] tabular-nums">
        Spread{" "}
        {spread !== undefined && spreadBps !== undefined
          ? `${formatPrice(spread, decimals)} (${spreadBps.toFixed(1)} bps)`
          : "--"}
      </span>
    </div>
  );
});

export const OrderBook = memo(function OrderBook() {
  const activeSymbol = useTradingStore((s) => s.activeSymbol);
  const orderBook = useTradingStore((s) => s.orderBook);

  const baseAsset = activeSymbol.replace(/USDT$/, "");
  const refPrice = orderBook?.bids?.[0]?.[0] ?? orderBook?.asks?.[0]?.[0] ?? 100;
  const decimals = getPriceDecimals(refPrice);

  const { asks, bids, maxTotal } = useMemo(() => {
    const askSide = buildIndexedSide(orderBook?.asks ?? [], true);
    const bidSide = buildIndexedSide(orderBook?.bids ?? [], false);
    const max = Math.max(askSide.maxTotal, bidSide.maxTotal, 1e-9);
    return { asks: askSide, bids: bidSide, maxTotal: max };
  }, [orderBook]);

  return (
    <section
      aria-label="Order book"
      className="flex h-full flex-col border-l border-[var(--border-subtle)] bg-[var(--bg-panel)]"
    >
      <div className="flex shrink-0 items-center justify-between border-b border-[var(--border-subtle)] px-2.5 py-2">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
          Order Book
        </h2>
        <span className="font-mono text-[10px] text-[var(--text-muted)]">
          L2 · {asks.priceSet.size + bids.priceSet.size} lvls
        </span>
      </div>

      {/* Column Headers */}
      <div className="grid shrink-0 grid-cols-3 gap-1 border-b border-[var(--border-subtle)] px-2.5 py-1.5 text-[10px] font-medium text-[var(--text-muted)]">
        <span>Price (USDT)</span>
        <span className="text-right">Size ({baseAsset})</span>
        <span className="text-right">Total</span>
      </div>

      {/* Virtualized Asks */}
      <VirtualSideList
        side="ask"
        indexed={asks}
        maxTotal={maxTotal}
        decimals={decimals}
        pinToBottom
      />

      {/* Mid-Price & Spread Bar (isolated from depth list renders) */}
      <MidPriceSpreadBar decimals={decimals} />

      {/* Virtualized Bids */}
      <VirtualSideList
        side="bid"
        indexed={bids}
        maxTotal={maxTotal}
        decimals={decimals}
      />
    </section>
  );
});
