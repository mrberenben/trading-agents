"use client";

import { memo, useEffect, useMemo, useRef } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { formatPrice, getPriceDecimals } from "@/lib/format";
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

function getBookQtyDecimals(refPrice: number): number {
  if (!Number.isFinite(refPrice) || refPrice <= 0) return 4;
  if (refPrice >= 10000) return 5;
  if (refPrice >= 500) return 4;
  if (refPrice >= 10) return 3;
  if (refPrice >= 1) return 2;
  return 1;
}

function formatBookQty(qty: number, decimals: number): string {
  if (!Number.isFinite(qty)) return "--";
  const d = qty >= 1000 ? Math.min(decimals, 2) : decimals;
  return qty.toLocaleString("en-US", {
    minimumFractionDigits: d,
    maximumFractionDigits: d,
  });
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
  priceDecimals: number;
  qtyDecimals: number;
  offsetY: number;
}

const OrderBookRow = memo(function OrderBookRow({
  side,
  price,
  qty,
  total,
  ratio,
  priceDecimals,
  qtyDecimals,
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
      className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)_minmax(0,1fr)] items-center gap-1 px-2.5 font-mono text-[11px] tabular-nums transition-colors duration-100 hover:bg-accent/45"
    >
      {/* GPU-composited scaleX depth bar with quick smooth transition */}
      <div
        aria-hidden="true"
        style={{
          transform: `scaleX(${clampedRatio})`,
          transformOrigin: "right center",
          willChange: "transform",
        }}
        className={cn(
          "pointer-events-none absolute inset-y-[1px] right-0 w-full motion-safe:transition-transform motion-safe:duration-150 motion-safe:ease-out",
          side === "ask" ? "bg-negative/12" : "bg-positive/12",
        )}
      />
      <span
        className={cn(
          "relative font-medium",
          side === "ask" ? "text-negative" : "text-positive",
        )}
      >
        {formatPrice(price, priceDecimals)}
      </span>
      <span className="relative text-right font-medium text-foreground">
        {formatBookQty(qty, qtyDecimals)}
      </span>
      <span className="relative text-right font-medium text-foreground">
        {formatBookQty(total, qtyDecimals)}
      </span>
    </div>
  );
});

interface VirtualSideListProps {
  side: "ask" | "bid";
  indexed: IndexedBookSide;
  sideMaxTotal: number;
  priceDecimals: number;
  qtyDecimals: number;
  pinToBottom?: boolean;
}

const VirtualSideList = memo(function VirtualSideList({
  side,
  indexed,
  sideMaxTotal,
  priceDecimals,
  qtyDecimals,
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
    getItemKey: (index) => index,
  });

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
        <div className="py-6 text-center text-[11px] text-muted-foreground">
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
                ratio={sideMaxTotal > 0 ? level.total / sideMaxTotal : 0}
                priceDecimals={priceDecimals}
                qtyDecimals={qtyDecimals}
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
  const change24h = useTradingStore(
    (s) => s.markets[s.activeSymbol]?.change_24h_pct ?? 0,
  );
  const tickDirection = useTradingStore((s) => s.priceDirection[s.activeSymbol]);
  const spread = useTradingStore((s) => s.orderBook?.spread);
  const spreadBps = useTradingStore((s) => s.orderBook?.spread_bps);

  const isUp = tickDirection ? tickDirection === "up" : change24h >= 0;

  return (
    <div className="flex shrink-0 items-baseline justify-between gap-2 px-2.5 py-2">
      <span
        className={cn(
          "shrink-0 font-mono text-[17px] leading-none font-bold tracking-tight tabular-nums transition-colors duration-150",
          isUp ? "text-positive" : "text-negative",
        )}
      >
        {price !== undefined ? formatPrice(price, decimals) : "--"}
      </span>
      <span className="truncate font-mono text-[10px] text-muted-foreground tabular-nums">
        {spread !== undefined && spreadBps !== undefined
          ? `${formatPrice(spread, decimals)} (${spreadBps.toFixed(1)} bps)`
          : "--"}
      </span>
    </div>
  );
});

interface OrderBookRatioBarProps {
  bidTotal: number;
  askTotal: number;
}

const RATIO_MIN_SIDE_PX = 82;

const OrderBookRatioBar = memo(function OrderBookRatioBar({
  bidTotal,
  askTotal,
}: OrderBookRatioBarProps) {
  const totalVol = bidTotal + askTotal;
  const hasDepth = totalVol > 0;
  const bidPct = hasDepth ? (bidTotal / totalVol) * 100 : 50;
  const askPct = hasDepth ? 100 - bidPct : 50;
  const clampedBidPct = Math.min(100, Math.max(0, bidPct));
  const splitExpr = `clamp(${RATIO_MIN_SIDE_PX}px, ${clampedBidPct.toFixed(2)}%, calc(100% - ${RATIO_MIN_SIDE_PX}px))`;

  return (
    <div className="shrink-0 px-2.5 py-2">
      <div
        role="img"
        aria-label={`Order book buy and sell ratio: Buy ${bidPct.toFixed(2)} percent, Sell ${askPct.toFixed(2)} percent`}
        className="relative flex h-5 w-full items-center justify-between overflow-hidden rounded-[3px] select-none"
      >
        {/* Buy (left) slanted fill — GPU-composited translate3d transition with min-width */}
        <div
          aria-hidden="true"
          style={{
            transform: `translate3d(calc(${splitExpr} - 100%), 0, 0)`,
            willChange: "transform",
          }}
          className="pointer-events-none absolute inset-0 motion-safe:transition-transform motion-safe:duration-150 motion-safe:ease-out"
        >
          <div
            className="h-full w-full bg-positive/12"
            style={{
              clipPath: "polygon(0 0, 100% 0, calc(100% - 6px) 100%, 0 100%)",
            }}
          />
        </div>

        {/* Sell (right) slanted fill — GPU-composited translate3d transition with min-width */}
        <div
          aria-hidden="true"
          style={{
            transform: `translate3d(calc(${splitExpr} - 2px), 0, 0)`,
            willChange: "transform",
          }}
          className="pointer-events-none absolute inset-0 motion-safe:transition-transform motion-safe:duration-150 motion-safe:ease-out"
        >
          <div
            className="h-full w-full bg-negative/12"
            style={{
              clipPath: "polygon(6px 0, 100% 0, 100% 100%, 0 100%)",
            }}
          />
        </div>

        {/* Buy badge & percentage */}
        <div className="relative z-10 flex items-center gap-1.5">
          <span className="flex size-5 shrink-0 items-center justify-center rounded-[3px] border border-positive/60 bg-background/45 text-[11px] font-semibold text-positive">
            B
          </span>
          <span className="font-mono text-[11px] font-medium text-positive tabular-nums">
            {bidPct.toFixed(2)}%
          </span>
        </div>

        {/* Sell percentage & badge */}
        <div className="relative z-10 flex items-center gap-1.5">
          <span className="font-mono text-[11px] font-medium text-negative tabular-nums">
            {askPct.toFixed(2)}%
          </span>
          <span className="flex size-5 shrink-0 items-center justify-center rounded-[3px] border border-negative/60 bg-background/45 text-[11px] font-semibold text-negative">
            S
          </span>
        </div>
      </div>
    </div>
  );
});

export const OrderBook = memo(function OrderBook() {
  const activeSymbol = useTradingStore((s) => s.activeSymbol);
  const orderBook = useTradingStore((s) => s.orderBook);

  const baseAsset = activeSymbol.replace(/USDT$/, "");
  const refPrice =
    orderBook?.bids?.[0]?.[0] ?? orderBook?.asks?.[0]?.[0] ?? 100;
  const priceDecimals = getPriceDecimals(refPrice);
  const qtyDecimals = getBookQtyDecimals(refPrice);

  const { asks, bids } = useMemo(() => {
    const askSide = buildIndexedSide(orderBook?.asks ?? [], true);
    const bidSide = buildIndexedSide(orderBook?.bids ?? [], false);
    return { asks: askSide, bids: bidSide };
  }, [orderBook]);

  return (
    <section
      aria-label="Order book"
      className="flex h-full flex-col bg-background lg:border-l lg:border-border/75"
    >
      <div className="flex shrink-0 items-center justify-between border-b border-border/75 px-3 py-2">
        <h2 className="text-xs font-semibold tracking-tight text-foreground">
          Order Book
        </h2>
        <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
          L2 · {asks.priceSet.size + bids.priceSet.size} lvls
        </span>
      </div>

      {/* Column Headers */}
      <div className="grid shrink-0 grid-cols-3 gap-1 px-2.5 pt-2 pb-1 text-[10px] font-medium text-muted-foreground">
        <span>Price (USDT)</span>
        <span className="text-right">Amount ({baseAsset})</span>
        <span className="text-right">Total ({baseAsset})</span>
      </div>

      {/* Virtualized Asks */}
      <VirtualSideList
        side="ask"
        indexed={asks}
        sideMaxTotal={Math.max(asks.maxTotal, 1e-9)}
        priceDecimals={priceDecimals}
        qtyDecimals={qtyDecimals}
        pinToBottom
      />

      {/* Mid-Price & Spread Bar (isolated from depth list renders) */}
      <MidPriceSpreadBar decimals={priceDecimals} />

      {/* Virtualized Bids */}
      <VirtualSideList
        side="bid"
        indexed={bids}
        sideMaxTotal={Math.max(bids.maxTotal, 1e-9)}
        priceDecimals={priceDecimals}
        qtyDecimals={qtyDecimals}
      />

      {/* Buy / Sell Imbalance Ratio Bar */}
      <OrderBookRatioBar bidTotal={bids.maxTotal} askTotal={asks.maxTotal} />
    </section>
  );
});
