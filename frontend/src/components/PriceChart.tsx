"use client";

import { memo, useEffect, useMemo, useRef, useState } from "react";
import type { Chart, KLineData, Period } from "klinecharts";
import { Loader2 } from "lucide-react";
import { useTheme } from "next-themes";
import { MarketSelector } from "@/components/MarketSelector";
import {
  formatCompactVolume,
  formatPercent,
  formatPrice,
  getPriceDecimals,
  parseUtcMs,
} from "@/lib/format";
import {
  getCachedTradeMarkerColors,
  resolveChartFontFamily,
  resolveChartTheme,
  resolveTradeMarkerColors,
} from "@/lib/theme";
import {
  SUPPORTED_TIMEFRAMES,
  type Candle,
  type Timeframe,
  type TradeOut,
} from "@/lib/types";
import { cn } from "@/lib/utils";
import {
  getCachedCandles,
  subscribeLiveKline,
  useTradingStore,
} from "@/store/tradingStore";

interface TradeMarkerData {
  side: "BUY" | "SELL";
  price: number;
  qty: number;
}

function timeframeToPeriod(tf: Timeframe): Period {
  switch (tf) {
    case "1m":
      return { type: "minute", span: 1 };
    case "5m":
      return { type: "minute", span: 5 };
    case "15m":
      return { type: "minute", span: 15 };
    case "1h":
      return { type: "hour", span: 1 };
    case "4h":
      return { type: "hour", span: 4 };
    case "1d":
      return { type: "day", span: 1 };
  }
}

function toKLineData(c: Candle): KLineData {
  return {
    timestamp: c.open_time_ms,
    open: c.open,
    high: c.high,
    low: c.low,
    close: c.close,
    volume: c.volume,
    turnover: c.quote_volume,
  };
}

function ensureTradeMarkerOverlayRegistered(
  kline: typeof import("klinecharts"),
): void {
  if (kline.getOverlayClass("tradeExecutionMarker")) return;

  kline.registerOverlay<TradeMarkerData>({
    name: "tradeExecutionMarker",
    totalStep: 1,
    lock: true,
    needDefaultPointFigure: false,
    needDefaultXAxisFigure: false,
    needDefaultYAxisFigure: false,
    createPointFigures: ({ coordinates, overlay }) => {
      const pt = coordinates[0];
      if (!pt) return [];
      const data = overlay.extendData;
      const isBuy = data?.side === "BUY";
      const colors = getCachedTradeMarkerColors();
      const color = isBuy ? colors.buyColor : colors.sellColor;
      const bg = isBuy ? colors.buyBg : colors.sellBg;
      const textColor = isBuy ? colors.buyText : colors.sellText;
      const dir = isBuy ? 1 : -1;
      const triTipY = pt.y + dir * 6;
      const triBaseY = pt.y + dir * 14;
      const tagY = pt.y + dir * 18;

      return [
        {
          type: "polygon",
          attrs: {
            coordinates: [
              { x: pt.x, y: triTipY },
              { x: pt.x - 5, y: triBaseY },
              { x: pt.x + 5, y: triBaseY },
            ],
          },
          styles: {
            style: "fill",
            color,
          },
          ignoreEvent: true,
        },
        {
          type: "text",
          attrs: {
            x: pt.x,
            y: tagY,
            text: isBuy ? "B" : "S",
            align: "center",
            baseline: isBuy ? "top" : "bottom",
          },
          styles: {
            color: textColor,
            backgroundColor: bg,
            borderRadius: 3,
            paddingLeft: 5,
            paddingRight: 5,
            paddingTop: 2,
            paddingBottom: 2,
            size: 10,
            family: resolveChartFontFamily(),
            weight: "bold",
          },
          ignoreEvent: true,
        },
      ];
    },
  });
}

function snapTradeTimestamp(trade: TradeOut, candles: Candle[]): number | null {
  if (candles.length === 0) return null;
  const tradeMs = parseUtcMs(trade.executed_at);
  if (Number.isNaN(tradeMs)) return candles[candles.length - 1].open_time_ms;

  const first = candles[0];
  const last = candles[candles.length - 1];
  if (tradeMs < first.open_time_ms) return null;
  if (tradeMs >= last.open_time_ms) return last.open_time_ms;

  let lo = 0;
  let hi = candles.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (candles[mid].open_time_ms <= tradeMs) {
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  const idx = Math.max(0, hi);
  return candles[idx].open_time_ms;
}

/** Isolated ticker bar so price ticks never re-render the KLineChart canvas component */
const ChartHeader = memo(function ChartHeader() {
  const activeSymbol = useTradingStore((s) => s.activeSymbol);
  const activeInterval = useTradingStore((s) => s.activeInterval);
  const market = useTradingStore((s) => s.markets[s.activeSymbol]);
  const trades = useTradingStore((s) => s.trades);
  const selectInterval = useTradingStore((s) => s.selectInterval);

  const symbolTradeCount = useMemo(() => {
    let n = 0;
    for (const t of trades) {
      if (t.symbol.toUpperCase() === activeSymbol) n += 1;
    }
    return n;
  }, [trades, activeSymbol]);

  const changePct = market?.change_24h_pct ?? 0;
  const isUp = changePct >= 0;

  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border/75 bg-background px-3.5 py-2.5">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
        <div className="flex items-center gap-2">
          <MarketSelector />
          <span
            className={cn(
              "font-mono text-base font-semibold tabular-nums",
              isUp ? "text-positive" : "text-negative",
            )}
          >
            {market ? formatPrice(market.price) : "--"}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px]">
          <StatInline
            label="24h Chg"
            value={market ? formatPercent(changePct) : "--"}
            className={isUp ? "text-positive" : "text-negative"}
          />
          <StatInline
            label="24h High"
            value={market ? formatPrice(market.high_24h) : "--"}
          />
          <StatInline
            label="24h Low"
            value={market ? formatPrice(market.low_24h) : "--"}
          />
          <StatInline
            label="24h Vol"
            value={market ? `${formatCompactVolume(market.quote_volume_24h)} USDT` : "--"}
          />
        </div>
      </div>

      {/* Right Controls: Fills Legend + Timeframe Switcher */}
      <div className="flex items-center gap-2">
        {symbolTradeCount > 0 ? (
          <div className="flex items-center gap-2 rounded-md border border-border bg-surface px-2 py-0.5 text-[10px] text-muted-foreground">
            <span className="inline-flex items-center gap-1">
              <span className="inline-block size-1.5 rounded-xs bg-positive" />
              B
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="inline-block size-1.5 rounded-xs bg-negative" />
              S
            </span>
            <span className="font-mono tabular-nums">({symbolTradeCount})</span>
          </div>
        ) : null}

        <div
          role="group"
          aria-label="Chart timeframe"
          className="flex items-center gap-0.5 rounded-md bg-muted p-0.5"
        >
          {SUPPORTED_TIMEFRAMES.map((tf) => {
            const selected = tf === activeInterval;
            return (
              <button
                key={tf}
                type="button"
                onClick={() => void selectInterval(tf)}
                aria-pressed={selected}
                className={cn(
                  "cursor-pointer rounded px-2 py-0.5 font-mono text-[11px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  selected
                    ? "bg-background text-foreground shadow-xs"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                {tf}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
});

/** Zero-rerender KLineChart canvas: never subscribes to ticker prices or live candles */
const ChartCanvas = memo(function ChartCanvas() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<Chart | null>(null);
  const subscribeBarCbRef = useRef<((data: KLineData) => void) | null>(null);
  const [chartReady, setChartReady] = useState(false);

  const { resolvedTheme } = useTheme();
  const activeSymbol = useTradingStore((s) => s.activeSymbol);
  const activeInterval = useTradingStore((s) => s.activeInterval);
  const candlesRevision = useTradingStore((s) => s.candlesRevision);
  const loadingChart = useTradingStore((s) => s.loadingChart);
  const trades = useTradingStore((s) => s.trades);

  const symbolTrades = useMemo(
    () => trades.filter((t) => t.symbol.toUpperCase() === activeSymbol),
    [trades, activeSymbol],
  );

  // Initialize KLineChart once with rAF-debounced resize
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    let cancelled = false;
    let klineMod: typeof import("klinecharts") | null = null;
    let resizeRaf: number | null = null;

    const resizeObserver = new ResizeObserver(() => {
      if (resizeRaf !== null) return;
      resizeRaf = requestAnimationFrame(() => {
        resizeRaf = null;
        chartRef.current?.resize();
      });
    });

    void import("klinecharts").then((kline) => {
      if (cancelled || !containerRef.current) return;
      klineMod = kline;
      ensureTradeMarkerOverlayRegistered(kline);

      const chart = kline.init(containerRef.current, {
        styles: resolveChartTheme(),
        zoomAnchor: "cursor",
      });
      if (!chart) return;

      chartRef.current = chart;
      chart.createIndicator("VOL", false);
      chart.setDataLoader({
        getBars: ({ type, callback }) => {
          if (type === "init") {
            callback(getCachedCandles().map(toKLineData), false);
          } else {
            callback([], false);
          }
        },
        subscribeBar: ({ callback }) => {
          subscribeBarCbRef.current = callback;
        },
        unsubscribeBar: () => {
          subscribeBarCbRef.current = null;
        },
      });

      resizeObserver.observe(containerRef.current);
      setChartReady(true);

      // Re-apply canvas styles once AlloVariable.woff2 finishes loading so Canvas2D repaints with Allo
      if (typeof document !== "undefined" && "fonts" in document) {
        void document.fonts.ready.then(() => {
          if (!cancelled && chartRef.current) {
            chartRef.current.setStyles(resolveChartTheme());
          }
        });
      }
    });

    return () => {
      cancelled = true;
      setChartReady(false);
      if (resizeRaf !== null) cancelAnimationFrame(resizeRaf);
      resizeObserver.disconnect();
      subscribeBarCbRef.current = null;
      if (chartRef.current && klineMod) {
        klineMod.dispose(el);
      }
      chartRef.current = null;
    };
  }, []);

  // Re-sync KLineChart canvas styles & cached marker colors dynamically whenever theme flips
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !chartReady) return;
    const raf = requestAnimationFrame(() => {
      resolveTradeMarkerColors();
      chart.setStyles(resolveChartTheme());
    });
    return () => cancelAnimationFrame(raf);
  }, [chartReady, resolvedTheme]);

  // Reload full series ONLY when candlesRevision increments (initial load, symbol or timeframe switch)
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !chartReady) return;
    const candles = getCachedCandles();
    if (candles.length === 0) return;

    const latestClose = candles[candles.length - 1]?.close ?? 100;
    chart.setSymbol({
      ticker: activeSymbol,
      pricePrecision: getPriceDecimals(latestClose),
      volumePrecision: 4,
    });
    chart.setPeriod(timeframeToPeriod(activeInterval));
    chart.resetData();
  }, [chartReady, candlesRevision, activeSymbol, activeInterval]);

  // Imperative rAF-coalesced live kline subscription (ZERO React re-renders per tick)
  useEffect(() => {
    if (!chartReady) return;

    let pendingBar: Candle | null = null;
    let rafId: number | null = null;

    const unsubscribe = subscribeLiveKline((candle) => {
      pendingBar = candle;
      if (rafId !== null) return;
      rafId = requestAnimationFrame(() => {
        rafId = null;
        if (pendingBar && subscribeBarCbRef.current) {
          subscribeBarCbRef.current(toKLineData(pendingBar));
          pendingBar = null;
        }
      });
    });

    return () => {
      unsubscribe();
      if (rafId !== null) cancelAnimationFrame(rafId);
    };
  }, [chartReady]);

  // Update BUY / SELL execution markers ONLY when fills, chart series, or theme change
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !chartReady) return;

    chart.removeOverlay({ groupId: "trade-markers" });
    const candles = getCachedCandles();
    if (candles.length === 0 || symbolTrades.length === 0) return;

    const overlays = symbolTrades
      .slice(0, 60)
      .map((trade) => {
        const ts = snapTradeTimestamp(trade, candles);
        if (ts === null) return null;
        return {
          name: "tradeExecutionMarker",
          groupId: "trade-markers",
          lock: true,
          points: [{ timestamp: ts, value: trade.price }],
          extendData: {
            side: trade.side,
            price: trade.price,
            qty: trade.qty,
          } satisfies TradeMarkerData,
        };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null);

    if (overlays.length > 0) {
      chart.createOverlay(overlays);
    }
  }, [chartReady, candlesRevision, symbolTrades, activeSymbol, activeInterval, resolvedTheme]);

  return (
    <div className="relative min-h-0 flex-1 bg-background" style={{ contain: "strict" }}>
      <div ref={containerRef} className="h-full w-full" />

      {loadingChart ? (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-background/70 backdrop-blur-[1px]">
          <div className="flex items-center gap-2 rounded-md border border-border bg-card px-3 py-1.5 text-xs text-muted-foreground shadow-sm">
            <Loader2 className="size-3.5 animate-spin text-foreground" />
            <span>
              Loading {activeSymbol} ({activeInterval})…
            </span>
          </div>
        </div>
      ) : null}
    </div>
  );
});

export const PriceChart = memo(function PriceChart() {
  return (
    <section className="flex h-full min-h-[340px] flex-col bg-background">
      <ChartHeader />
      <ChartCanvas />
    </section>
  );
});

function StatInline({
  label,
  value,
  className,
}: {
  label: string;
  value: string;
  className?: string;
}) {
  return (
    <div className="flex flex-col leading-tight">
      <span className="text-[10px] text-muted-foreground">{label}</span>
      <span
        className={cn(
          "font-mono text-[11px] font-medium text-foreground tabular-nums",
          className,
        )}
      >
        {value}
      </span>
    </div>
  );
}
