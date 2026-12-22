"use client";

import { memo, useEffect, useId, useMemo, useRef, useState } from "react";
import { formatCurrency, formatPercent, formatTime } from "@/lib/format";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

const PAD_L = 12;
const PAD_R = 56;
const PAD_T = 12;
const PAD_B = 22;

interface ChartPoint {
  ts: string;
  equity: number;
  benchmark: number;
  realizedPnl: number;
  unrealizedPnl: number;
}

function formatAxisPrice(val: number, span: number): string {
  const abs = Math.abs(val);
  if (abs >= 10_000 || span >= 500) {
    return `$${val.toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
  }
  if (span >= 20) {
    return `$${val.toLocaleString("en-US", {
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    })}`;
  }
  return `$${val.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

export const EquityCurveChart = memo(function EquityCurveChart() {
  const snapshots = useTradingStore((s) => s.equitySnapshots);
  const portfolio = useTradingStore((s) => s.portfolio);
  const runId = useTradingStore((s) => s.agentStatus?.run?.id);
  const runSymbol = useTradingStore((s) => s.agentStatus?.run?.symbol ?? s.activeSymbol);

  const gradBaseId = useId();
  const plotWrapRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState<{ width: number; height: number }>({
    width: 640,
    height: 150,
  });
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  useEffect(() => {
    const el = plotWrapRef.current;
    if (!el) return;

    const update = () => {
      const rect = el.getBoundingClientRect();
      const nextW = Math.max(160, Math.round(rect.width));
      const nextH = Math.max(100, Math.round(rect.height));
      setSize((prev) =>
        prev.width === nextW && prev.height === nextH
          ? prev
          : { width: nextW, height: nextH },
      );
    };

    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const initialCapital = portfolio?.initial_capital ?? 100;

  const points = useMemo<ChartPoint[]>(() => {
    if (snapshots.length > 0) {
      const mapped = snapshots.map((snap) => ({
        ts: snap.timestamp,
        equity: snap.total_equity,
        benchmark: snap.benchmark_equity,
        realizedPnl: snap.realized_pnl,
        unrealizedPnl: snap.unrealized_pnl,
      }));
      if (mapped.length === 1) {
        return [mapped[0], { ...mapped[0] }];
      }
      return mapped;
    }
    if (portfolio) {
      const nowIso = new Date().toISOString();
      return [
        {
          ts: nowIso,
          equity: portfolio.initial_capital,
          benchmark: portfolio.initial_capital,
          realizedPnl: 0,
          unrealizedPnl: 0,
        },
        {
          ts: nowIso,
          equity: portfolio.total_equity,
          benchmark: portfolio.benchmark_equity,
          realizedPnl: portfolio.realized_pnl,
          unrealizedPnl: portfolio.unrealized_pnl,
        },
      ];
    }
    return [];
  }, [snapshots, portfolio]);

  const { width, height } = size;
  const plotW = Math.max(40, width - PAD_L - PAD_R);
  const plotH = Math.max(40, height - PAD_T - PAD_B);

  const geometry = useMemo(() => {
    if (points.length === 0) return null;

    let minVal = initialCapital;
    let maxVal = initialCapital;
    for (const p of points) {
      if (p.equity < minVal) minVal = p.equity;
      if (p.equity > maxVal) maxVal = p.equity;
      if (p.benchmark < minVal) minVal = p.benchmark;
      if (p.benchmark > maxVal) maxVal = p.benchmark;
    }

    const rawSpan = maxVal - minVal;
    const minSpan = Math.max(initialCapital * 0.01, 1);
    const pad = rawSpan < minSpan ? (minSpan - rawSpan) / 2 : rawSpan * 0.14;
    const yMin = minVal - pad;
    const yMax = maxVal + pad;
    const yRange = Math.max(yMax - yMin, 1e-6);

    const n = points.length;
    const toX = (i: number) =>
      PAD_L + (n <= 1 ? plotW : (i / (n - 1)) * plotW);
    const toY = (val: number) =>
      PAD_T + plotH - ((val - yMin) / yRange) * plotH;

    const eqCoords = points.map((p, i) => ({ x: toX(i), y: toY(p.equity) }));
    const bhCoords = points.map((p, i) => ({ x: toX(i), y: toY(p.benchmark) }));

    const eqPath = eqCoords
      .map((pt, i) => `${i === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
      .join(" ");
    const bhPath = bhCoords
      .map((pt, i) => `${i === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
      .join(" ");

    const areaBottom = (PAD_T + plotH).toFixed(1);
    const areaPath =
      `${eqPath} L${eqCoords[eqCoords.length - 1].x.toFixed(1)},${areaBottom} ` +
      `L${eqCoords[0].x.toFixed(1)},${areaBottom} Z`;

    const baselineY = toY(initialCapital);

    const yTickCount = plotH >= 130 ? 4 : 3;
    const gridTicks = Array.from({ length: yTickCount }, (_, idx) => {
      const frac = idx / (yTickCount - 1);
      const val = yMin + frac * yRange;
      return { val, y: toY(val) };
    });

    const xTickCount = Math.max(2, Math.min(5, Math.floor(plotW / 145) + 1));
    const xTicks = Array.from({ length: xTickCount }, (_, idx) => {
      const ptIdx =
        xTickCount === 1
          ? 0
          : Math.round((idx / (xTickCount - 1)) * (n - 1));
      return {
        x: toX(ptIdx),
        label: formatTime(points[ptIdx].ts),
        anchor:
          idx === 0
            ? ("start" as const)
            : idx === xTickCount - 1
              ? ("end" as const)
              : ("middle" as const),
      };
    });

    return {
      eqCoords,
      bhCoords,
      eqPath,
      bhPath,
      areaPath,
      baselineY,
      gridTicks,
      xTicks,
      yRange,
    };
  }, [points, initialCapital, plotW, plotH]);

  if (!geometry || points.length === 0) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-xs text-muted-foreground">
        Start a simulation run or place a paper order to track equity vs Buy &amp; Hold.
      </div>
    );
  }

  const latest = points[points.length - 1];
  const activeIdx =
    hoverIdx !== null && hoverIdx >= 0 && hoverIdx < points.length
      ? hoverIdx
      : points.length - 1;
  const inspected = points[activeIdx];

  const stratRetPct =
    initialCapital > 0
      ? ((inspected.equity - initialCapital) / initialCapital) * 100
      : 0;
  const bhRetPct =
    initialCapital > 0
      ? ((inspected.benchmark - initialCapital) / initialCapital) * 100
      : 0;
  const alphaPct = stratRetPct - bhRetPct;
  const latestUp = latest.equity >= initialCapital;

  const eqStroke = latestUp ? "var(--positive)" : "var(--negative)";
  const gradId = `${gradBaseId}-${latestUp ? "up" : "down"}`;

  const handlePointerMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const localX = e.clientX - rect.left;
    const rel = Math.max(0, Math.min(1, (localX - PAD_L) / plotW));
    const idx = Math.round(rel * (points.length - 1));
    setHoverIdx(idx);
  };

  const handleKeyDown = (e: React.KeyboardEvent<SVGSVGElement>) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setHoverIdx((prev) => Math.max(0, (prev ?? points.length - 1) - 1));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setHoverIdx((prev) =>
        Math.min(points.length - 1, (prev ?? points.length - 1) + 1),
      );
    } else if (e.key === "Escape") {
      setHoverIdx(null);
    }
  };

  const activeEqPt = geometry.eqCoords[activeIdx];
  const activeBhPt = geometry.bhCoords[activeIdx];
  const tooltipOnLeft = activeEqPt ? activeEqPt.x > PAD_L + plotW * 0.62 : false;

  return (
    <figure className="flex min-h-0 flex-1 flex-col">
      {/* Quiet, flat summary strip */}
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 border-b border-border/50 px-3.5 py-2">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono tabular-nums">
          <div className="flex items-baseline gap-1.5">
            <span
              className={cn(
                "inline-block size-1.5 -translate-y-[1px] rounded-full",
                latestUp ? "bg-positive" : "bg-negative",
              )}
              aria-hidden="true"
            />
            <span className="text-sm font-semibold text-foreground">
              {formatCurrency(inspected.equity)}
            </span>
            <span
              className={cn(
                "text-xs font-medium",
                stratRetPct >= 0 ? "text-positive" : "text-negative",
              )}
            >
              {formatPercent(stratRetPct)}
            </span>
          </div>

          <span className="h-3 w-px bg-border" aria-hidden="true" />

          <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
            <span
              className="inline-block w-2.5 border-t border-dashed border-muted-foreground/70"
              aria-hidden="true"
            />
            <span className="font-sans">Buy &amp; Hold</span>
            <span className="text-foreground/85">
              {formatCurrency(inspected.benchmark)}
            </span>
            <span>{formatPercent(bhRetPct)}</span>
          </div>

          <span className="h-3 w-px bg-border" aria-hidden="true" />

          <div className="flex items-center gap-1 text-[11px]">
            <span className="font-sans text-muted-foreground">Alpha</span>
            <span
              className={cn(
                "font-medium",
                alphaPct >= 0 ? "text-positive" : "text-negative",
              )}
            >
              {formatPercent(alphaPct)}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2 font-mono text-[10px] text-muted-foreground tabular-nums">
          {hoverIdx !== null ? (
            <span className="text-foreground">{formatTime(inspected.ts)}</span>
          ) : null}
          <span>
            {runId ? `Run #${runId}` : "Live"} · {snapshots.length || points.length} pts
          </span>
        </div>
      </div>

      {/* 1:1 pixel-accurate responsive SVG chart — zero aspect distortion */}
      <div
        ref={plotWrapRef}
        className="relative min-h-[115px] w-full flex-1 overflow-hidden"
      >
        <svg
          role="img"
          tabIndex={0}
          width={width}
          height={height}
          viewBox={`0 0 ${width} ${height}`}
          aria-label={`Equity curve vs Buy and Hold for ${runSymbol}. Strategy ${formatCurrency(latest.equity)} (${formatPercent(stratRetPct)}), Buy and Hold ${formatCurrency(latest.benchmark)} (${formatPercent(bhRetPct)}). Use left and right arrow keys to inspect data points.`}
          onMouseMove={handlePointerMove}
          onMouseLeave={() => setHoverIdx(null)}
          onKeyDown={handleKeyDown}
          className="block h-full w-full cursor-crosshair select-none focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring focus-visible:ring-inset"
        >
          <title>
            Strategy Equity Curve compared to Buy and Hold Benchmark for {runSymbol}
          </title>
          <defs>
            <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={eqStroke} stopOpacity="0.16" />
              <stop offset="100%" stopColor={eqStroke} stopOpacity="0" />
            </linearGradient>
          </defs>

          {/* Subtle horizontal gridlines + right-aligned Y-axis (consistent with KLineChart) */}
          {geometry.gridTicks.map((tick, idx) => (
            <g key={idx}>
              <line
                x1={PAD_L}
                x2={width - PAD_R}
                y1={Math.round(tick.y) + 0.5}
                y2={Math.round(tick.y) + 0.5}
                stroke="var(--border)"
                strokeOpacity={0.55}
                strokeWidth={1}
              />
              <text
                x={width - PAD_R + 8}
                y={tick.y + 3.5}
                textAnchor="start"
                fill="var(--muted-foreground)"
                fontSize="10"
                className="font-mono tabular-nums"
              >
                {formatAxisPrice(tick.val, geometry.yRange)}
              </text>
            </g>
          ))}

          {/* Initial capital baseline */}
          <line
            x1={PAD_L}
            x2={width - PAD_R}
            y1={Math.round(geometry.baselineY) + 0.5}
            y2={Math.round(geometry.baselineY) + 0.5}
            stroke="var(--muted-foreground)"
            strokeOpacity={0.35}
            strokeWidth={1}
            strokeDasharray="2 4"
          />

          {/* Soft vertical area fill */}
          <path d={geometry.areaPath} fill={`url(#${gradId})`} />

          {/* Subtle neutral Buy & Hold reference curve */}
          <path
            d={geometry.bhPath}
            fill="none"
            stroke="var(--muted-foreground)"
            strokeOpacity={0.55}
            strokeWidth={1.25}
            strokeDasharray="3 3"
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {/* Strategy equity curve */}
          <path
            d={geometry.eqPath}
            fill="none"
            stroke={eqStroke}
            strokeWidth={1.75}
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {/* Crosshair & crisp circular markers */}
          {activeEqPt && activeBhPt ? (
            <g>
              {hoverIdx !== null ? (
                <line
                  x1={Math.round(activeEqPt.x) + 0.5}
                  x2={Math.round(activeEqPt.x) + 0.5}
                  y1={PAD_T}
                  y2={PAD_T + plotH}
                  stroke="var(--muted-foreground)"
                  strokeOpacity={0.4}
                  strokeWidth={1}
                  strokeDasharray="2 3"
                />
              ) : null}

              <circle
                cx={activeBhPt.x}
                cy={activeBhPt.y}
                r={hoverIdx !== null ? 3 : 2.5}
                fill="var(--muted-foreground)"
                stroke="var(--background)"
                strokeWidth={1.5}
              />

              <circle
                cx={activeEqPt.x}
                cy={activeEqPt.y}
                r={hoverIdx !== null ? 7 : 6}
                fill={eqStroke}
                fillOpacity={0.18}
              />
              <circle
                cx={activeEqPt.x}
                cy={activeEqPt.y}
                r={hoverIdx !== null ? 3.5 : 3}
                fill={eqStroke}
                stroke="var(--background)"
                strokeWidth={1.5}
              />
            </g>
          ) : null}

          {/* Clean evenly distributed X-axis timestamps */}
          {geometry.xTicks.map((tick, idx) => (
            <text
              key={idx}
              x={tick.x}
              y={height - 6}
              textAnchor={tick.anchor}
              fill="var(--muted-foreground)"
              fontSize="10"
              className="font-mono tabular-nums"
            >
              {tick.label}
            </text>
          ))}
        </svg>

        {/* Subtle floating scrub tooltip */}
        {hoverIdx !== null && activeEqPt ? (
          <div
            style={{
              left: tooltipOnLeft
                ? Math.max(PAD_L + 4, activeEqPt.x - 156)
                : Math.min(width - PAD_R - 148, activeEqPt.x + 12),
              top: PAD_T + 4,
            }}
            className="pointer-events-none absolute z-10 w-[144px] rounded-lg border border-border bg-popover/95 px-2.5 py-1.5 font-mono text-[10px] shadow-[var(--popover-shadow)] backdrop-blur-xs tabular-nums"
          >
            <div className="mb-1 text-muted-foreground">
              {formatTime(inspected.ts)}
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="font-sans text-muted-foreground">Equity</span>
              <span className="font-medium text-foreground">
                {formatCurrency(inspected.equity)}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="font-sans text-muted-foreground">B&amp;H</span>
              <span className="text-muted-foreground">
                {formatCurrency(inspected.benchmark)}
              </span>
            </div>
            <div className="mt-1 flex items-center justify-between gap-2 border-t border-border/60 pt-1">
              <span className="font-sans text-muted-foreground">Alpha</span>
              <span
                className={cn(
                  "font-medium",
                  alphaPct >= 0 ? "text-positive" : "text-negative",
                )}
              >
                {formatPercent(alphaPct)}
              </span>
            </div>
          </div>
        ) : null}
      </div>

      <figcaption className="sr-only">
        Equity curve comparing paper-trading strategy performance against Buy and Hold for{" "}
        {runSymbol}. Latest strategy equity is {formatCurrency(latest.equity)} versus{" "}
        {formatCurrency(latest.benchmark)} for Buy and Hold.
      </figcaption>
    </figure>
  );
});
