"use client";

import { memo, useMemo, useState } from "react";
import { TrendingUp } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { formatCurrency, formatPercent, formatTime } from "@/lib/format";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

const VIEW_W = 860;
const VIEW_H = 185;
const PAD_L = 68;
const PAD_R = 16;
const PAD_T = 16;
const PAD_B = 26;
const PLOT_W = VIEW_W - PAD_L - PAD_R;
const PLOT_H = VIEW_H - PAD_T - PAD_B;

interface ChartPoint {
  ts: string;
  equity: number;
  benchmark: number;
  realizedPnl: number;
  unrealizedPnl: number;
}

export const EquityCurveChart = memo(function EquityCurveChart() {
  const snapshots = useTradingStore((s) => s.equitySnapshots);
  const portfolio = useTradingStore((s) => s.portfolio);
  const runId = useTradingStore((s) => s.agentStatus?.run?.id);
  const runSymbol = useTradingStore((s) => s.agentStatus?.run?.symbol ?? s.activeSymbol);

  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const initialCapital = portfolio?.initial_capital ?? 10_000;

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
    const minSpan = Math.max(initialCapital * 0.004, 10);
    const pad = rawSpan < minSpan ? (minSpan - rawSpan) / 2 : rawSpan * 0.14;
    const yMin = minVal - pad;
    const yMax = maxVal + pad;
    const yRange = Math.max(yMax - yMin, 1e-6);

    const n = points.length;
    const toX = (i: number) =>
      PAD_L + (n <= 1 ? PLOT_W : (i / (n - 1)) * PLOT_W);
    const toY = (val: number) =>
      PAD_T + PLOT_H - ((val - yMin) / yRange) * PLOT_H;

    const eqCoords = points.map((p, i) => ({ x: toX(i), y: toY(p.equity) }));
    const bhCoords = points.map((p, i) => ({ x: toX(i), y: toY(p.benchmark) }));

    const eqPath = eqCoords
      .map((pt, i) => `${i === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
      .join(" ");
    const bhPath = bhCoords
      .map((pt, i) => `${i === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
      .join(" ");

    const areaPath =
      `${eqPath} L${eqCoords[eqCoords.length - 1].x.toFixed(1)},${(PAD_T + PLOT_H).toFixed(1)} ` +
      `L${eqCoords[0].x.toFixed(1)},${(PAD_T + PLOT_H).toFixed(1)} Z`;

    const baselineY = toY(initialCapital);

    const gridTicks = [0, 0.33, 0.67, 1].map((frac) => {
      const val = yMin + frac * yRange;
      return { val, y: toY(val) };
    });

    return {
      eqCoords,
      bhCoords,
      eqPath,
      bhPath,
      areaPath,
      baselineY,
      gridTicks,
      yMin,
      yMax,
    };
  }, [points, initialCapital]);

  if (!geometry || points.length === 0) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-xs text-muted-foreground">
        Start a simulation run or place a simulated order to chart Strategy Equity vs Buy &amp; Hold.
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
    initialCapital > 0 ? ((inspected.equity - initialCapital) / initialCapital) * 100 : 0;
  const bhRetPct =
    initialCapital > 0 ? ((inspected.benchmark - initialCapital) / initialCapital) * 100 : 0;
  const alphaPct = stratRetPct - bhRetPct;
  const latestUp = latest.equity >= initialCapital;

  const eqStroke = latestUp ? "var(--positive)" : "var(--negative)";
  const eqFillId = latestUp ? "eq-grad-up" : "eq-grad-down";

  const handlePointerMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const svgX = ((e.clientX - rect.left) / rect.width) * VIEW_W;
    const rel = Math.max(0, Math.min(1, (svgX - PAD_L) / PLOT_W));
    const idx = Math.round(rel * (points.length - 1));
    setHoverIdx(idx);
  };

  const handleKeyDown = (e: React.KeyboardEvent<SVGSVGElement>) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setHoverIdx((prev) => Math.max(0, (prev ?? points.length - 1) - 1));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setHoverIdx((prev) => Math.min(points.length - 1, (prev ?? points.length - 1) + 1));
    } else if (e.key === "Escape") {
      setHoverIdx(null);
    }
  };

  const activeEqPt = geometry.eqCoords[activeIdx];
  const activeBhPt = geometry.bhCoords[activeIdx];

  return (
    <figure className="flex min-h-0 flex-1 flex-col px-3 py-2.5">
      {/* Compact KPI & legend strip */}
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-3 font-mono tabular-nums">
          <span className="inline-flex items-center gap-1.5">
            <span
              className={cn("size-2 rounded-full", latestUp ? "bg-positive" : "bg-negative")}
              aria-hidden="true"
            />
            <span className="font-sans text-[10px] uppercase tracking-wider text-muted-foreground">
              Strategy
            </span>
            <span className="font-semibold text-foreground">
              {formatCurrency(inspected.equity)}
            </span>
            <span className={cn(stratRetPct >= 0 ? "text-positive" : "text-negative")}>
              ({formatPercent(stratRetPct)})
            </span>
          </span>

          <span className="inline-flex items-center gap-1.5">
            <span
              className="h-0.5 w-3 border-t-2 border-dashed border-info"
              aria-hidden="true"
            />
            <span className="font-sans text-[10px] uppercase tracking-wider text-muted-foreground">
              Buy &amp; Hold ({runSymbol})
            </span>
            <span className="font-semibold text-info">
              {formatCurrency(inspected.benchmark)}
            </span>
            <span className="text-info/80">({formatPercent(bhRetPct)})</span>
          </span>

          <Badge variant={alphaPct >= 0 ? "positive" : "negative"} className="h-5 px-1.5 text-[10px]">
            <TrendingUp className="size-2.5" />
            Alpha {formatPercent(alphaPct)}
          </Badge>
        </div>

        <div className="flex items-center gap-2 font-mono text-[10px] text-muted-foreground tabular-nums">
          {hoverIdx !== null ? (
            <span className="text-foreground">@ {formatTime(inspected.ts)}</span>
          ) : null}
          <span>
            {runId ? `Run #${runId}` : "Live"} · {snapshots.length || points.length} pts
          </span>
        </div>
      </div>

      {/* Responsive interactive SVG chart */}
      <div className="relative min-h-[120px] flex-1">
        <svg
          role="img"
          tabIndex={0}
          aria-label={`Equity curve vs Buy and Hold for ${runSymbol}. Strategy ${formatCurrency(latest.equity)} (${formatPercent(stratRetPct)}), Buy and Hold ${formatCurrency(latest.benchmark)} (${formatPercent(bhRetPct)}). Use left and right arrow keys to inspect data points.`}
          viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
          preserveAspectRatio="none"
          onMouseMove={handlePointerMove}
          onMouseLeave={() => setHoverIdx(null)}
          onKeyDown={handleKeyDown}
          className="h-full w-full cursor-crosshair select-none rounded-md border border-border bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <title>
            Strategy Equity Curve compared to Buy and Hold Benchmark for {runSymbol}
          </title>
          <defs>
            <linearGradient id="eq-grad-up" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--positive)" stopOpacity="0.2" />
              <stop offset="100%" stopColor="var(--positive)" stopOpacity="0.01" />
            </linearGradient>
            <linearGradient id="eq-grad-down" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--negative)" stopOpacity="0.2" />
              <stop offset="100%" stopColor="var(--negative)" stopOpacity="0.01" />
            </linearGradient>
          </defs>

          {/* Horizontal Y gridlines */}
          {geometry.gridTicks.map((tick, idx) => (
            <g key={idx}>
              <line
                x1={PAD_L}
                x2={VIEW_W - PAD_R}
                y1={tick.y}
                y2={tick.y}
                stroke="var(--border)"
                strokeWidth={1}
              />
              <text
                x={PAD_L - 6}
                y={tick.y + 3}
                textAnchor="end"
                fill="var(--muted-foreground)"
                fontSize="10"
                fontFamily="var(--font-mono), monospace"
              >
                ${tick.val.toFixed(0)}
              </text>
            </g>
          ))}

          {/* Initial capital baseline */}
          <line
            x1={PAD_L}
            x2={VIEW_W - PAD_R}
            y1={geometry.baselineY}
            y2={geometry.baselineY}
            stroke="var(--muted-foreground)"
            strokeOpacity={0.45}
            strokeWidth={1}
            strokeDasharray="3 4"
          />

          {/* Area fill under strategy equity */}
          <path d={geometry.areaPath} fill={`url(#${eqFillId})`} />

          {/* Buy & Hold benchmark line */}
          <path
            d={geometry.bhPath}
            fill="none"
            stroke="var(--info)"
            strokeWidth={1.75}
            strokeDasharray="5 4"
            vectorEffect="non-scaling-stroke"
          />

          {/* Strategy equity line */}
          <path
            d={geometry.eqPath}
            fill="none"
            stroke={eqStroke}
            strokeWidth={2}
            vectorEffect="non-scaling-stroke"
          />

          {/* Crosshair & active point markers */}
          {activeEqPt && activeBhPt ? (
            <g>
              {hoverIdx !== null ? (
                <line
                  x1={activeEqPt.x}
                  x2={activeEqPt.x}
                  y1={PAD_T}
                  y2={PAD_T + PLOT_H}
                  stroke="var(--muted-foreground)"
                  strokeOpacity={0.5}
                  strokeWidth={1}
                  strokeDasharray="2 3"
                />
              ) : null}
              <circle
                cx={activeBhPt.x}
                cy={activeBhPt.y}
                r={hoverIdx !== null ? 4 : 3}
                fill="var(--info)"
                stroke="var(--background)"
                strokeWidth={1.5}
              />
              <circle
                cx={activeEqPt.x}
                cy={activeEqPt.y}
                r={hoverIdx !== null ? 4.5 : 3.5}
                fill={eqStroke}
                stroke="var(--background)"
                strokeWidth={1.5}
              />
            </g>
          ) : null}

          {/* X-axis start / end timestamps */}
          <text
            x={PAD_L}
            y={VIEW_H - 7}
            textAnchor="start"
            fill="var(--muted-foreground)"
            fontSize="10"
            fontFamily="var(--font-mono), monospace"
          >
            {formatTime(points[0].ts)}
          </text>
          <text
            x={VIEW_W - PAD_R}
            y={VIEW_H - 7}
            textAnchor="end"
            fill="var(--muted-foreground)"
            fontSize="10"
            fontFamily="var(--font-mono), monospace"
          >
            {formatTime(points[points.length - 1].ts)}
          </text>
        </svg>
      </div>

      <figcaption className="sr-only">
        Equity curve comparing paper-trading strategy performance against Buy and Hold for{" "}
        {runSymbol}. Latest strategy equity is {formatCurrency(latest.equity)} versus{" "}
        {formatCurrency(latest.benchmark)} for Buy and Hold.
      </figcaption>
    </figure>
  );
});
