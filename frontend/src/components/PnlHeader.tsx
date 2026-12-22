"use client";

import { memo, useEffect } from "react";
import {
  Activity,
  FastForward,
  History,
  Layers,
  Pause,
  Play,
  Radio,
  WifiOff,
} from "lucide-react";
import { ThemeToggle } from "@/components/ThemeToggle";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { formatCurrency, formatPercent } from "@/lib/format";
import { getRiskTier } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

const REPLAY_SPEEDS = [10, 20, 30, 60] as const;

interface PnlHeaderProps {
  onOpenModels?: () => void;
}

export const PnlHeader = memo(function PnlHeader({ onOpenModels }: PnlHeaderProps) {
  const wsStatus = useTradingStore((s) => s.wsStatus);
  const portfolio = useTradingStore((s) => s.portfolio);
  const runId = useTradingStore((s) => s.agentStatus?.run?.id);
  const runState = useTradingStore((s) => s.agentStatus?.status ?? "IDLE");
  const riskControlEnabled = useTradingStore(
    (s) => s.agentStatus?.run?.risk_control_enabled ?? true,
  );
  const runRiskProfile = useTradingStore(
    (s) => s.agentStatus?.run?.risk_profile ?? "BALANCED",
  );
  const runLeverage = useTradingStore((s) => s.agentStatus?.run?.leverage ?? 25);
  const activeSymbol = useTradingStore((s) => s.activeSymbol);
  const marketMode = useTradingStore((s) => s.marketMode);
  const switchingFeedMode = useTradingStore((s) => s.switchingFeedMode);
  const switchFeedMode = useTradingStore((s) => s.switchFeedMode);
  const controlReplay = useTradingStore((s) => s.controlReplay);
  const refreshMarketMode = useTradingStore((s) => s.refreshMarketMode);

  const equity = portfolio?.total_equity ?? 10_000;
  const availCash = portfolio?.available_cash_usdt ?? portfolio?.cash_usdt ?? equity;
  const usedMargin = portfolio?.used_margin_usdt ?? 0;
  const riskTier = getRiskTier(runRiskProfile);
  const unrealized = portfolio?.unrealized_pnl ?? 0;
  const unrealizedPct = portfolio?.unrealized_pnl_pct ?? 0;
  const allTime = portfolio?.all_time_pnl ?? 0;
  const allTimePct = portfolio?.all_time_pnl_pct ?? 0;
  const realized = portfolio?.realized_pnl ?? 0;
  const winRate = portfolio?.win_rate ?? 0;
  const closedTrades = portfolio?.closed_trade_count ?? 0;

  const isReplay = marketMode?.mode === "replay";
  const replayIntervals = marketMode?.available_replay_intervals ?? [];
  const hasReplayData = replayIntervals.length > 0;
  const activeReplaySpeed = marketMode?.speed_multiplier ?? 20;
  const activeReplayInterval = marketMode?.interval ?? replayIntervals[0] ?? "5m";
  const activeReplayPreset = marketMode?.preset ?? "volatile";
  const isReplayPaused = marketMode?.is_paused ?? false;

  useEffect(() => {
    if (!isReplay || isReplayPaused) return;
    const id = setInterval(() => {
      void refreshMarketMode();
    }, 2500);
    return () => clearInterval(id);
  }, [isReplay, isReplayPaused, refreshMarketMode]);

  const handleToggleMode = (target: "live" | "replay") => {
    if (target === "replay") {
      if (isReplay) return;
      void switchFeedMode({
        mode: "replay",
        interval: replayIntervals.includes("5m") ? "5m" : (replayIntervals[0] ?? "5m"),
        speed_multiplier: 20,
        preset: "volatile",
        focus_symbol: activeSymbol,
        paused: false,
      });
    } else {
      if (!isReplay) return;
      void switchFeedMode({
        mode: "live",
        focus_symbol: activeSymbol,
      });
    }
  };

  return (
    <header className="bg-sidebar text-sidebar-foreground">
      {/* Row 1: Recessed Shell Navigation Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2">
        <div className="flex items-center gap-2.5">
          <div
            aria-hidden="true"
            className="flex size-6 items-center justify-center rounded-md bg-foreground text-background"
          >
            <svg viewBox="0 0 16 16" className="size-3 fill-current">
              <path d="M8 2.5L14 13H2L8 2.5Z" />
            </svg>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm font-semibold tracking-tight text-foreground">
              Trading Agents
            </span>
            <Badge variant="outline" className="h-5 px-1.5 font-mono text-[10px] text-muted-foreground">
              Paper Sim
            </Badge>
            <span className="hidden text-border sm:inline">/</span>
            <span className="hidden font-mono text-[11px] text-muted-foreground sm:inline">
              {riskControlEnabled ? `${runLeverage}x ${riskTier.label}` : "AI Auto Risk"}
              {" · "}
              {runId ? `Run #${runId} (${runState})` : "No Active Run"}
            </span>
          </div>
        </div>

        {/* Right Controls */}
        <div className="flex items-center gap-2">
          <div
            role="group"
            aria-label="Market data feed mode"
            className="inline-flex items-center rounded-lg border border-sidebar-border bg-sidebar-accent/70 p-0.5 text-xs"
          >
            <button
              type="button"
              disabled={switchingFeedMode}
              aria-pressed={!isReplay}
              onClick={() => handleToggleMode("live")}
              className={cn(
                "inline-flex cursor-pointer items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors disabled:opacity-50",
                !isReplay
                  ? "bg-background text-foreground shadow-xs"
                  : "text-muted-foreground hover:text-foreground",
              )}
            >
              <Radio className="size-3" />
              Live
            </button>
            <button
              type="button"
              disabled={switchingFeedMode || !hasReplayData}
              aria-pressed={isReplay}
              onClick={() => handleToggleMode("replay")}
              title={
                hasReplayData
                  ? "Switch to Historical Parquet Replay Mode (10x–60x speed)"
                  : "Download historical Parquet candles first to enable Replay Mode"
              }
              className={cn(
                "inline-flex cursor-pointer items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40",
                isReplay
                  ? "bg-background text-foreground shadow-xs"
                  : "text-muted-foreground hover:text-foreground",
              )}
            >
              <History className="size-3" />
              Replay
            </button>
          </div>

          <div
            className={cn(
              "inline-flex items-center gap-1.5 rounded-full border border-sidebar-border bg-background/80 px-2.5 py-1 text-[11px] font-medium text-foreground",
            )}
          >
            {wsStatus === "connected" ? (
              <>
                <span
                  className={cn(
                    "size-1.5 rounded-full",
                    isReplay
                      ? isReplayPaused
                        ? "bg-warning/50"
                        : "bg-warning animate-pulse"
                      : "bg-positive animate-pulse",
                  )}
                />
                {isReplay ? <FastForward className="size-3 text-warning" /> : null}
                <span className="text-muted-foreground">
                  {isReplay
                    ? `${activeReplaySpeed}x Replay${isReplayPaused ? " (Paused)" : ""}`
                    : "Live Feed"}
                </span>
              </>
            ) : wsStatus === "connecting" || wsStatus === "reconnecting" ? (
              <>
                <Activity className="size-3 animate-spin text-warning" />
                <span className="capitalize text-muted-foreground">{wsStatus}</span>
              </>
            ) : (
              <>
                <WifiOff className="size-3 text-negative" />
                <span className="text-negative">Disconnected</span>
              </>
            )}
          </div>

          {onOpenModels ? (
            <Button variant="outline" size="sm" onClick={onOpenModels} className="h-7 text-xs">
              <Layers className="size-3.5" />
              Models
            </Button>
          ) : null}

          <ThemeToggle />
        </div>
      </div>

      {/* Row 2: Clean Portfolio KPI Ribbon (recessed chrome strip) */}
      <div className="flex flex-wrap items-center gap-x-6 gap-y-1.5 border-t border-sidebar-border/60 px-4 py-1.5">
        <MetricBlock
          label="Total Equity"
          value={formatCurrency(equity)}
          subValue={`Avail ${formatCurrency(availCash)} · Margin ${formatCurrency(usedMargin)}`}
        />
        <Separator orientation="vertical" className="hidden h-7 sm:block" />
        <MetricBlock
          label="Unrealized PnL"
          value={formatCurrency(unrealized, true)}
          subValue={formatPercent(unrealizedPct)}
          tone={unrealized > 0 ? "up" : unrealized < 0 ? "down" : "neutral"}
        />
        <Separator orientation="vertical" className="hidden h-7 sm:block" />
        <MetricBlock
          label="All-Time PnL"
          value={formatCurrency(allTime, true)}
          subValue={formatPercent(allTimePct)}
          tone={allTime > 0 ? "up" : allTime < 0 ? "down" : "neutral"}
        />
        <Separator orientation="vertical" className="hidden h-7 sm:block" />
        <MetricBlock
          label="Realized PnL"
          value={formatCurrency(realized, true)}
          subValue={`${portfolio?.trade_count ?? 0} fills`}
          tone={realized > 0 ? "up" : realized < 0 ? "down" : "neutral"}
        />
        <Separator orientation="vertical" className="hidden h-7 sm:block" />
        <MetricBlock
          label="Win Rate"
          value={closedTrades > 0 ? `${winRate.toFixed(1)}%` : "--"}
          subValue={`${portfolio?.win_count ?? 0}/${closedTrades} wins`}
          tone={closedTrades === 0 ? "neutral" : winRate >= 50 ? "up" : "down"}
        />
      </div>

      {/* Row 3: Conditional Historical Replay Control Bar */}
      {isReplay ? (
        <div
          aria-label="Historical replay controls"
          className="mx-2.5 mb-2 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-border bg-background px-3 py-1.5 text-xs"
        >
          <div className="flex flex-wrap items-center gap-2.5">
            <Badge variant="warning" className="h-5 px-1.5 text-[10px]">
              <History className="size-3" />
              Historical Replay
            </Badge>

            <Button
              variant="outline"
              size="xs"
              disabled={switchingFeedMode}
              onClick={() =>
                void controlReplay({ action: isReplayPaused ? "resume" : "pause" })
              }
            >
              {isReplayPaused ? (
                <>
                  <Play className="size-3" />
                  Resume
                </>
              ) : (
                <>
                  <Pause className="size-3" />
                  Pause
                </>
              )}
            </Button>

            <div role="group" aria-label="Replay speed" className="inline-flex items-center gap-1">
              <span className="text-[11px] text-muted-foreground">Speed</span>
              {REPLAY_SPEEDS.map((spd) => (
                <Button
                  key={spd}
                  variant={activeReplaySpeed === spd ? "secondary" : "ghost"}
                  size="xs"
                  disabled={switchingFeedMode}
                  aria-pressed={activeReplaySpeed === spd}
                  onClick={() =>
                    void controlReplay({ action: "set_speed", speed_multiplier: spd })
                  }
                  className="font-mono text-[11px] tabular-nums"
                >
                  {spd}x
                </Button>
              ))}
            </div>

            {replayIntervals.length > 1 ? (
              <div
                role="group"
                aria-label="Replay candle interval"
                className="inline-flex items-center gap-1"
              >
                <span className="text-[11px] text-muted-foreground">Interval</span>
                {replayIntervals.map((iv) => (
                  <Button
                    key={iv}
                    variant={activeReplayInterval === iv ? "secondary" : "ghost"}
                    size="xs"
                    disabled={switchingFeedMode}
                    aria-pressed={activeReplayInterval === iv}
                    onClick={() =>
                      void switchFeedMode({
                        mode: "replay",
                        interval: iv,
                        speed_multiplier: activeReplaySpeed,
                        preset: activeReplayPreset as "volatile" | "recent" | "start",
                        focus_symbol: activeSymbol,
                        paused: isReplayPaused,
                      })
                    }
                    className="font-mono text-[11px]"
                  >
                    {iv}
                  </Button>
                ))}
              </div>
            ) : null}

            <div
              role="group"
              aria-label="Replay window preset"
              className="inline-flex items-center gap-1"
            >
              <span className="text-[11px] text-muted-foreground">Window</span>
              {(
                [
                  { id: "volatile", label: "Peak Volatility" },
                  { id: "recent", label: "Recent" },
                  { id: "start", label: "Start" },
                ] as const
              ).map((preset) => (
                <Button
                  key={preset.id}
                  variant={activeReplayPreset === preset.id ? "secondary" : "ghost"}
                  size="xs"
                  disabled={switchingFeedMode}
                  aria-pressed={activeReplayPreset === preset.id}
                  onClick={() =>
                    void controlReplay({
                      action: "seek",
                      preset: preset.id,
                      focus_symbol: activeSymbol,
                    })
                  }
                  className="text-[11px]"
                >
                  {preset.label}
                </Button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2 font-mono text-[11px] text-muted-foreground tabular-nums">
            {marketMode?.total_bars ? (
              <span>
                Bar {marketMode.current_bar_index.toLocaleString()} /{" "}
                {marketMode.total_bars.toLocaleString()} ({marketMode.progress_pct.toFixed(1)}%)
              </span>
            ) : null}
            <Button
              variant="outline"
              size="xs"
              disabled={switchingFeedMode}
              onClick={() => handleToggleMode("live")}
            >
              Return to Live
            </Button>
          </div>
        </div>
      ) : null}
    </header>
  );
});

interface MetricBlockProps {
  label: string;
  value: string;
  subValue?: string;
  tone?: "up" | "down" | "neutral";
}

function MetricBlock({ label, value, subValue, tone = "neutral" }: MetricBlockProps) {
  return (
    <div className="flex flex-col gap-0.5 leading-tight">
      <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
        {label}
      </span>
      <div className="flex items-baseline gap-1.5">
        <span
          className={cn(
            "font-mono text-sm font-semibold tabular-nums",
            tone === "up" && "text-positive",
            tone === "down" && "text-negative",
            tone === "neutral" && "text-foreground",
          )}
        >
          {value}
        </span>
        {subValue ? (
          <span
            className={cn(
              "font-mono text-[11px] tabular-nums",
              tone === "up" && "text-positive/80",
              tone === "down" && "text-negative/80",
              tone === "neutral" && "text-muted-foreground",
            )}
          >
            {subValue}
          </span>
        ) : null}
      </div>
    </div>
  );
}
