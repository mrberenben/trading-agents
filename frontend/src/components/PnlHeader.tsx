"use client";

import { memo } from "react";
import { Activity, Cpu, ShieldCheck, Wifi, WifiOff } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { formatCurrency, formatPercent } from "@/lib/format";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

export const PnlHeader = memo(function PnlHeader() {
  const wsStatus = useTradingStore((s) => s.wsStatus);
  const portfolio = useTradingStore((s) => s.portfolio);
  const runId = useTradingStore((s) => s.agentStatus?.run?.id);
  const runState = useTradingStore((s) => s.agentStatus?.status ?? "IDLE");

  const equity = portfolio?.total_equity ?? 10_000;
  const cash = portfolio?.cash_usdt ?? equity;
  const holdings = portfolio?.holdings_value ?? 0;
  const unrealized = portfolio?.unrealized_pnl ?? 0;
  const unrealizedPct = portfolio?.unrealized_pnl_pct ?? 0;
  const allTime = portfolio?.all_time_pnl ?? 0;
  const allTimePct = portfolio?.all_time_pnl_pct ?? 0;
  const realized = portfolio?.realized_pnl ?? 0;
  const winRate = portfolio?.win_rate ?? 0;
  const closedTrades = portfolio?.closed_trade_count ?? 0;

  return (
    <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3 py-2">
      {/* Brand & live status */}
      <div className="flex items-center gap-2.5">
        <div className="flex h-7 w-7 items-center justify-center rounded-md bg-amber-400/15 text-amber-300 ring-1 ring-amber-400/30">
          <Cpu className="h-4 w-4" />
        </div>
        <div className="leading-tight">
          <div className="flex items-center gap-1.5">
            <span className="text-sm font-semibold tracking-tight text-[var(--text-primary)]">
              Trading Agents
            </span>
            <Badge variant="accent">
              <ShieldCheck className="h-2.5 w-2.5" />
              Paper Sim
            </Badge>
          </div>
          <div className="flex items-center gap-2 text-[10px] text-[var(--text-muted)]">
            <span>Spot Long-Only</span>
            <span>•</span>
            <span>{runId ? `Run #${runId} (${runState})` : "No Active Run"}</span>
          </div>
        </div>
      </div>

      {/* Live PnL KPI Strip */}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
        <MetricBlock
          label="Total Equity"
          value={formatCurrency(equity)}
          subValue={`Cash ${formatCurrency(cash)} · Pos ${formatCurrency(holdings)}`}
        />
        <MetricBlock
          label="Unrealized PnL"
          value={formatCurrency(unrealized, true)}
          subValue={formatPercent(unrealizedPct)}
          tone={unrealized > 0 ? "up" : unrealized < 0 ? "down" : "neutral"}
        />
        <MetricBlock
          label="All-Time PnL"
          value={formatCurrency(allTime, true)}
          subValue={formatPercent(allTimePct)}
          tone={allTime > 0 ? "up" : allTime < 0 ? "down" : "neutral"}
        />
        <MetricBlock
          label="Realized PnL"
          value={formatCurrency(realized, true)}
          subValue={`${portfolio?.trade_count ?? 0} fills`}
          tone={realized > 0 ? "up" : realized < 0 ? "down" : "neutral"}
        />
        <MetricBlock
          label="Win Rate"
          value={closedTrades > 0 ? `${winRate.toFixed(1)}%` : "--"}
          subValue={`${portfolio?.win_count ?? 0}/${closedTrades} wins`}
          tone={
            closedTrades === 0
              ? "neutral"
              : winRate >= 50
                ? "up"
                : "down"
          }
        />
      </div>

      {/* Stream Connection Pill */}
      <div className="flex items-center gap-2">
        <div
          className={cn(
            "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium",
            wsStatus === "connected"
              ? "border-[#0ecb81]/30 bg-[#0ecb81]/10 text-[#0ecb81]"
              : wsStatus === "connecting" || wsStatus === "reconnecting"
                ? "border-amber-400/30 bg-amber-400/10 text-amber-300"
                : "border-[#f6465d]/30 bg-[#f6465d]/10 text-[#f6465d]",
          )}
        >
          {wsStatus === "connected" ? (
            <>
              <span className="h-1.5 w-1.5 rounded-full bg-[#0ecb81] animate-pulse" />
              <Wifi className="h-3 w-3" />
              <span>Live Feed</span>
            </>
          ) : wsStatus === "connecting" || wsStatus === "reconnecting" ? (
            <>
              <Activity className="h-3 w-3 animate-spin" />
              <span className="capitalize">{wsStatus}</span>
            </>
          ) : (
            <>
              <WifiOff className="h-3 w-3" />
              <span>Disconnected</span>
            </>
          )}
        </div>
      </div>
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
    <div className="flex flex-col leading-tight">
      <span className="text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
        {label}
      </span>
      <span
        className={cn(
          "font-mono text-sm font-semibold tabular-nums",
          tone === "up" && "text-[var(--color-up)]",
          tone === "down" && "text-[var(--color-down)]",
          tone === "neutral" && "text-[var(--text-primary)]",
        )}
      >
        {value}
      </span>
      {subValue ? (
        <span
          className={cn(
            "font-mono text-[10px] tabular-nums",
            tone === "up" && "text-[#0ecb81]/80",
            tone === "down" && "text-[#f6465d]/80",
            tone === "neutral" && "text-[var(--text-secondary)]",
          )}
        >
          {subValue}
        </span>
      ) : null}
    </div>
  );
}
