"use client";

import { memo, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  ChevronRight,
  Clock,
  Code2,
  Loader2,
  Sparkles,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { formatPrice, formatTime } from "@/lib/format";
import type { DecisionOut } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

interface ParsedDecisionMeta {
  reason: string | null;
  signalBias: "BULL" | "BEAR" | "NEUT" | null;
  alpha: { pl: number; ps: number; pf: number } | null;
}

function parseDecisionMeta(dec: DecisionOut): ParsedDecisionMeta {
  let reason: string | null = null;
  let signalBias: "BULL" | "BEAR" | "NEUT" | null = null;
  let alpha: { pl: number; ps: number; pf: number } | null = null;

  // Extract human-readable reason from raw_output JSON (stripping <think> block if present)
  if (dec.raw_output) {
    try {
      const stripped = dec.raw_output.replace(/<think>[\s\S]*?<\/think>/gi, "").trim();
      const firstBrace = stripped.indexOf("{");
      const lastBrace = stripped.lastIndexOf("}");
      if (firstBrace >= 0 && lastBrace > firstBrace) {
        const parsed = JSON.parse(stripped.slice(firstBrace, lastBrace + 1)) as Record<
          string,
          unknown
        >;
        const rawReason = parsed.reason ?? parsed.r;
        if (typeof rawReason === "string" && rawReason.trim().length > 0) {
          reason = rawReason.trim();
        }
      }
    } catch {
      reason = null;
    }
  }

  // Safely parse compact signal bias & alpha from state_json
  if (dec.state_json) {
    try {
      const st = JSON.parse(dec.state_json) as Record<string, unknown>;
      const sig = st.sig as Record<string, unknown> | undefined;
      if (sig && typeof sig.b === "string") {
        const b = sig.b.toUpperCase();
        if (b === "BULL" || b === "BEAR" || b === "NEUT") {
          signalBias = b;
        }
      }
      const a = (st.a ?? st.alpha) as Record<string, unknown> | undefined;
      if (
        a &&
        typeof a.pl === "number" &&
        typeof a.ps === "number" &&
        typeof a.pf === "number"
      ) {
        alpha = { pl: a.pl, ps: a.ps, pf: a.pf };
      }
    } catch {
      // Legacy or malformed state_json — ignore cleanly
    }
  }

  return { reason, signalBias, alpha };
}

function getActionBadgeProps(action: string, leverage?: number | null): {
  variant: "positive" | "negative" | "warning" | "secondary";
  label: string;
} {
  const levSuffix = leverage && leverage > 1 ? ` ${leverage}x` : "";
  switch (action) {
    case "OPEN_LONG":
      return { variant: "positive", label: `OPEN LONG${levSuffix}` };
    case "BUY":
      return { variant: "positive", label: `BUY${levSuffix}` };
    case "OPEN_SHORT":
      return { variant: "negative", label: `OPEN SHORT${levSuffix}` };
    case "SELL":
      return { variant: "negative", label: `SELL${levSuffix}` };
    case "CLOSE":
      return { variant: "warning", label: "CLOSE" };
    default:
      return { variant: "secondary", label: action || "HOLD" };
  }
}

const DecisionTurnCard = memo(function DecisionTurnCard({
  decision,
}: {
  decision: DecisionOut;
}) {
  const [thinkOpen, setThinkOpen] = useState(false);
  const [rawOpen, setRawOpen] = useState(false);

  const meta = useMemo(() => parseDecisionMeta(decision), [decision]);
  const actionBadge = getActionBadgeProps(decision.action, decision.leverage);
  const latencyLabel =
    decision.latency_ms >= 1000
      ? `${(decision.latency_ms / 1000).toFixed(1)}s`
      : `${Math.round(decision.latency_ms)}ms`;

  return (
    <article className="group mx-1.5 rounded-xl border-b border-sidebar-border/50 px-2.5 py-2.5 transition-colors last:border-b-0 hover:bg-sidebar-accent/55">
      {/* Turn meta row */}
      <div className="mb-1.5 flex items-center justify-between gap-2 text-[11px]">
        <div className="flex items-center gap-1.5 font-mono text-muted-foreground tabular-nums">
          <span>{formatTime(decision.timestamp)}</span>
          <span className="text-border">·</span>
          <span className="font-sans font-medium text-foreground">{decision.symbol}</span>
          {meta.signalBias ? (
            <span
              className={cn(
                "font-mono text-[10px] font-medium",
                meta.signalBias === "BULL"
                  ? "text-positive"
                  : meta.signalBias === "BEAR"
                    ? "text-negative"
                    : "text-muted-foreground",
              )}
            >
              {meta.signalBias}
            </span>
          ) : null}
        </div>
        <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
          {latencyLabel}
        </span>
      </div>

      {/* Collapsible <think> reasoning disclosure */}
      {decision.thinking_text ? (
        <Collapsible open={thinkOpen} onOpenChange={setThinkOpen} className="mb-2">
          <CollapsibleTrigger className="flex w-full cursor-pointer items-center gap-1 rounded-md px-1.5 py-0.5 text-left text-[11px] font-medium text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground">
            <ChevronRight
              className={cn(
                "size-3 shrink-0 transition-transform duration-150",
                thinkOpen && "rotate-90",
              )}
            />
            <span>Thought process</span>
          </CollapsibleTrigger>
          <CollapsibleContent className="mt-1">
            <pre className="max-h-36 overflow-y-auto whitespace-pre-wrap rounded-lg border border-sidebar-border bg-background/75 px-2.5 py-2 font-mono text-[11px] leading-relaxed text-muted-foreground cex-scroll">
              {decision.thinking_text}
            </pre>
          </CollapsibleContent>
        </Collapsible>
      ) : null}

      {/* Action badge + readable reasoning */}
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <Badge variant={actionBadge.variant} className="h-5 px-1.5 font-mono text-[10px]">
            {actionBadge.label}
          </Badge>
          {decision.executed_order_id ? (
            <Badge variant="outline" className="h-5 px-1.5 font-mono text-[10px] text-muted-foreground">
              Order #{decision.executed_order_id}
            </Badge>
          ) : null}
          {!decision.valid_json ? (
            <Badge variant="negative" className="h-5 px-1.5 font-mono text-[10px]">
              FALLBACK
            </Badge>
          ) : null}
        </div>

        {meta.reason ? (
          <p className="text-xs leading-relaxed text-foreground/90">{meta.reason}</p>
        ) : (
          <p className="text-xs leading-relaxed text-muted-foreground">
            {decision.valid_json
              ? decision.action === "HOLD"
                ? "Holding current stance with no entry edge."
                : `Executed ${actionBadge.label} decision.`
              : "Invalid JSON output — deterministic guardrail fell back to HOLD."}
          </p>
        )}

        {/* Compact telemetry & raw toggle */}
        <div className="flex items-center justify-between gap-2 pt-0.5 text-[10px] text-muted-foreground">
          <div className="flex flex-wrap items-center gap-2 font-mono tabular-nums">
            <span>Conf {(decision.confidence * 100).toFixed(0)}%</span>
            {decision.size_pct > 0 ? (
              <span>Size {(decision.size_pct * 100).toFixed(0)}%</span>
            ) : null}
            {meta.alpha ? (
              <span>
                α L{(meta.alpha.pl * 100).toFixed(0)}/S{(meta.alpha.ps * 100).toFixed(0)}
              </span>
            ) : null}
          </div>
          <button
            type="button"
            onClick={() => setRawOpen((v) => !v)}
            className="inline-flex cursor-pointer items-center gap-1 rounded px-1 py-0.5 text-[10px] text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
            aria-expanded={rawOpen}
          >
            <Code2 className="size-2.5" />
            Raw
          </button>
        </div>

        {rawOpen ? (
          <pre className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap rounded-lg border border-sidebar-border bg-background/75 p-2 font-mono text-[10px] text-muted-foreground cex-scroll">
            {decision.raw_output}
          </pre>
        ) : null}
      </div>
    </article>
  );
});

const LiveActivityFooter = memo(function LiveActivityFooter() {
  const runStatus = useTradingStore((s) => s.agentStatus?.status ?? "IDLE");
  const runSymbol = useTradingStore((s) => s.agentStatus?.run?.symbol ?? s.activeSymbol);
  const activeModelName = useTradingStore(
    (s) => s.agentStatus?.active_model?.name ?? "qwen3-0.6b",
  );
  const decisionIntervalSec = useTradingStore(
    (s) => s.agentStatus?.decision_interval_sec ?? 60,
  );
  const agentLivePhase = useTradingStore((s) => s.agentLivePhase);
  const lastCycleCompletedAtMs = useTradingStore((s) => s.lastCycleCompletedAtMs);
  const isServerInferring = useTradingStore((s) => s.agentStatus?.is_inferring ?? false);

  const [nowMs, setNowMs] = useState<number | null>(null);

  const isRunning = runStatus === "RUNNING";
  const isWorking =
    agentLivePhase?.phase === "analyzing" ||
    agentLivePhase?.phase === "inferring" ||
    isServerInferring;

  useEffect(() => {
    if (!isRunning && !isWorking) return;
    const tickMs = isWorking ? 100 : 1000;
    const id = setInterval(() => setNowMs(Date.now()), tickMs);
    return () => clearInterval(id);
  }, [isRunning, isWorking]);

  if (agentLivePhase?.phase === "analyzing") {
    const refNow = nowMs ?? agentLivePhase.started_at_ms ?? 0;
    const elapsedSec = Math.max(
      0,
      (refNow - (agentLivePhase.started_at_ms ?? refNow)) / 1000,
    );
    return (
      <div className="p-2.5">
        <div className="rounded-xl border border-sidebar-border bg-background/85 p-2.5">
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="inline-flex items-center gap-2 font-medium text-foreground">
              <span className="size-2 animate-pulse rounded-full bg-info" />
              Analyzing {agentLivePhase.symbol}…
            </span>
            <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
              {elapsedSec.toFixed(1)}s
            </span>
          </div>
          <p className="mt-1 text-[11px] text-muted-foreground">
            Reading candles, L2 depth, and Futures positioning
          </p>
        </div>
      </div>
    );
  }

  if (agentLivePhase?.phase === "inferring" || isServerInferring) {
    const refNow = nowMs ?? agentLivePhase?.started_at_ms ?? 0;
    const started = agentLivePhase?.started_at_ms ?? refNow;
    const elapsedSec = Math.max(0, (refNow - started) / 1000);
    const alpha = agentLivePhase?.alpha_signal;
    const bias = agentLivePhase?.signal_bias;
    const mark = agentLivePhase?.mark_price;
    const modelLabel = agentLivePhase?.model_name ?? activeModelName;

    return (
      <div className="p-2.5">
        <div className="rounded-xl border border-info/35 bg-background/85 p-2.5">
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="inline-flex min-w-0 items-center gap-2 font-medium text-foreground">
              <Loader2 className="size-3.5 shrink-0 animate-spin text-info" />
              <span className="truncate">
                {agentLivePhase?.thinking_enabled ? "Thinking" : "Deciding"} ·{" "}
                <span className="font-mono text-[11px] text-muted-foreground">{modelLabel}</span>
              </span>
            </span>
            <span className="shrink-0 font-mono text-[11px] text-info tabular-nums">
              {elapsedSec.toFixed(1)}s
            </span>
          </div>
          <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[10px] text-muted-foreground tabular-nums">
            {mark ? <span>${formatPrice(mark)}</span> : null}
            {alpha ? (
              <span>
                α L {(alpha.pl * 100).toFixed(0)}% · S {(alpha.ps * 100).toFixed(0)}% · F{" "}
                {(alpha.pf * 100).toFixed(0)}%
              </span>
            ) : null}
            {bias ? (
              <span
                className={cn(
                  "font-semibold",
                  bias === "BULL"
                    ? "text-positive"
                    : bias === "BEAR"
                      ? "text-negative"
                      : "text-muted-foreground",
                )}
              >
                {bias}
              </span>
            ) : null}
          </div>
        </div>
      </div>
    );
  }

  if (isRunning) {
    const cycleMs = Math.max(2, decisionIntervalSec) * 1000;
    const elapsedSinceLast =
      lastCycleCompletedAtMs && nowMs !== null
        ? Math.max(0, nowMs - lastCycleCompletedAtMs)
        : 0;
    const remainingSec =
      lastCycleCompletedAtMs && nowMs !== null
        ? Math.max(0, Math.ceil((cycleMs - elapsedSinceLast) / 1000))
        : decisionIntervalSec;
    const pct =
      lastCycleCompletedAtMs && nowMs !== null
        ? Math.min(100, Math.max(0, (elapsedSinceLast / cycleMs) * 100))
        : 0;

    return (
      <div className="p-2.5">
        <div className="rounded-xl border border-sidebar-border bg-background/75 px-3 py-2">
          <div className="mb-1.5 flex items-center justify-between gap-2 text-[11px]">
            <span className="inline-flex items-center gap-1.5 text-muted-foreground">
              <span className="size-1.5 animate-pulse rounded-full bg-positive" />
              Monitoring <span className="font-medium text-foreground">{runSymbol}</span>
            </span>
            <span className="inline-flex items-center gap-1 font-mono text-[10px] text-muted-foreground tabular-nums">
              <Clock className="size-3" />
              {remainingSec > 0 ? `${remainingSec}s` : "due"}
            </span>
          </div>
          <div className="h-1 w-full overflow-hidden rounded-full bg-sidebar-accent">
            <div
              className="h-full rounded-full bg-foreground/45 transition-[width] duration-500"
              style={{ width: `${pct}%` }}
            />
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="p-2.5">
      <div className="rounded-xl border border-sidebar-border/80 bg-sidebar-accent/45 px-3 py-2 text-[11px] text-muted-foreground">
        {runStatus === "PAUSED"
          ? "Agent paused — resume from the right rail to continue streaming."
          : "Idle — click Start Run to watch live analysis and decisions."}
      </div>
    </div>
  );
});

export const AgentStreamPanel = memo(function AgentStreamPanel() {
  const decisions = useTradingStore((s) => s.decisions);
  const runStatus = useTradingStore((s) => s.agentStatus?.status ?? "IDLE");
  const activeModelName = useTradingStore(
    (s) => s.agentStatus?.active_model?.name ?? "qwen3-0.6b",
  );
  const agentLivePhase = useTradingStore((s) => s.agentLivePhase);

  const [filterMode, setFilterMode] = useState<"all" | "actions">("all");
  const [pinnedToBottom, setPinnedToBottom] = useState(true);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  // Store keeps newest-first; render oldest -> newest like a live AI chat stream
  const chronological = useMemo(() => {
    const ordered = decisions.slice().reverse();
    if (filterMode === "actions") {
      return ordered.filter((d) => d.action !== "HOLD");
    }
    return ordered;
  }, [decisions, filterMode]);

  const lastDecisionId = chronological[chronological.length - 1]?.id ?? null;

  useEffect(() => {
    if (!pinnedToBottom) return;
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [chronological.length, lastDecisionId, agentLivePhase?.phase, pinnedToBottom]);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    setPinnedToBottom(distFromBottom < 48);
  };

  const jumpToLatest = () => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    setPinnedToBottom(true);
  };

  const statusBadge =
    agentLivePhase?.phase === "analyzing"
      ? { variant: "info" as const, label: "Analyzing" }
      : agentLivePhase?.phase === "inferring"
        ? { variant: "info" as const, label: "Thinking" }
        : runStatus === "RUNNING"
          ? { variant: "positive" as const, label: "Live" }
          : runStatus === "PAUSED"
            ? { variant: "warning" as const, label: "Paused" }
            : { variant: "secondary" as const, label: "Idle" };

  return (
    <aside
      aria-label="Real-time AI agent activity"
      className="flex h-full flex-col bg-sidebar text-sidebar-foreground"
    >
      {/* Recessed Sidebar Header */}
      <div className="border-b border-sidebar-border/60 px-3.5 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Sparkles className="size-3.5 text-sidebar-foreground" />
            <h2 className="text-xs font-semibold tracking-tight text-sidebar-foreground">
              Agent Activity
            </h2>
          </div>
          <Badge variant={statusBadge.variant} className="h-5 px-1.5 text-[10px]">
            {statusBadge.label}
          </Badge>
        </div>

        <div className="mt-2 flex items-center justify-between gap-2">
          <span className="truncate font-mono text-[10px] text-muted-foreground">
            {activeModelName}
          </span>
          <div
            role="group"
            aria-label="Filter agent activity"
            className="inline-flex shrink-0 items-center rounded-lg border border-sidebar-border bg-sidebar-accent/70 p-0.5 text-[10px]"
          >
            <button
              type="button"
              aria-pressed={filterMode === "all"}
              onClick={() => setFilterMode("all")}
              className={cn(
                "cursor-pointer rounded-md px-1.5 py-0.5 font-medium transition-colors",
                filterMode === "all"
                  ? "bg-background text-foreground shadow-xs"
                  : "text-muted-foreground hover:text-foreground",
              )}
            >
              All
            </button>
            <button
              type="button"
              aria-pressed={filterMode === "actions"}
              onClick={() => setFilterMode("actions")}
              className={cn(
                "cursor-pointer rounded-md px-1.5 py-0.5 font-medium transition-colors",
                filterMode === "actions"
                  ? "bg-background text-foreground shadow-xs"
                  : "text-muted-foreground hover:text-foreground",
              )}
            >
              Actions
            </button>
          </div>
        </div>
      </div>

      {/* Scrollable Chat / Timeline Feed */}
      <div className="relative min-h-0 flex-1">
        <div
          ref={scrollRef}
          onScroll={handleScroll}
          className="h-full overflow-y-auto py-1 cex-scroll"
        >
          {chronological.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center px-5 py-8 text-center">
              <div className="mb-2.5 flex size-8 items-center justify-center rounded-full border border-sidebar-border bg-background/70 text-muted-foreground">
                <Sparkles className="size-4" />
              </div>
              <p className="text-xs font-medium text-foreground">
                {filterMode === "actions" && decisions.length > 0
                  ? "No trade actions yet"
                  : "Agent stream is quiet"}
              </p>
              <p className="mt-1 text-[11px] leading-relaxed text-muted-foreground">
                {filterMode === "actions" && decisions.length > 0
                  ? "All logged turns so far were HOLD. Switch to All to inspect reasoning."
                  : "Start a paper run on the right rail to watch real-time analysis, thoughts, and entries appear here."}
              </p>
            </div>
          ) : (
            <div>
              {chronological.map((dec) => (
                <DecisionTurnCard key={dec.id} decision={dec} />
              ))}
            </div>
          )}
        </div>

        {!pinnedToBottom && chronological.length > 0 ? (
          <div className="pointer-events-none absolute inset-x-0 bottom-2 flex justify-center">
            <Button
              variant="secondary"
              size="xs"
              onClick={jumpToLatest}
              className="pointer-events-auto rounded-full border border-border shadow-md"
            >
              <ArrowDown className="size-3" />
              Jump to latest
            </Button>
          </div>
        ) : null}
      </div>

      {/* Live Working Status Footer */}
      <LiveActivityFooter />
    </aside>
  );
});
