"use client";

import { memo, useEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, ChevronRight } from "lucide-react";
import { ThinkingOrb } from "thinking-orbs";
import { Button } from "@/components/ui/button";
import { formatPrice, formatTime } from "@/lib/format";
import type { DecisionOut } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

interface ParsedDecisionMeta {
  reason: string | null;
  markPrice: number | null;
  posRoe: number | null;
}

function parseDecisionMeta(dec: DecisionOut): ParsedDecisionMeta {
  let reason: string | null = null;
  let markPrice: number | null = null;
  let posRoe: number | null = null;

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

  if (dec.state_json) {
    try {
      const st = JSON.parse(dec.state_json) as Record<string, unknown>;
      if (typeof st.px === "number" && Number.isFinite(st.px) && st.px > 0) {
        markPrice = st.px;
      }
      const p = st.p as Record<string, unknown> | undefined;
      if (
        p &&
        typeof p.side === "string" &&
        p.side.toUpperCase() !== "FLAT" &&
        typeof p.roe === "number"
      ) {
        posRoe = p.roe;
      }
    } catch {
      // Ignore malformed legacy state_json
    }
  }

  return { reason, markPrice, posRoe };
}

function formatActionLabel(
  action: string,
  leverage?: number | null,
): { label: string; isTrade: boolean; colorClass: string; isClose: boolean } {
  const lev = leverage && leverage > 1 ? ` ${leverage}x` : "";
  switch (action) {
    case "OPEN_LONG":
      return { label: `Long${lev}`, isTrade: true, colorClass: "text-positive", isClose: false };
    case "BUY":
      return { label: `Buy${lev}`, isTrade: true, colorClass: "text-positive", isClose: false };
    case "OPEN_SHORT":
      return { label: `Short${lev}`, isTrade: true, colorClass: "text-negative", isClose: false };
    case "SELL":
      return { label: `Sell${lev}`, isTrade: true, colorClass: "text-negative", isClose: false };
    case "CLOSE":
      return { label: "Close", isTrade: true, colorClass: "text-foreground/70", isClose: true };
    default:
      return { label: "Hold", isTrade: false, colorClass: "text-muted-foreground", isClose: false };
  }
}

const DecisionTurnItem = memo(function DecisionTurnItem({
  decision,
}: {
  decision: DecisionOut;
}) {
  const [thinkOpen, setThinkOpen] = useState(false);
  const [rawOpen, setRawOpen] = useState(false);

  const meta = useMemo(() => parseDecisionMeta(decision), [decision]);
  const action = formatActionLabel(decision.action, decision.leverage);
  const confPct = Math.max(0, Math.min(100, Math.round(decision.confidence * 100)));
  const sizePct = Math.max(0, Math.min(100, Math.round(decision.size_pct * 100)));

  const summaryParts: string[] = [];
  if (action.isClose && meta.posRoe !== null) {
    summaryParts.push(`${meta.posRoe >= 0 ? "+" : ""}${meta.posRoe.toFixed(1)}% ROE`);
  } else if (action.isTrade && sizePct > 0) {
    summaryParts.push(`${sizePct}% margin`);
  }
  summaryParts.push(`${confPct}% conf`);
  if (decision.executed_order_id) {
    summaryParts.push(`#${decision.executed_order_id}`);
  }
  if (!decision.valid_json) {
    summaryParts.push("Fallback");
  }

  return (
    <article
      className={cn(
        "border-b border-sidebar-border/45 px-3.5 transition-colors last:border-b-0 hover:bg-sidebar-accent/35",
        action.isTrade ? "py-3" : "py-2.5",
      )}
    >
      {/* Line 1: Action + Price + Timestamp */}
      <div className="flex items-baseline justify-between gap-2">
        <div className="flex min-w-0 items-baseline gap-2">
          <span
            className={cn(
              "shrink-0 tracking-tight",
              action.isTrade ? "text-xs font-semibold" : "text-[11px] font-medium",
              action.colorClass,
            )}
          >
            {action.label}
          </span>
          {meta.markPrice ? (
            <span className="truncate font-mono text-[11px] text-muted-foreground tabular-nums">
              ${formatPrice(meta.markPrice)}
            </span>
          ) : (
            <span className="truncate font-mono text-[11px] text-muted-foreground">
              {decision.symbol}
            </span>
          )}
        </div>
        <span className="shrink-0 font-mono text-[10px] text-muted-foreground/70 tabular-nums">
          {formatTime(decision.timestamp)}
        </span>
      </div>

      {/* Line 2: Clear plain-language rationale */}
      <p
        className={cn(
          "mt-1 leading-relaxed text-pretty",
          action.isTrade
            ? "text-xs text-foreground/90"
            : "text-[11.5px] text-muted-foreground",
        )}
      >
        {meta.reason ??
          (decision.valid_json
            ? action.isTrade
              ? `Executed ${action.label.toLowerCase()} on ${decision.symbol}.`
              : "No clear edge; holding current position."
            : "Invalid model output — defaulted to Hold.")}
      </p>

      {/* Line 3: Quiet inline summary + Thought / JSON disclosures */}
      <div className="mt-1.5 flex items-center justify-between gap-2 text-[10.5px] text-muted-foreground/80">
        <span className="truncate font-mono text-[10px] tabular-nums">
          {summaryParts.join(" · ")}
        </span>

        <div className="flex shrink-0 items-center gap-2">
          {decision.thinking_text ? (
            <button
              type="button"
              onClick={() => setThinkOpen((v) => !v)}
              aria-expanded={thinkOpen}
              className="inline-flex cursor-pointer items-center gap-0.5 text-[10.5px] text-muted-foreground transition-colors hover:text-foreground"
            >
              <ChevronRight
                className={cn(
                  "size-2.5 transition-transform duration-150",
                  thinkOpen && "rotate-90",
                )}
              />
              Thought
            </button>
          ) : null}

          <button
            type="button"
            onClick={() => setRawOpen((v) => !v)}
            aria-expanded={rawOpen}
            className="cursor-pointer text-[10.5px] text-muted-foreground transition-colors hover:text-foreground"
          >
            {rawOpen ? "Hide JSON" : "JSON"}
          </button>
        </div>
      </div>

      {/* Inline expanded Thought (clean quote style, no heavy box) */}
      {thinkOpen && decision.thinking_text ? (
        <div className="mt-2 max-h-36 overflow-y-auto whitespace-pre-wrap border-l border-sidebar-border pl-2.5 text-[11px] leading-relaxed text-muted-foreground cex-scroll">
          {decision.thinking_text}
        </div>
      ) : null}

      {/* Inline expanded Raw JSON */}
      {rawOpen ? (
        <pre className="mt-2 max-h-32 overflow-auto whitespace-pre-wrap rounded-md bg-sidebar-accent/60 p-2 font-mono text-[10px] leading-relaxed text-muted-foreground cex-scroll">
          {decision.raw_output}
        </pre>
      ) : null}
    </article>
  );
});

const LiveActivityFooter = memo(function LiveActivityFooter() {
  const runStatus = useTradingStore((s) => s.agentStatus?.status ?? "IDLE");
  const runSymbol = useTradingStore((s) => s.agentStatus?.run?.symbol ?? s.activeSymbol);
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

  // 1. Scanning / Analyzing market state
  if (agentLivePhase?.phase === "analyzing") {
    const refNow = nowMs ?? agentLivePhase.started_at_ms ?? 0;
    const elapsedSec = Math.max(
      0,
      (refNow - (agentLivePhase.started_at_ms ?? refNow)) / 1000,
    );
    return (
      <div className="border-t border-sidebar-border/60 px-3.5 py-3">
        <div className="flex items-center justify-between gap-2.5">
          <div className="flex min-w-0 items-center gap-2.5">
            <ThinkingOrb
              state="searching"
              size={20}
              theme="auto"
              aria-label="Scanning market"
              className="shrink-0"
            />
            <div className="min-w-0 leading-tight">
              <div className="truncate text-xs font-medium text-foreground">
                Scanning {agentLivePhase.symbol}
              </div>
              <div className="truncate text-[10.5px] text-muted-foreground">
                Reading candles &amp; order flow
              </div>
            </div>
          </div>
          <span className="shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums">
            {elapsedSec.toFixed(1)}s
          </span>
        </div>
      </div>
    );
  }

  // 2. Thinking / Deciding (LLM inference)
  if (agentLivePhase?.phase === "inferring" || isServerInferring) {
    const refNow = nowMs ?? agentLivePhase?.started_at_ms ?? 0;
    const started = agentLivePhase?.started_at_ms ?? refNow;
    const elapsedSec = Math.max(0, (refNow - started) / 1000);
    const isThinking = Boolean(agentLivePhase?.thinking_enabled);
    const mark = agentLivePhase?.mark_price;

    return (
      <div className="border-t border-sidebar-border/60 px-3.5 py-3">
        <div className="flex items-center justify-between gap-2.5">
          <div className="flex min-w-0 items-center gap-2.5">
            <ThinkingOrb
              state={isThinking ? "solving" : "working"}
              size={20}
              theme="auto"
              aria-label={isThinking ? "Agent thinking" : "Agent deciding"}
              className="shrink-0"
            />
            <div className="min-w-0 leading-tight">
              <div className="truncate text-xs font-medium text-foreground">
                {isThinking ? "Thinking…" : "Deciding…"}
              </div>
              <div className="truncate font-mono text-[10.5px] text-muted-foreground tabular-nums">
                {agentLivePhase?.symbol ?? runSymbol}
                {mark ? ` · $${formatPrice(mark)}` : ""}
              </div>
            </div>
          </div>
          <span className="shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums">
            {elapsedSec.toFixed(1)}s
          </span>
        </div>
      </div>
    );
  }

  // 3. Monitoring between cycles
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

    return (
      <div className="border-t border-sidebar-border/60 px-3.5 py-3">
        <div className="flex items-center justify-between gap-2.5">
          <div className="flex min-w-0 items-center gap-2.5">
            <ThinkingOrb
              state="breathing"
              size={20}
              theme="auto"
              aria-label="Monitoring market"
              className="shrink-0"
            />
            <span className="truncate text-xs text-muted-foreground">
              Monitoring <span className="font-medium text-foreground">{runSymbol}</span>
            </span>
          </div>
          <span className="shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums">
            {remainingSec > 0 ? `${remainingSec}s` : "now"}
          </span>
        </div>
      </div>
    );
  }

  // 4. Paused or Idle
  return (
    <div className="border-t border-sidebar-border/60 px-3.5 py-3">
      <div className="flex items-center gap-2.5">
        <ThinkingOrb
          state={runStatus === "PAUSED" ? "breathing" : "listening"}
          size={20}
          theme="auto"
          paused
          aria-label={runStatus === "PAUSED" ? "Agent paused" : "Agent idle"}
          className="shrink-0 opacity-50"
        />
        <span className="text-xs text-muted-foreground">
          {runStatus === "PAUSED" ? "Paused" : "Idle — start a run to begin"}
        </span>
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

  const tradeCount = useMemo(
    () => decisions.reduce((acc, d) => acc + (d.action !== "HOLD" ? 1 : 0), 0),
    [decisions],
  );

  // Store keeps newest-first; render oldest -> newest like a live chat stream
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

  const isRunning = runStatus === "RUNNING";
  const statusLabel =
    agentLivePhase?.phase === "analyzing"
      ? "Scanning"
      : agentLivePhase?.phase === "inferring"
        ? agentLivePhase.thinking_enabled
          ? "Thinking"
          : "Deciding"
        : isRunning
          ? "Live"
          : runStatus === "PAUSED"
            ? "Paused"
            : "Idle";

  return (
    <aside
      aria-label="Real-time AI agent activity"
      className="flex h-full flex-col bg-sidebar text-sidebar-foreground"
    >
      {/* Minimal Header */}
      <div className="border-b border-sidebar-border/60 px-3.5 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-[13px] font-medium tracking-tight text-sidebar-foreground">
            Agent Activity
          </h2>
          <span
            className={cn(
              "text-[11px] font-medium",
              isRunning ? "text-foreground/80" : "text-muted-foreground",
            )}
          >
            {statusLabel}
          </span>
        </div>

        <div className="mt-1.5 flex items-center justify-between gap-2">
          <span className="truncate font-mono text-[10px] text-muted-foreground/80">
            {activeModelName}
          </span>
          <div
            role="group"
            aria-label="Filter agent activity"
            className="flex shrink-0 items-center gap-2.5 text-[11px]"
          >
            <button
              type="button"
              aria-pressed={filterMode === "all"}
              onClick={() => setFilterMode("all")}
              className={cn(
                "cursor-pointer transition-colors",
                filterMode === "all"
                  ? "font-medium text-foreground"
                  : "text-muted-foreground hover:text-foreground",
              )}
            >
              All{decisions.length > 0 ? ` ${decisions.length}` : ""}
            </button>
            <button
              type="button"
              aria-pressed={filterMode === "actions"}
              onClick={() => setFilterMode("actions")}
              className={cn(
                "cursor-pointer transition-colors",
                filterMode === "actions"
                  ? "font-medium text-foreground"
                  : "text-muted-foreground hover:text-foreground",
              )}
            >
              Trades{tradeCount > 0 ? ` ${tradeCount}` : ""}
            </button>
          </div>
        </div>
      </div>

      {/* Scrollable Timeline Feed */}
      <div className="relative min-h-0 flex-1">
        <div
          ref={scrollRef}
          onScroll={handleScroll}
          className="h-full overflow-y-auto cex-scroll"
        >
          {chronological.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center px-6 py-8 text-center">
              <ThinkingOrb
                state={isRunning ? "breathing" : "listening"}
                size={64}
                theme="auto"
                paused={!isRunning}
                aria-label="Agent waiting"
                className="mb-4"
              />
              <p className="text-xs font-medium text-foreground">
                {filterMode === "actions" && decisions.length > 0
                  ? "No trades yet"
                  : "Waiting for decisions"}
              </p>
              <p className="mt-1 text-[11px] leading-relaxed text-muted-foreground text-pretty">
                {filterMode === "actions" && decisions.length > 0
                  ? "All cycles so far held flat. Switch to All to read each turn."
                  : "Start a paper run on the right to stream live decisions here."}
              </p>
            </div>
          ) : (
            <div>
              {chronological.map((dec) => (
                <DecisionTurnItem key={dec.id} decision={dec} />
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
              Latest
            </Button>
          </div>
        ) : null}
      </div>

      {/* Live ThinkingOrb Footer */}
      <LiveActivityFooter />
    </aside>
  );
});
