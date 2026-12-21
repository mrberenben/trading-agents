"use client";

import { memo, useMemo, useState } from "react";
import {
  Bot,
  Brain,
  Pause,
  Play,
  RotateCcw,
  Square,
  Zap,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { formatCurrency, formatPrice, formatQty } from "@/lib/format";
import { SUPPORTED_TIMEFRAMES, type Timeframe } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

const INTERVAL_OPTIONS = [
  { value: "15", label: "Every 15s" },
  { value: "30", label: "Every 30s" },
  { value: "60", label: "Every 60s" },
  { value: "300", label: "Every 5m" },
  { value: "900", label: "Every 15m" },
];

const SIZE_PRESETS = [0.1, 0.25, 0.5, 1.0];

/** Static/lifecycle controls isolated from live market ticker ticks */
const AgentControlsSection = memo(function AgentControlsSection({
  initialCapital,
  onInitialCapitalChange,
}: {
  initialCapital: string;
  onInitialCapitalChange: (val: string) => void;
}) {
  const activeSymbol = useTradingStore((s) => s.activeSymbol);
  const activeInterval = useTradingStore((s) => s.activeInterval);
  const marketOrder = useTradingStore((s) => s.marketOrder);
  const models = useTradingStore((s) => s.models);
  const runStatus = useTradingStore((s) => s.agentStatus?.status ?? "IDLE");
  const modelLoaded = useTradingStore((s) => s.agentStatus?.model_loaded ?? false);
  const isInferring = useTradingStore((s) => s.agentStatus?.is_inferring ?? false);
  const runtimeDevice = useTradingStore((s) => s.agentStatus?.device ?? null);
  const lastError = useTradingStore((s) => s.agentStatus?.last_error ?? null);
  const agentBusy = useTradingStore((s) => s.agentBusy);

  const selectSymbol = useTradingStore((s) => s.selectSymbol);
  const selectInterval = useTradingStore((s) => s.selectInterval);
  const activateModel = useTradingStore((s) => s.activateModel);
  const startAgent = useTradingStore((s) => s.startAgent);
  const pauseAgent = useTradingStore((s) => s.pauseAgent);
  const stopAgent = useTradingStore((s) => s.stopAgent);
  const resetAgent = useTradingStore((s) => s.resetAgent);

  const [decisionIntervalSec, setDecisionIntervalSec] = useState("60");
  const [thinkingEnabled, setThinkingEnabled] = useState(false);

  const isRunning = runStatus === "RUNNING";
  const isPaused = runStatus === "PAUSED";

  const activeModelId = useMemo(() => {
    const active = models.find((m) => m.is_active) ?? models[0];
    return active ? String(active.id) : "";
  }, [models]);

  const symbolOptions = useMemo(
    () =>
      (marketOrder.length > 0 ? marketOrder : ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]).map(
        (sym) => ({ value: sym, label: sym }),
      ),
    [marketOrder],
  );

  const timeframeOptions = useMemo(
    () => SUPPORTED_TIMEFRAMES.map((tf) => ({ value: tf, label: tf })),
    [],
  );

  const modelOptions = useMemo(
    () =>
      models.map((m) => ({
        value: String(m.id),
        label: m.name,
        sublabel: `${m.training_type.toUpperCase()} · ${m.base_model}`,
      })),
    [models],
  );

  const buildPayload = () => {
    const parsedCap = Number(initialCapital);
    return {
      symbol: activeSymbol,
      timeframe: activeInterval,
      decision_interval_sec: Number(decisionIntervalSec) || 60,
      model_version_id: activeModelId ? Number(activeModelId) : null,
      thinking_enabled: thinkingEnabled,
      initial_capital: Number.isFinite(parsedCap) && parsedCap > 0 ? parsedCap : 10_000,
      resume_if_paused: true,
    };
  };

  return (
    <div className="border-b border-[var(--border-subtle)] p-3">
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            <Bot className="h-4 w-4 text-amber-400" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
              AI Agent
            </h2>
          </div>
          <div className="flex items-center gap-1">
            {isInferring ? (
              <Badge variant="ai">INFERRING</Badge>
            ) : modelLoaded ? (
              <Badge variant="neutral">{(runtimeDevice ?? "GPU").toUpperCase()}</Badge>
            ) : null}
            <Badge
              variant={
                isRunning ? "up" : isPaused ? "accent" : runStatus === "STOPPED" ? "down" : "neutral"
              }
            >
              {runStatus}
            </Badge>
          </div>
        </div>
        {lastError ? (
          <div
            role="alert"
            className="mb-2.5 rounded border border-[#f6465d]/30 bg-[#f6465d]/10 px-2 py-1 font-mono text-[10px] text-[#f6465d]"
          >
            {lastError}
          </div>
        ) : null}

      <div className="space-y-2.5">
        <div>
          <label className="mb-1 block text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
            Model Checkpoint
          </label>
          <Select
            aria-label="Model checkpoint"
            value={activeModelId}
            onValueChange={(val) => void activateModel(Number(val))}
            options={modelOptions}
            placeholder="qwen3-0.6b-base"
            disabled={agentBusy || modelOptions.length === 0}
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
              Target Pair
            </label>
            <Select
              aria-label="Target pair"
              value={activeSymbol}
              onValueChange={(val) => void selectSymbol(val)}
              options={symbolOptions}
            />
          </div>
          <div>
            <label className="mb-1 block text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
              Timeframe
            </label>
            <Select
              aria-label="Candle timeframe"
              value={activeInterval}
              onValueChange={(val) => void selectInterval(val as Timeframe)}
              options={timeframeOptions}
            />
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
              Decision Cycle
            </label>
            <Select
              aria-label="Decision interval"
              value={decisionIntervalSec}
              onValueChange={setDecisionIntervalSec}
              options={INTERVAL_OPTIONS}
            />
          </div>
          <div>
            <label
              htmlFor="initial-capital-input"
              className="mb-1 block text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]"
            >
              Start Capital ($)
            </label>
            <Input
              id="initial-capital-input"
              type="number"
              min={100}
              step={500}
              value={initialCapital}
              onChange={(e) => onInitialCapitalChange(e.target.value)}
              className="font-mono tabular-nums"
            />
          </div>
        </div>

        <div className="flex items-center justify-between rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2.5 py-2">
          <div className="flex items-center gap-2">
            <Brain className="h-3.5 w-3.5 text-sky-400" />
            <div className="leading-tight">
              <label
                htmlFor="thinking-mode-switch"
                className="block cursor-pointer text-xs font-medium text-[var(--text-primary)]"
              >
                Thinking Mode
              </label>
              <span className="text-[10px] text-[var(--text-muted)]">
                Enable &lt;think&gt; reasoning trace
              </span>
            </div>
          </div>
          <Switch
            id="thinking-mode-switch"
            checked={thinkingEnabled}
            onCheckedChange={setThinkingEnabled}
            aria-label="Toggle Thinking Mode"
          />
        </div>

        <div className="grid grid-cols-2 gap-1.5 pt-0.5">
          <Button
            variant="accent"
            size="sm"
            disabled={agentBusy || isRunning}
            onClick={() => void startAgent(buildPayload())}
          >
            <Play className="h-3 w-3" />
            {isPaused ? "Resume" : "Start Run"}
          </Button>
          <Button
            variant="default"
            size="sm"
            disabled={agentBusy || !isRunning}
            onClick={() => void pauseAgent()}
          >
            <Pause className="h-3 w-3" />
            Pause
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={agentBusy || runStatus === "IDLE" || runStatus === "STOPPED"}
            onClick={() => void stopAgent()}
          >
            <Square className="h-3 w-3" />
            Stop
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={agentBusy}
            onClick={() => void resetAgent(buildPayload())}
          >
            <RotateCcw className="h-3 w-3" />
            Reset
          </Button>
        </div>
      </div>
    </div>
  );
});

const ManualOrderSection = memo(function ManualOrderSection({
  initialCapital,
}: {
  initialCapital: string;
}) {
  const activeSymbol = useTradingStore((s) => s.activeSymbol);
  const market = useTradingStore((s) => s.markets[s.activeSymbol]);
  const portfolio = useTradingStore((s) => s.portfolio);
  const submittingOrder = useTradingStore((s) => s.submittingOrder);
  const lastOrderFeedback = useTradingStore((s) => s.lastOrderFeedback);
  const placeManualOrder = useTradingStore((s) => s.placeManualOrder);

  const [orderSide, setOrderSide] = useState<"BUY" | "SELL">("BUY");
  const [sizePct, setSizePct] = useState<number>(0.25);

  const baseAsset = activeSymbol.replace(/USDT$/, "");
  const availableCash = portfolio?.cash_usdt ?? Number(initialCapital || 10000);
  const activePos = portfolio?.positions.find((p) => p.symbol === activeSymbol);
  const availableBaseQty = activePos?.qty ?? 0;

  const estOrderNotional =
    orderSide === "BUY"
      ? availableCash * sizePct
      : availableBaseQty * sizePct * (market?.bid ?? market?.price ?? 0);
  const estOrderQty =
    orderSide === "BUY"
      ? market && market.ask > 0
        ? (estOrderNotional * 0.999) / market.ask
        : 0
      : availableBaseQty * sizePct;

  const handleSubmitOrder = async () => {
    await placeManualOrder({
      symbol: activeSymbol,
      side: orderSide,
      size_pct: sizePct,
    });
  };

  return (
    <div className="flex-1 p-3">
      <div className="mb-2.5 flex items-center justify-between">
        <div className="flex items-center gap-1.5">
          <Zap className="h-3.5 w-3.5 text-[#0ecb81]" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
            Manual Sim Order
          </h3>
        </div>
        <span className="font-mono text-[10px] text-[var(--text-muted)]">Market · 0.1% fee</span>
      </div>

      <div className="mb-3 grid grid-cols-2 gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-0.5">
        <button
          type="button"
          onClick={() => setOrderSide("BUY")}
          className={cn(
            "cursor-pointer rounded py-1.5 text-xs font-semibold transition-colors",
            orderSide === "BUY"
              ? "bg-[#0ecb81] text-[#041a11]"
              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]",
          )}
        >
          Buy {baseAsset}
        </button>
        <button
          type="button"
          onClick={() => setOrderSide("SELL")}
          className={cn(
            "cursor-pointer rounded py-1.5 text-xs font-semibold transition-colors",
            orderSide === "SELL"
              ? "bg-[#f6465d] text-white"
              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]",
          )}
        >
          Sell {baseAsset}
        </button>
      </div>

      <div className="mb-2 flex items-center justify-between text-[11px]">
        <span className="text-[var(--text-muted)]">Available</span>
        <span className="font-mono font-medium text-[var(--text-primary)] tabular-nums">
          {orderSide === "BUY"
            ? `${formatCurrency(availableCash)} USDT`
            : `${formatQty(availableBaseQty)} ${baseAsset}`}
        </span>
      </div>

      <div className="mb-3 grid grid-cols-4 gap-1">
        {SIZE_PRESETS.map((pct) => {
          const active = sizePct === pct;
          return (
            <button
              key={pct}
              type="button"
              onClick={() => setSizePct(pct)}
              className={cn(
                "cursor-pointer rounded border py-1 font-mono text-[11px] font-medium transition-colors tabular-nums",
                active
                  ? "border-amber-400/60 bg-amber-400/15 text-amber-300"
                  : "border-[var(--border-subtle)] bg-[var(--bg-inset)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]",
              )}
            >
              {Math.round(pct * 100)}%
            </button>
          );
        })}
      </div>

      <div className="mb-3 space-y-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5 font-mono text-[11px] tabular-nums">
        <div className="flex justify-between">
          <span className="text-[var(--text-muted)]">
            Est. {orderSide === "BUY" ? "Ask" : "Bid"}
          </span>
          <span className="text-[var(--text-primary)]">
            ${market ? formatPrice(orderSide === "BUY" ? market.ask : market.bid) : "--"}
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-[var(--text-muted)]">Est. Qty</span>
          <span className="text-[var(--text-primary)]">
            {formatQty(estOrderQty)} {baseAsset}
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-[var(--text-muted)]">Est. Notional</span>
          <span className="text-[var(--text-primary)]">{formatCurrency(estOrderNotional)}</span>
        </div>
      </div>

      <Button
        variant={orderSide === "BUY" ? "buy" : "sell"}
        size="lg"
        className="w-full"
        disabled={
          submittingOrder ||
          !market ||
          (orderSide === "SELL" && availableBaseQty <= 0) ||
          (orderSide === "BUY" && availableCash < 10)
        }
        onClick={() => void handleSubmitOrder()}
      >
        {submittingOrder
          ? "Executing…"
          : `${orderSide} ${Math.round(sizePct * 100)}% ${baseAsset} (Paper)`}
      </Button>

      {lastOrderFeedback ? (
        <div
          role="status"
          className={cn(
            "mt-2.5 rounded border px-2.5 py-1.5 font-mono text-[11px]",
            lastOrderFeedback.status === "FILLED"
              ? "border-[#0ecb81]/30 bg-[#0ecb81]/10 text-[#0ecb81]"
              : "border-[#f6465d]/30 bg-[#f6465d]/10 text-[#f6465d]",
          )}
        >
          {lastOrderFeedback.message}
        </div>
      ) : null}
    </div>
  );
});

export const AgentPanel = memo(function AgentPanel() {
  const [initialCapital, setInitialCapital] = useState("10000");

  return (
    <aside
      aria-label="AI Agent and Paper Order Panel"
      className="flex h-full flex-col overflow-y-auto border-l border-[var(--border-subtle)] bg-[var(--bg-panel)] cex-scroll"
    >
      <AgentControlsSection
        initialCapital={initialCapital}
        onInitialCapitalChange={setInitialCapital}
      />
      <ManualOrderSection initialCapital={initialCapital} />
    </aside>
  );
});
