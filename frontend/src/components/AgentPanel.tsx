"use client";

import { memo, useMemo, useState } from "react";
import {
  Brain,
  Flame,
  Layers,
  Pause,
  Play,
  RotateCcw,
  Shield,
  Square,
  X,
} from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { formatCurrency, formatPrice, formatQty } from "@/lib/format";
import {
  RISK_TIERS,
  SUPPORTED_TIMEFRAMES,
  getRiskTier,
  type PositionSide,
  type RiskProfile,
  type RiskTone,
  type Timeframe,
} from "@/lib/types";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

const INTERVAL_OPTIONS = [
  { value: "5", label: "Every 5s (Replay)" },
  { value: "15", label: "Every 15s" },
  { value: "30", label: "Every 30s" },
  { value: "60", label: "Every 60s" },
  { value: "300", label: "Every 5m" },
  { value: "900", label: "Every 15m" },
];

const SIZE_PRESETS = [0.1, 0.25, 0.5, 1.0];
const LEVERAGE_CHIPS = [5, 15, 25, 50, 100];
const MMR = 0.004;

const RISK_TONE_TEXT: Record<RiskTone, string> = {
  safe: "text-risk-safe",
  moderate: "text-risk-moderate",
  balanced: "text-risk-balanced",
  high: "text-risk-high",
  extreme: "text-risk-extreme",
};

const RISK_TONE_BADGE: Record<RiskTone, string> = {
  safe: "border-risk-safe/30 bg-risk-safe/12 text-risk-safe",
  moderate: "border-risk-moderate/30 bg-risk-moderate/12 text-risk-moderate",
  balanced: "border-risk-balanced/30 bg-risk-balanced/12 text-risk-balanced",
  high: "border-risk-high/30 bg-risk-high/12 text-risk-high",
  extreme: "border-risk-extreme/30 bg-risk-extreme/12 text-risk-extreme",
};

function clampSafeSlPct(slPct: number, leverage: number): number {
  const liqDistPct = Math.max(0.05, (1 / leverage - MMR) * 100);
  return Math.min(slPct, Math.max(0.05, 0.75 * liqDistPct));
}

const AgentControlsSection = memo(function AgentControlsSection({
  initialCapital,
  onInitialCapitalChange,
  onRiskDefaultsChange,
  onOpenModels,
}: {
  initialCapital: string;
  onInitialCapitalChange: (val: string) => void;
  onRiskDefaultsChange: (next: {
    leverage: number;
    tpPct: number | null;
    slPct: number | null;
  }) => void;
  onOpenModels?: () => void;
}) {
  const activeSymbol = useTradingStore((s) => s.activeSymbol);
  const activeInterval = useTradingStore((s) => s.activeInterval);
  const marketOrder = useTradingStore((s) => s.marketOrder);
  const models = useTradingStore((s) => s.models);
  const runStatus = useTradingStore((s) => s.agentStatus?.status ?? "IDLE");
  const serverIntervalSec = useTradingStore((s) => s.agentStatus?.decision_interval_sec ?? null);
  const serverThinkingEnabled = useTradingStore(
    (s) => s.agentStatus?.run?.thinking_enabled ?? null,
  );
  const serverRiskControlEnabled = useTradingStore(
    (s) => s.agentStatus?.run?.risk_control_enabled ?? null,
  );
  const serverRiskProfile = useTradingStore((s) => s.agentStatus?.run?.risk_profile ?? null);
  const serverLeverage = useTradingStore((s) => s.agentStatus?.run?.leverage ?? null);
  const modelLoaded = useTradingStore((s) => s.agentStatus?.model_loaded ?? false);
  const isInferring = useTradingStore((s) => s.agentStatus?.is_inferring ?? false);
  const runtimeDevice = useTradingStore((s) => s.agentStatus?.device ?? null);
  const lastError = useTradingStore((s) => s.agentStatus?.last_error ?? null);
  const agentBusy = useTradingStore((s) => s.agentBusy);

  const selectSymbol = useTradingStore((s) => s.selectSymbol);
  const selectInterval = useTradingStore((s) => s.selectInterval);
  const activateModel = useTradingStore((s) => s.activateModel);
  const updateAgentConfig = useTradingStore((s) => s.updateAgentConfig);
  const startAgent = useTradingStore((s) => s.startAgent);
  const pauseAgent = useTradingStore((s) => s.pauseAgent);
  const stopAgent = useTradingStore((s) => s.stopAgent);
  const resetAgent = useTradingStore((s) => s.resetAgent);

  const [localIntervalSec, setLocalIntervalSec] = useState<string | null>(null);
  const [localThinkingEnabled, setLocalThinkingEnabled] = useState<boolean | null>(null);
  const [localRiskEnabled, setLocalRiskEnabled] = useState<boolean | null>(null);
  const [localRiskProfile, setLocalRiskProfile] = useState<RiskProfile | null>(null);
  const [localLeverage, setLocalLeverage] = useState<number | null>(null);

  const isRunning = runStatus === "RUNNING";
  const isPaused = runStatus === "PAUSED";
  const decisionIntervalSec = localIntervalSec ?? String(serverIntervalSec ?? 60);
  const thinkingEnabled = localThinkingEnabled ?? Boolean(serverThinkingEnabled ?? false);
  const riskControlEnabled = localRiskEnabled ?? Boolean(serverRiskControlEnabled ?? true);
  const riskProfile = (localRiskProfile ??
    (serverRiskProfile as RiskProfile | null) ??
    "BALANCED") as RiskProfile;
  const activeTier = getRiskTier(riskProfile);
  const leverage = localLeverage ?? (serverLeverage ?? activeTier.leverage);

  const effectiveSlPct = clampSafeSlPct(activeTier.slPricePct, leverage);
  const effectiveTpPct = activeTier.tpPricePct;
  const estTpRoe = effectiveTpPct * leverage;
  const estSlRoe = effectiveSlPct * leverage;

  const handleIntervalChange = (val: string) => {
    setLocalIntervalSec(val);
    const parsed = Number(val);
    if (Number.isFinite(parsed) && parsed >= 2) {
      void updateAgentConfig({ decision_interval_sec: parsed });
    }
  };

  const handleThinkingChange = (checked: boolean) => {
    setLocalThinkingEnabled(checked);
    if (isRunning || isPaused) {
      void updateAgentConfig({ thinking_enabled: checked });
    }
  };

  const handleRiskToggle = (checked: boolean) => {
    setLocalRiskEnabled(checked);
    onRiskDefaultsChange({
      leverage,
      tpPct: checked ? effectiveTpPct : null,
      slPct: checked ? effectiveSlPct : null,
    });
    if (isRunning || isPaused) {
      void updateAgentConfig({
        risk_control_enabled: checked,
        risk_profile: riskProfile,
        leverage,
      });
    }
  };

  const handleTierSelect = (stepIndex: number, commit = true) => {
    const tier = RISK_TIERS[Math.max(0, Math.min(RISK_TIERS.length - 1, stepIndex))];
    setLocalRiskProfile(tier.profile);
    setLocalLeverage(tier.leverage);
    onRiskDefaultsChange({
      leverage: tier.leverage,
      tpPct: tier.tpPricePct,
      slPct: tier.slPricePct,
    });
    if (commit && (isRunning || isPaused)) {
      void updateAgentConfig({
        risk_control_enabled: true,
        risk_profile: tier.profile,
        leverage: tier.leverage,
      });
    }
  };

  const handleCustomLeverageChange = (nextLev: number, commit = true) => {
    const clamped = Math.max(5, Math.min(100, Math.round(nextLev)));
    setLocalLeverage(clamped);
    const nearest = RISK_TIERS.reduce((best, cur) =>
      Math.abs(cur.leverage - clamped) < Math.abs(best.leverage - clamped) ? cur : best,
    );
    setLocalRiskProfile(nearest.profile);
    onRiskDefaultsChange({
      leverage: clamped,
      tpPct: nearest.tpPricePct,
      slPct: clampSafeSlPct(nearest.slPricePct, clamped),
    });
    if (commit && (isRunning || isPaused)) {
      void updateAgentConfig({
        risk_profile: nearest.profile,
        leverage: clamped,
      });
    }
  };

  const activeModel = useMemo(
    () => models.find((m) => m.is_active) ?? models[0] ?? null,
    [models],
  );
  const activeModelId = activeModel ? String(activeModel.id) : "";

  const symbolList = useMemo(
    () => (marketOrder.length > 0 ? marketOrder : ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]),
    [marketOrder],
  );

  const selectedIntervalLabel =
    INTERVAL_OPTIONS.find((opt) => opt.value === decisionIntervalSec)?.label ??
    `Every ${decisionIntervalSec}s`;

  const buildPayload = () => {
    const parsedCap = Number(initialCapital);
    return {
      symbol: activeSymbol,
      timeframe: activeInterval,
      decision_interval_sec: Number(decisionIntervalSec) || 60,
      model_version_id: activeModelId ? Number(activeModelId) : null,
      thinking_enabled: thinkingEnabled,
      initial_capital: Number.isFinite(parsedCap) && parsedCap > 0 ? parsedCap : 10_000,
      risk_control_enabled: riskControlEnabled,
      risk_profile: riskProfile,
      leverage,
      resume_if_paused: true,
    };
  };

  return (
    <div className="flex flex-col gap-3 p-3">
      {/* Status strip */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Badge
            variant={
              isRunning
                ? "positive"
                : isPaused
                  ? "warning"
                  : runStatus === "STOPPED"
                    ? "negative"
                    : "secondary"
            }
            className="h-5 px-1.5 font-mono text-[10px]"
          >
            {runStatus}
          </Badge>
          {isInferring ? (
            <Badge variant="info" className="h-5 px-1.5 font-mono text-[10px]">
              INFERRING
            </Badge>
          ) : modelLoaded ? (
            <Badge variant="outline" className="h-5 px-1.5 font-mono text-[10px] text-muted-foreground">
              {(runtimeDevice ?? "GPU").toUpperCase()}
            </Badge>
          ) : null}
        </div>
        {onOpenModels ? (
          <Button
            variant="ghost"
            size="xs"
            onClick={onOpenModels}
            className="h-6 px-1.5 text-[11px] text-muted-foreground hover:text-foreground"
          >
            <Layers className="size-3" />
            Retrain
          </Button>
        ) : null}
      </div>

      {lastError ? (
        <Alert variant="destructive" className="px-2.5 py-2">
          <AlertDescription className="font-mono text-[11px]">{lastError}</AlertDescription>
        </Alert>
      ) : null}

      {/* Model Checkpoint */}
      <div className="space-y-1">
        <Label className="text-[11px] font-medium text-muted-foreground">Model Checkpoint</Label>
        <Select
          value={activeModelId}
          onValueChange={(val) => {
            if (val) void activateModel(Number(val));
          }}
          disabled={agentBusy || models.length === 0}
        >
          <SelectTrigger aria-label="Model checkpoint" size="sm" className="w-full text-xs">
            <SelectValue placeholder="qwen3-0.6b-base">
              {activeModel?.name ?? "qwen3-0.6b-base"}
            </SelectValue>
          </SelectTrigger>
          <SelectContent align="start">
            {models.map((m) => (
              <SelectItem key={m.id} value={String(m.id)} className="text-xs">
                <div className="flex flex-col leading-tight">
                  <span className="font-medium">{m.name}</span>
                  <span className="text-[10px] text-muted-foreground">
                    {m.training_type.toUpperCase()} · {m.base_model}
                  </span>
                </div>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>

      {/* Pair & Timeframe */}
      <div className="grid grid-cols-2 gap-2">
        <div className="space-y-1">
          <Label className="text-[11px] font-medium text-muted-foreground">Target Pair</Label>
          <Select
            value={activeSymbol}
            onValueChange={(val) => {
              if (val) void selectSymbol(val);
            }}
          >
            <SelectTrigger aria-label="Target pair" size="sm" className="w-full font-mono text-xs">
              <SelectValue>{activeSymbol}</SelectValue>
            </SelectTrigger>
            <SelectContent align="start">
              {symbolList.map((sym) => (
                <SelectItem key={sym} value={sym} className="font-mono text-xs">
                  {sym}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <div className="space-y-1">
          <Label className="text-[11px] font-medium text-muted-foreground">Timeframe</Label>
          <Select
            value={activeInterval}
            onValueChange={(val) => {
              if (val) void selectInterval(val as Timeframe);
            }}
          >
            <SelectTrigger aria-label="Candle timeframe" size="sm" className="w-full font-mono text-xs">
              <SelectValue>{activeInterval}</SelectValue>
            </SelectTrigger>
            <SelectContent align="start">
              {SUPPORTED_TIMEFRAMES.map((tf) => (
                <SelectItem key={tf} value={tf} className="font-mono text-xs">
                  {tf}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>

      {/* Cycle & Capital */}
      <div className="grid grid-cols-2 gap-2">
        <div className="space-y-1">
          <Label className="text-[11px] font-medium text-muted-foreground">Decision Cycle</Label>
          <Select
            value={decisionIntervalSec}
            onValueChange={(val) => {
              if (val) handleIntervalChange(val);
            }}
          >
            <SelectTrigger aria-label="Decision interval" size="sm" className="w-full text-xs">
              <SelectValue>{selectedIntervalLabel}</SelectValue>
            </SelectTrigger>
            <SelectContent align="start">
              {INTERVAL_OPTIONS.map((opt) => (
                <SelectItem key={opt.value} value={opt.value} className="text-xs">
                  {opt.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <div className="space-y-1">
          <Label htmlFor="initial-capital-input" className="text-[11px] font-medium text-muted-foreground">
            Start Capital ($)
          </Label>
          <Input
            id="initial-capital-input"
            type="number"
            min={100}
            step={500}
            value={initialCapital}
            onChange={(e) => onInitialCapitalChange(e.target.value)}
            className="h-7 font-mono text-xs tabular-nums"
          />
        </div>
      </div>

      {/* Thinking Mode */}
      <div className="flex items-center justify-between rounded-xl border border-border/80 bg-surface px-3 py-2.5">
        <div className="flex items-center gap-2">
          <Brain className="size-3.5 text-info" />
          <div className="leading-tight">
            <Label htmlFor="thinking-mode-switch" className="cursor-pointer text-xs font-medium text-foreground">
              Thinking Mode
            </Label>
            <span className="block text-[10px] text-muted-foreground">
              &lt;think&gt; trace (32 tok budget)
            </span>
          </div>
        </div>
        <Switch
          id="thinking-mode-switch"
          checked={thinkingEnabled}
          onCheckedChange={handleThinkingChange}
          aria-label="Toggle Thinking Mode"
        />
      </div>

      {/* Risk Control + Base UI Sliders */}
      <div className="rounded-xl border border-border/80 bg-surface p-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            {riskControlEnabled ? (
              <Shield className={cn("size-3.5", RISK_TONE_TEXT[activeTier.tone])} />
            ) : (
              <Flame className="size-3.5 text-info" />
            )}
            <div className="leading-tight">
              <Label htmlFor="risk-control-switch" className="cursor-pointer text-xs font-medium text-foreground">
                Risk Control
              </Label>
              <span className="block text-[10px] text-muted-foreground">
                {riskControlEnabled ? "User Slider · Auto TP/SL" : "OFF · AI Decides All"}
              </span>
            </div>
          </div>
          <Switch
            id="risk-control-switch"
            checked={riskControlEnabled}
            onCheckedChange={handleRiskToggle}
            aria-label="Toggle Risk Control"
          />
        </div>

        {riskControlEnabled ? (
          <div className="mt-3 space-y-3 border-t border-border pt-3">
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="text-[11px] font-medium text-muted-foreground">Risk Profile</span>
                <span
                  className={cn(
                    "rounded-full border px-2 py-0.5 font-mono text-[10px] font-medium",
                    RISK_TONE_BADGE[activeTier.tone],
                  )}
                >
                  {activeTier.label} · {leverage}x
                </span>
              </div>

              <Slider
                aria-label="Risk profile"
                min={0}
                max={RISK_TIERS.length - 1}
                step={1}
                value={[activeTier.step]}
                onValueChange={(val) => {
                  const next = Array.isArray(val) ? val[0] : val;
                  if (typeof next === "number") handleTierSelect(next, false);
                }}
                onValueCommitted={(val) => {
                  const next = Array.isArray(val) ? val[0] : val;
                  if (typeof next === "number") handleTierSelect(next, true);
                }}
              />

              <div className="grid grid-cols-5 gap-1 text-center">
                {RISK_TIERS.map((tier) => {
                  const selected = tier.profile === activeTier.profile;
                  return (
                    <button
                      key={tier.profile}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => handleTierSelect(tier.step)}
                      className={cn(
                        "cursor-pointer rounded-md py-1 text-[10px] font-medium transition-colors",
                        selected
                          ? "bg-background text-foreground shadow-xs ring-1 ring-border"
                          : "text-muted-foreground hover:text-foreground",
                      )}
                    >
                      {tier.shortLabel}
                      <span className="block font-mono text-[9px] text-muted-foreground">
                        {tier.leverage}x
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-muted-foreground">Fine Leverage (5x–100x)</span>
                <span className="font-mono font-semibold text-foreground tabular-nums">
                  {leverage}x
                </span>
              </div>
              <Slider
                aria-label="Fine leverage"
                min={5}
                max={100}
                step={1}
                value={[leverage]}
                onValueChange={(val) => {
                  const next = Array.isArray(val) ? val[0] : val;
                  if (typeof next === "number") handleCustomLeverageChange(next, false);
                }}
                onValueCommitted={(val) => {
                  const next = Array.isArray(val) ? val[0] : val;
                  if (typeof next === "number") handleCustomLeverageChange(next, true);
                }}
              />
            </div>

            <div className="grid grid-cols-3 gap-1.5 rounded-md border border-border bg-card px-2.5 py-2 font-mono text-[10px] tabular-nums">
              <div>
                <span className="block font-sans text-[9px] text-muted-foreground">Max Margin</span>
                <span className="font-medium text-foreground">
                  {Math.round(activeTier.maxMarginPct * 100)}%
                </span>
              </div>
              <div>
                <span className="block font-sans text-[9px] text-muted-foreground">Auto TP</span>
                <span className="font-medium text-positive">
                  +{effectiveTpPct.toFixed(2)}%{" "}
                  <span className="text-positive/75">(+{estTpRoe.toFixed(0)}%)</span>
                </span>
              </div>
              <div>
                <span className="block font-sans text-[9px] text-muted-foreground">Auto SL</span>
                <span className="font-medium text-negative">
                  -{effectiveSlPct.toFixed(2)}%{" "}
                  <span className="text-negative/75">(-{estSlRoe.toFixed(0)}%)</span>
                </span>
              </div>
            </div>
          </div>
        ) : (
          <div className="mt-2.5 rounded-md border border-info/25 bg-info/10 px-2.5 py-2 text-[11px] leading-snug text-info">
            AI Autonomous Risk active: model chooses direction, margin size, leverage (5x–100x), and
            exits. Tick-level liquidation remains enforced.
          </div>
        )}
      </div>

      {/* Primary Lifecycle Actions */}
      <div className="grid grid-cols-2 gap-1.5 pt-1">
        <Button
          variant="default"
          size="sm"
          disabled={agentBusy || isRunning}
          onClick={() => void startAgent(buildPayload())}
        >
          <Play className="size-3.5" />
          {isPaused ? "Resume" : "Start Run"}
        </Button>
        <Button
          variant="secondary"
          size="sm"
          disabled={agentBusy || !isRunning}
          onClick={() => void pauseAgent()}
        >
          <Pause className="size-3.5" />
          Pause
        </Button>
        <Button
          variant="outline"
          size="sm"
          disabled={agentBusy || runStatus === "IDLE" || runStatus === "STOPPED"}
          onClick={() => void stopAgent()}
        >
          <Square className="size-3.5" />
          Stop
        </Button>
        <Button
          variant="outline"
          size="sm"
          disabled={agentBusy}
          onClick={() => void resetAgent(buildPayload())}
        >
          <RotateCcw className="size-3.5" />
          Reset
        </Button>
      </div>
    </div>
  );
});

const ManualOrderSection = memo(function ManualOrderSection({
  initialCapital,
  defaultLeverage,
  defaultTpPct,
  defaultSlPct,
}: {
  initialCapital: string;
  defaultLeverage: number;
  defaultTpPct: number | null;
  defaultSlPct: number | null;
}) {
  const activeSymbol = useTradingStore((s) => s.activeSymbol);
  const market = useTradingStore((s) => s.markets[s.activeSymbol]);
  const portfolio = useTradingStore((s) => s.portfolio);
  const submittingOrder = useTradingStore((s) => s.submittingOrder);
  const closingSymbol = useTradingStore((s) => s.closingSymbol);
  const lastOrderFeedback = useTradingStore((s) => s.lastOrderFeedback);
  const placeManualOrder = useTradingStore((s) => s.placeManualOrder);
  const closePosition = useTradingStore((s) => s.closePosition);

  const [positionSide, setPositionSide] = useState<"LONG" | "SHORT">("LONG");
  const [orderType, setOrderType] = useState<"MARKET" | "LIMIT">("MARKET");
  const [limitPriceInput, setLimitPriceInput] = useState<string>("");
  const [sizePct, setSizePct] = useState<number>(0.25);
  const [customLeverage, setCustomLeverage] = useState<number | null>(null);
  const [tpInput, setTpInput] = useState<string | null>(null);
  const [slInput, setSlInput] = useState<string | null>(null);

  const leverage = customLeverage ?? defaultLeverage;
  const tpStr = tpInput ?? (defaultTpPct !== null ? String(defaultTpPct) : "");
  const slStr = slInput ?? (defaultSlPct !== null ? String(defaultSlPct) : "");

  const baseAsset = activeSymbol.replace(/USDT$/, "");
  const availableCash =
    portfolio?.available_cash_usdt ??
    portfolio?.cash_usdt ??
    Number(initialCapital || 10000);
  const reservedCash = portfolio?.reserved_cash_usdt ?? 0;
  const activePos = portfolio?.positions.find((p) => p.symbol === activeSymbol);

  const parsedLimitPrice = Number(limitPriceInput);
  const effectivePrice =
    orderType === "LIMIT" && Number.isFinite(parsedLimitPrice) && parsedLimitPrice > 0
      ? parsedLimitPrice
      : positionSide === "LONG"
        ? (market?.ask ?? market?.price ?? 0)
        : (market?.bid ?? market?.price ?? 0);

  const estMarginCost = availableCash * sizePct;
  const takerFee = orderType === "LIMIT" ? 0.0002 : 0.0004;
  const estEffectiveMargin = estMarginCost / (1 + leverage * takerFee);
  const estNotional = estEffectiveMargin * leverage;
  const estOrderQty = effectivePrice > 0 ? estNotional / effectivePrice : 0;
  const estLiqPrice =
    effectivePrice > 0
      ? positionSide === "LONG"
        ? effectivePrice * (1 - 1 / leverage + MMR)
        : effectivePrice * (1 + 1 / leverage - MMR)
      : 0;

  const applyLimitOffset = (offsetPct: number) => {
    const ref =
      positionSide === "LONG"
        ? (market?.bid ?? market?.price ?? 0)
        : (market?.ask ?? market?.price ?? 0);
    if (ref <= 0) return;
    const target = ref * (1 + offsetPct);
    const decimals = ref >= 100 ? 2 : 4;
    setLimitPriceInput(target.toFixed(decimals));
  };

  const handleSelectOrderType = (nextType: "MARKET" | "LIMIT") => {
    setOrderType(nextType);
    if (nextType === "LIMIT" && (!limitPriceInput || Number(limitPriceInput) <= 0)) {
      const ref =
        positionSide === "LONG"
          ? (market?.bid ?? market?.price ?? 0)
          : (market?.ask ?? market?.price ?? 0);
      if (ref > 0) {
        const offset = positionSide === "LONG" ? -0.003 : 0.003;
        const decimals = ref >= 100 ? 2 : 4;
        setLimitPriceInput((ref * (1 + offset)).toFixed(decimals));
      }
    }
  };

  const handleSubmitOrder = async () => {
    const parsedTp = Number(tpStr);
    const parsedSl = Number(slStr);
    const tpPricePct = Number.isFinite(parsedTp) && parsedTp > 0 ? parsedTp : undefined;
    const slPricePct = Number.isFinite(parsedSl) && parsedSl > 0 ? parsedSl : undefined;
    const orderSide = positionSide === "LONG" ? "BUY" : "SELL";

    if (orderType === "LIMIT") {
      if (!Number.isFinite(parsedLimitPrice) || parsedLimitPrice <= 0) return;
      await placeManualOrder({
        symbol: activeSymbol,
        side: orderSide,
        position_side: positionSide as PositionSide,
        leverage,
        order_type: "LIMIT",
        limit_price: parsedLimitPrice,
        size_pct: sizePct,
        tp_price_pct: tpPricePct,
        sl_price_pct: slPricePct,
      });
      return;
    }

    await placeManualOrder({
      symbol: activeSymbol,
      side: orderSide,
      position_side: positionSide as PositionSide,
      leverage,
      order_type: "MARKET",
      size_pct: sizePct,
      tp_price_pct: tpPricePct,
      sl_price_pct: slPricePct,
    });
  };

  const hasOppositeOpen = Boolean(
    activePos && activePos.qty > 0 && activePos.side !== positionSide,
  );

  return (
    <div className="flex flex-col gap-3 p-3">
      <div className="flex items-center justify-between text-[11px] text-muted-foreground">
        <span className="font-medium text-foreground">{activeSymbol} Perpetual</span>
        <span className="font-mono text-[10px]">
          {orderType === "LIMIT" ? "Limit · 0.02% maker" : "Isolated · 0.04% taker"}
        </span>
      </div>

      {/* Order Type Toggle: Market vs Limit */}
      <div
        role="group"
        aria-label="Order type"
        className="grid grid-cols-2 gap-1 rounded-md bg-muted p-0.5"
      >
        <button
          type="button"
          aria-pressed={orderType === "MARKET"}
          onClick={() => handleSelectOrderType("MARKET")}
          className={cn(
            "cursor-pointer rounded py-1 text-xs font-medium transition-colors",
            orderType === "MARKET"
              ? "bg-background text-foreground shadow-xs"
              : "text-muted-foreground hover:text-foreground",
          )}
        >
          Market
        </button>
        <button
          type="button"
          aria-pressed={orderType === "LIMIT"}
          onClick={() => handleSelectOrderType("LIMIT")}
          className={cn(
            "cursor-pointer rounded py-1 text-xs font-medium transition-colors",
            orderType === "LIMIT"
              ? "bg-background text-foreground shadow-xs"
              : "text-muted-foreground hover:text-foreground",
          )}
        >
          Limit
        </button>
      </div>

      {/* Open Long vs Open Short */}
      <div
        role="group"
        aria-label="Position side"
        className="grid grid-cols-2 gap-1 rounded-lg bg-muted p-0.5"
      >
        <button
          type="button"
          aria-pressed={positionSide === "LONG"}
          onClick={() => setPositionSide("LONG")}
          className={cn(
            "cursor-pointer rounded-md py-1.5 text-xs font-semibold transition-colors",
            positionSide === "LONG"
              ? "bg-positive text-positive-foreground shadow-xs"
              : "text-muted-foreground hover:text-foreground",
          )}
        >
          Open Long
        </button>
        <button
          type="button"
          aria-pressed={positionSide === "SHORT"}
          onClick={() => setPositionSide("SHORT")}
          className={cn(
            "cursor-pointer rounded-md py-1.5 text-xs font-semibold transition-colors",
            positionSide === "SHORT"
              ? "bg-negative text-negative-foreground shadow-xs"
              : "text-muted-foreground hover:text-foreground",
          )}
        >
          Open Short
        </button>
      </div>

      {/* Leverage Selector */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-[11px]">
          <span className="text-muted-foreground">Order Leverage</span>
          <span className="font-mono font-semibold text-foreground tabular-nums">{leverage}x</span>
        </div>
        <div className="grid grid-cols-5 gap-1">
          {LEVERAGE_CHIPS.map((lev) => (
            <Button
              key={lev}
              variant={leverage === lev ? "secondary" : "outline"}
              size="xs"
              onClick={() => setCustomLeverage(lev)}
              className="font-mono text-[11px] tabular-nums"
            >
              {lev}x
            </Button>
          ))}
        </div>
      </div>

      {orderType === "LIMIT" ? (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <Label htmlFor="limit-price-input" className="text-[11px] text-muted-foreground">
              Limit Price (USDT)
            </Label>
            <div className="flex items-center gap-1">
              {([-0.01, -0.002, 0.002, 0.01] as const).map((off) => (
                <button
                  key={off}
                  type="button"
                  onClick={() => applyLimitOffset(off)}
                  className="cursor-pointer rounded border border-border bg-surface px-1 py-0.5 font-mono text-[9px] text-muted-foreground transition-colors hover:border-foreground/40 hover:text-foreground"
                >
                  {off > 0 ? `+${(off * 100).toFixed(1)}%` : `${(off * 100).toFixed(1)}%`}
                </button>
              ))}
            </div>
          </div>
          <Input
            id="limit-price-input"
            type="number"
            min={0}
            step="any"
            value={limitPriceInput}
            onChange={(e) => setLimitPriceInput(e.target.value)}
            placeholder={market ? formatPrice(market.price) : "0.00"}
            className="h-8 font-mono text-xs tabular-nums"
          />
        </div>
      ) : null}

      {/* TP / SL % inputs */}
      <div className="grid grid-cols-2 gap-2">
        <div className="space-y-1">
          <Label htmlFor="manual-tp-input" className="text-[11px] text-muted-foreground">
            TP Price %
          </Label>
          <Input
            id="manual-tp-input"
            type="number"
            min={0}
            step={0.05}
            value={tpStr}
            onChange={(e) => setTpInput(e.target.value)}
            placeholder="None"
            className="h-7 font-mono text-xs tabular-nums"
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="manual-sl-input" className="text-[11px] text-muted-foreground">
            SL Price %
          </Label>
          <Input
            id="manual-sl-input"
            type="number"
            min={0}
            step={0.05}
            value={slStr}
            onChange={(e) => setSlInput(e.target.value)}
            placeholder="None"
            className="h-7 font-mono text-xs tabular-nums"
          />
        </div>
      </div>

      {/* Margin & Size Presets */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-[11px]">
          <span className="text-muted-foreground">
            Avail Margin{reservedCash > 0 ? " (Free)" : ""}
          </span>
          <span className="font-mono font-medium text-foreground tabular-nums">
            {formatCurrency(availableCash)} USDT
          </span>
        </div>

        <div className="grid grid-cols-4 gap-1">
          {SIZE_PRESETS.map((pct) => (
            <Button
              key={pct}
              variant={sizePct === pct ? "secondary" : "outline"}
              size="xs"
              onClick={() => setSizePct(pct)}
              className="font-mono text-[11px] tabular-nums"
            >
              {Math.round(pct * 100)}%
            </Button>
          ))}
        </div>
      </div>

      {/* Order Summary */}
      <div className="space-y-1.5 rounded-xl border border-border/80 bg-surface p-2.5 font-mono text-[11px] tabular-nums">
        <div className="flex justify-between">
          <span className="font-sans text-muted-foreground">Margin Cost</span>
          <span className="text-foreground">{formatCurrency(estMarginCost)}</span>
        </div>
        <div className="flex justify-between">
          <span className="font-sans text-muted-foreground">Notional ({leverage}x)</span>
          <span className="text-foreground">{formatCurrency(estNotional)}</span>
        </div>
        <div className="flex justify-between">
          <span className="font-sans text-muted-foreground">Est. Qty</span>
          <span className="text-foreground">
            {formatQty(estOrderQty)} {baseAsset}
          </span>
        </div>
        <div className="flex justify-between">
          <span className="font-sans text-muted-foreground">Est. Liq. Price</span>
          <span className="font-semibold text-warning">
            ${estLiqPrice > 0 ? formatPrice(estLiqPrice) : "--"}
          </span>
        </div>
      </div>

      {/* Execute CTA */}
      <Button
        variant={positionSide === "LONG" ? "positive" : "negative"}
        size="lg"
        className="w-full font-semibold"
        disabled={
          submittingOrder ||
          !market ||
          hasOppositeOpen ||
          (orderType === "LIMIT" && (!Number.isFinite(parsedLimitPrice) || parsedLimitPrice <= 0)) ||
          availableCash < 1
        }
        onClick={() => void handleSubmitOrder()}
      >
        {submittingOrder
          ? "Executing…"
          : hasOppositeOpen
            ? `Close ${activePos?.side} First`
            : orderType === "LIMIT"
              ? `Limit ${positionSide} ${leverage}x ${baseAsset}`
              : `${positionSide} ${leverage}x ${baseAsset} (${Math.round(sizePct * 100)}%)`}
      </Button>

      {activePos && activePos.qty > 0 ? (
        <Button
          variant="outline"
          size="sm"
          className="w-full"
          disabled={closingSymbol === activeSymbol}
          onClick={() => void closePosition(activeSymbol, 1.0)}
        >
          <X className="size-3.5" />
          {closingSymbol === activeSymbol
            ? `Closing ${activeSymbol}…`
            : `Close ${activePos.side} ${activePos.leverage}x ${baseAsset}`}
        </Button>
      ) : null}

      {lastOrderFeedback ? (
        <Alert
          variant={
            lastOrderFeedback.status === "FILLED" ||
            lastOrderFeedback.status === "OPEN" ||
            lastOrderFeedback.status === "CANCELLED"
              ? "default"
              : "destructive"
          }
          className={cn(
            "px-2.5 py-2",
            lastOrderFeedback.status === "FILLED" && "border-positive/30 bg-positive/10 text-positive",
            (lastOrderFeedback.status === "OPEN" || lastOrderFeedback.status === "CANCELLED") &&
              "border-warning/30 bg-warning/10 text-warning",
          )}
        >
          <AlertDescription className="font-mono text-[11px] text-current">
            {lastOrderFeedback.message}
          </AlertDescription>
        </Alert>
      ) : null}
    </div>
  );
});

export const AgentPanel = memo(function AgentPanel({
  onOpenModels,
}: {
  onOpenModels?: () => void;
}) {
  const serverRiskEnabled = useTradingStore(
    (s) => s.agentStatus?.run?.risk_control_enabled ?? true,
  );
  const serverRiskProfile = useTradingStore(
    (s) => s.agentStatus?.run?.risk_profile ?? "BALANCED",
  );
  const serverLeverage = useTradingStore((s) => s.agentStatus?.run?.leverage ?? null);
  const serverTier = getRiskTier(serverRiskProfile);

  const [initialCapital, setInitialCapital] = useState("10000");
  const [localRiskDefaults, setLocalRiskDefaults] = useState<{
    leverage: number;
    tpPct: number | null;
    slPct: number | null;
  } | null>(null);

  const derivedLeverage = localRiskDefaults?.leverage ?? serverLeverage ?? serverTier.leverage;
  const derivedTpPct =
    localRiskDefaults !== null
      ? localRiskDefaults.tpPct
      : serverRiskEnabled
        ? serverTier.tpPricePct
        : null;
  const derivedSlPct =
    localRiskDefaults !== null
      ? localRiskDefaults.slPct
      : serverRiskEnabled
        ? clampSafeSlPct(serverTier.slPricePct, derivedLeverage)
        : null;

  return (
    <aside
      aria-label="AI Perp Agent and Paper Order Panel"
      className="flex h-full flex-col bg-background lg:border-l lg:border-border/75"
    >
      <Tabs defaultValue="agent" className="flex h-full min-h-0 flex-col gap-0">
        <div className="border-b border-border/75 px-3 py-2">
          <TabsList className="grid w-full grid-cols-2">
            <TabsTrigger value="agent" className="text-xs">
              AI Agent
            </TabsTrigger>
            <TabsTrigger value="manual" className="text-xs">
              Manual
            </TabsTrigger>
          </TabsList>
        </div>

        <TabsContent value="agent" className="min-h-0 flex-1 overflow-y-auto cex-scroll">
          <AgentControlsSection
            initialCapital={initialCapital}
            onInitialCapitalChange={setInitialCapital}
            onRiskDefaultsChange={setLocalRiskDefaults}
            onOpenModels={onOpenModels}
          />
        </TabsContent>

        <TabsContent value="manual" className="min-h-0 flex-1 overflow-y-auto cex-scroll">
          <ManualOrderSection
            initialCapital={initialCapital}
            defaultLeverage={derivedLeverage}
            defaultTpPct={derivedTpPct}
            defaultSlPct={derivedSlPct}
          />
        </TabsContent>
      </Tabs>
    </aside>
  );
});
