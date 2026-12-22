"use client";

import { useCallback, useEffect, useId, useMemo, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Cpu,
  Layers,
  Loader2,
  RefreshCw,
  Sparkles,
  Terminal,
  X,
  XCircle,
} from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api";
import type {
  EvalReportMetrics,
  ModelVersionOut,
  RunOut,
  StrategyEvalMetrics,
  TrainingJobOut,
  TrainingMode,
} from "@/lib/types";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

interface ModelModalProps {
  open: boolean;
  onClose: () => void;
}

const TRAINING_PRESETS = [
  { value: "fast", label: "Fast Demo (12 steps · 60 eval bars)", maxSteps: 12, maxTrain: 96, evalBars: 60, evalStride: 3 },
  { value: "standard", label: "Standard (24 steps · 120 eval bars)", maxSteps: 24, maxTrain: 160, evalBars: 120, evalStride: 3 },
  { value: "deep", label: "Thorough (48 steps · 200 eval bars)", maxSteps: 48, maxTrain: 256, evalBars: 200, evalStride: 2 },
] as const;

const STAGES = [
  { key: "EXPORTING", label: "1. Export Sim Logs" },
  { key: "TRAINING", label: "2. Fine-Tune LoRA" },
  { key: "EVALUATING", label: "3. Backtest Gate" },
  { key: "REGISTERING", label: "4. Register" },
] as const;

function parseMetrics(metricsJson: string | null): EvalReportMetrics | null {
  if (!metricsJson) return null;
  try {
    const parsed = JSON.parse(metricsJson) as EvalReportMetrics;
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch {
    return null;
  }
}

function suggestNextVersion(models: ModelVersionOut[], mode: TrainingMode): string {
  const prefix = `qwen3-0.6b-perp-${mode}-v`;
  let maxNum = 1;
  for (const m of models) {
    const match = m.name.match(/-v(\d+)$/i);
    if (match) {
      const n = Number(match[1]);
      if (Number.isFinite(n) && n > maxNum) maxNum = n;
    }
  }
  return `${prefix}${maxNum + 1}`;
}

function fmtPct(value: number | undefined, signed = true): string {
  if (value === undefined || !Number.isFinite(value)) return "—";
  const prefix = signed && value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(2)}%`;
}

function fmtNum(value: number | undefined, digits = 2): string {
  if (value === undefined || !Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

function StrategyRow({
  name,
  metrics,
  highlight = false,
}: {
  name: string;
  metrics: StrategyEvalMetrics;
  highlight?: boolean;
}) {
  const retUp = metrics.total_return_pct > 0;
  const retDown = metrics.total_return_pct < 0;
  const deltaUp = metrics.buy_and_hold_delta_pct > 0;
  const deltaDown = metrics.buy_and_hold_delta_pct < 0;

  return (
    <TableRow className={cn("font-mono text-[11px] tabular-nums", highlight && "bg-accent/50")}>
      <TableCell className="px-3 py-2 font-sans text-xs font-medium text-foreground">
        {name}
      </TableCell>
      <TableCell
        className={cn(
          "px-3 py-2 text-right font-semibold",
          retUp ? "text-positive" : retDown ? "text-negative" : "text-foreground",
        )}
      >
        {fmtPct(metrics.total_return_pct)}
      </TableCell>
      <TableCell
        className={cn(
          "px-3 py-2 text-right",
          deltaUp ? "text-positive" : deltaDown ? "text-negative" : "text-muted-foreground",
        )}
      >
        {fmtPct(metrics.buy_and_hold_delta_pct)}
      </TableCell>
      <TableCell className="px-3 py-2 text-right text-muted-foreground">
        {fmtNum(metrics.sharpe_ratio)}
      </TableCell>
      <TableCell className="px-3 py-2 text-right text-negative">
        {fmtPct(metrics.max_drawdown_pct, false)}
      </TableCell>
      <TableCell className="px-3 py-2 text-right text-muted-foreground">
        {fmtPct(metrics.win_rate_pct, false)}
      </TableCell>
      <TableCell className="px-3 py-2 text-right text-muted-foreground">
        {metrics.trade_count}
      </TableCell>
      <TableCell className="px-3 py-2 text-right text-positive">
        {fmtPct(metrics.valid_json_rate_pct, false)}
      </TableCell>
    </TableRow>
  );
}

export function ModelModal({ open, onClose }: ModelModalProps) {
  const checkpointsCaptionId = useId();
  const baselinesCaptionId = useId();

  const models = useTradingStore((s) => s.models);
  const agentBusy = useTradingStore((s) => s.agentBusy);
  const activateModel = useTradingStore((s) => s.activateModel);
  const refreshModels = useTradingStore((s) => s.refreshModels);
  const refreshAgentStatus = useTradingStore((s) => s.refreshAgentStatus);

  const [activeTab, setActiveTab] = useState<string>("checkpoints");
  const [selectedInspectId, setSelectedInspectId] = useState<number | null>(null);
  const [runs, setRuns] = useState<RunOut[]>([]);
  const [loadingRuns, setLoadingRuns] = useState(false);

  const [selectedRunIds, setSelectedRunIds] = useState<number[]>([]);
  const [mode, setMode] = useState<TrainingMode>("sft");
  const [baseModelIdOverride, setBaseModelIdOverride] = useState<string | null>(null);
  const [versionNameOverride, setVersionNameOverride] = useState<string | null>(null);
  const [presetKey, setPresetKey] = useState<string>("fast");
  const [replayRatio, setReplayRatio] = useState<string>("0.40");
  const [activateOnComplete, setActivateOnComplete] = useState<boolean>(false);

  const effectiveBaseModel = useMemo(() => {
    if (baseModelIdOverride) {
      const match = models.find((m) => String(m.id) === baseModelIdOverride);
      if (match) return match;
    }
    return models.find((m) => m.is_active) ?? models[models.length - 1] ?? null;
  }, [baseModelIdOverride, models]);

  const effectiveBaseModelId = effectiveBaseModel ? String(effectiveBaseModel.id) : "";

  const effectiveVersionName = useMemo(() => {
    if (versionNameOverride !== null) return versionNameOverride;
    return suggestNextVersion(models, mode);
  }, [versionNameOverride, models, mode]);

  const [activeJob, setActiveJob] = useState<TrainingJobOut | null>(null);
  const [submittingJob, setSubmittingJob] = useState(false);
  const [retrainError, setRetrainError] = useState<string | null>(null);
  const [showLogs, setShowLogs] = useState(true);

  const fetchModalData = useCallback(async () => {
    const [runsRes, jobsRes] = await Promise.allSettled([
      api.getRuns(50),
      api.getTrainingJobs(),
      refreshModels(),
    ]);

    if (runsRes.status === "fulfilled") {
      setRuns(runsRes.value);
      setSelectedRunIds((prev) => {
        if (prev.length > 0) return prev;
        const withDecisions = runsRes.value
          .filter((r) => (r.decision_count ?? 0) > 0)
          .map((r) => r.id);
        return withDecisions.length > 0
          ? withDecisions
          : runsRes.value.slice(0, 3).map((r) => r.id);
      });
    }

    if (jobsRes.status === "fulfilled" && jobsRes.value.length > 0) {
      setActiveJob(jobsRes.value[0]);
    }
  }, [refreshModels]);

  const handleManualRefresh = async () => {
    setLoadingRuns(true);
    try {
      await fetchModalData();
    } finally {
      setLoadingRuns(false);
    }
  };

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    void (async () => {
      if (cancelled) return;
      await fetchModalData();
    })();
    return () => {
      cancelled = true;
    };
  }, [open, fetchModalData]);

  const activeJobId = activeJob?.job_id ?? null;
  const activeJobStatus = activeJob?.status ?? null;

  useEffect(() => {
    if (!open || !activeJobId) return;
    if (activeJobStatus !== "QUEUED" && activeJobStatus !== "RUNNING") return;

    const timer = setInterval(() => {
      void (async () => {
        try {
          const updated = await api.getTrainingJob(activeJobId);
          setActiveJob(updated);
          if (updated.status === "COMPLETED") {
            await Promise.all([refreshModels(), refreshAgentStatus()]);
            if (updated.model_version_id) {
              setSelectedInspectId(updated.model_version_id);
            }
          } else if (updated.status === "FAILED") {
            await refreshAgentStatus();
          }
        } catch {
          // Transient polling error; retry on next tick
        }
      })();
    }, 2000);

    return () => clearInterval(timer);
  }, [open, activeJobId, activeJobStatus, refreshModels, refreshAgentStatus]);

  const parsedModels = useMemo(
    () =>
      models.map((m) => ({
        model: m,
        metrics: parseMetrics(m.metrics_json),
      })),
    [models],
  );

  const inspectedEntry = useMemo(() => {
    if (selectedInspectId !== null) {
      const match = parsedModels.find((p) => p.model.id === selectedInspectId);
      if (match) return match;
    }
    return (
      parsedModels.find((p) => p.model.is_active && p.metrics) ??
      parsedModels.find((p) => p.metrics) ??
      parsedModels[0] ??
      null
    );
  }, [parsedModels, selectedInspectId]);

  const selectedPreset =
    TRAINING_PRESETS.find((p) => p.value === presetKey) ?? TRAINING_PRESETS[0];
  const isJobRunning = activeJob?.status === "QUEUED" || activeJob?.status === "RUNNING";

  const toggleRunSelection = (runId: number) => {
    setSelectedRunIds((prev) =>
      prev.includes(runId) ? prev.filter((id) => id !== runId) : [...prev, runId],
    );
  };

  const handleModeChange = (nextMode: TrainingMode) => {
    setMode(nextMode);
    setVersionNameOverride(null);
  };

  const handleStartRetrain = async () => {
    setRetrainError(null);
    const trimmedName = effectiveVersionName.trim();
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{1,95}$/.test(trimmedName)) {
      setRetrainError("Version name must be 2–96 alphanumeric, '.', '_', or '-' characters.");
      return;
    }

    const parsedReplay = Number(replayRatio);
    setSubmittingJob(true);
    try {
      const job = await api.triggerRetrain({
        version_name: trimmedName,
        mode,
        run_ids: selectedRunIds,
        base_model_version_id: effectiveBaseModelId ? Number(effectiveBaseModelId) : null,
        replay_ratio: Number.isFinite(parsedReplay)
          ? Math.max(0, Math.min(0.85, parsedReplay))
          : 0.4,
        max_steps: selectedPreset.maxSteps,
        max_train_samples: selectedPreset.maxTrain,
        eval_max_bars: selectedPreset.evalBars,
        eval_stride: selectedPreset.evalStride,
        activate_on_complete: activateOnComplete,
      });
      setActiveJob(job);
      setVersionNameOverride(null);
      await refreshAgentStatus();
    } catch (err) {
      setRetrainError(err instanceof Error ? err.message : "Failed to start retraining job");
    } finally {
      setSubmittingJob(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) onClose();
      }}
    >
      <DialogContent
        showCloseButton={false}
        className="flex max-h-[86vh] w-full max-w-5xl flex-col gap-0 overflow-hidden border border-border bg-card p-0 shadow-2xl sm:max-w-5xl"
      >
        {/* Header */}
        <DialogHeader className="flex flex-row items-center justify-between gap-3 border-b border-border bg-surface px-5 py-3.5 text-left">
          <div className="flex items-center gap-3">
            <div className="flex size-8 items-center justify-center rounded-lg border border-border bg-card text-foreground">
              <Layers className="size-4" />
            </div>
            <div>
              <DialogTitle className="text-sm font-semibold tracking-tight text-foreground">
                Model Checkpoints &amp; Self-Improvement Retraining
              </DialogTitle>
              <DialogDescription className="text-xs text-muted-foreground">
                Compare held-out backtest metrics, activate LoRA adapters, or retrain from simulation logs.
              </DialogDescription>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            {isJobRunning ? (
              <Badge variant="info" className="gap-1 font-mono text-[10px]">
                <Loader2 className="size-3 animate-spin" />
                {activeJob.stage} ({activeJob.progress_pct}%)
              </Badge>
            ) : null}
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="Refresh checkpoints and runs"
              onClick={() => void handleManualRefresh()}
            >
              <RefreshCw className={cn("size-3.5", loadingRuns && "animate-spin")} />
            </Button>
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="Close models dialog"
              onClick={onClose}
            >
              <X className="size-4" />
            </Button>
          </div>
        </DialogHeader>

        {/* Body Tabs */}
        <Tabs
          value={activeTab}
          onValueChange={(v) => setActiveTab(String(v))}
          className="flex min-h-0 flex-1 flex-col gap-0"
        >
          <div className="border-b border-border px-5">
            <TabsList variant="line" className="h-10">
              <TabsTrigger value="checkpoints" className="px-3 text-xs">
                Checkpoints &amp; Metrics ({models.length})
              </TabsTrigger>
              <TabsTrigger value="retrain" className="px-3 text-xs">
                Retrain from Sim History
              </TabsTrigger>
            </TabsList>
          </div>

          {/* TAB 1: CHECKPOINTS & BACKTEST METRICS */}
          <TabsContent
            value="checkpoints"
            className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-5 cex-scroll"
          >
            <div
              tabIndex={0}
              role="region"
              aria-labelledby={checkpointsCaptionId}
              className="overflow-x-auto rounded-lg border border-border bg-surface cex-scroll"
            >
              <Table noContainer className="text-xs">
                <caption id={checkpointsCaptionId} className="sr-only">
                  Registered trading model checkpoints and held-out backtest metrics
                </caption>
                <TableHeader className="bg-card">
                  <TableRow className="hover:bg-transparent">
                    <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Checkpoint</TableHead>
                    <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Return %</TableHead>
                    <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">vs B&amp;H</TableHead>
                    <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Sharpe</TableHead>
                    <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Max DD</TableHead>
                    <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Win Rate</TableHead>
                    <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Trades</TableHead>
                    <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Valid JSON</TableHead>
                    <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Action</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody className="font-mono text-[11px] tabular-nums">
                  {parsedModels.map(({ model, metrics }) => {
                    const summary = metrics?.summary;
                    const isSelected = inspectedEntry?.model.id === model.id;
                    const retUp = (summary?.total_return_pct ?? 0) > 0;
                    const retDown = (summary?.total_return_pct ?? 0) < 0;
                    const deltaUp = (summary?.buy_and_hold_delta_pct ?? 0) > 0;
                    const deltaDown = (summary?.buy_and_hold_delta_pct ?? 0) < 0;

                    return (
                      <TableRow
                        key={model.id}
                        onClick={() => setSelectedInspectId(model.id)}
                        className={cn("cursor-pointer", isSelected && "bg-accent/50")}
                      >
                        <TableCell className="px-3 py-2.5 text-left font-sans">
                          <div className="flex items-center gap-1.5">
                            <span className="text-xs font-semibold text-foreground">
                              {model.name}
                            </span>
                            <Badge
                              variant={
                                model.training_type === "dpo"
                                  ? "info"
                                  : model.training_type === "sft"
                                    ? "warning"
                                    : "secondary"
                              }
                              className="h-5 px-1.5 font-mono text-[10px]"
                            >
                              {model.training_type.toUpperCase()}
                            </Badge>
                            {model.is_active ? (
                              <Badge variant="positive" className="h-5 px-1.5 font-mono text-[10px]">
                                ACTIVE
                              </Badge>
                            ) : null}
                          </div>
                          <div className="mt-0.5 text-[10px] text-muted-foreground">
                            {model.base_model}
                            {metrics?.symbol
                              ? ` · Eval ${metrics.symbol} ${metrics.timeframe ?? ""}`
                              : " · Untrained zero-shot baseline"}
                          </div>
                        </TableCell>
                        <TableCell
                          className={cn(
                            "px-3 py-2.5 text-right font-semibold",
                            summary
                              ? retUp
                                ? "text-positive"
                                : retDown
                                  ? "text-negative"
                                  : "text-foreground"
                              : "text-muted-foreground",
                          )}
                        >
                          {fmtPct(summary?.total_return_pct)}
                        </TableCell>
                        <TableCell
                          className={cn(
                            "px-3 py-2.5 text-right",
                            summary
                              ? deltaUp
                                ? "text-positive"
                                : deltaDown
                                  ? "text-negative"
                                  : "text-muted-foreground"
                              : "text-muted-foreground",
                          )}
                        >
                          {fmtPct(summary?.buy_and_hold_delta_pct)}
                        </TableCell>
                        <TableCell className="px-3 py-2.5 text-right text-muted-foreground">
                          {fmtNum(summary?.sharpe_ratio)}
                        </TableCell>
                        <TableCell className="px-3 py-2.5 text-right text-negative">
                          {fmtPct(summary?.max_drawdown_pct, false)}
                        </TableCell>
                        <TableCell className="px-3 py-2.5 text-right text-muted-foreground">
                          {fmtPct(summary?.win_rate_pct, false)}
                        </TableCell>
                        <TableCell className="px-3 py-2.5 text-right text-muted-foreground">
                          {summary ? summary.trade_count : "—"}
                        </TableCell>
                        <TableCell className="px-3 py-2.5 text-right text-positive">
                          {fmtPct(summary?.valid_json_rate_pct, false)}
                        </TableCell>
                        <TableCell
                          className="px-3 py-2.5 text-right"
                          onClick={(e) => e.stopPropagation()}
                        >
                          {model.is_active ? (
                            <span className="inline-flex items-center gap-1 font-sans text-[11px] font-medium text-positive">
                              <Check className="size-3.5" />
                              In Use
                            </span>
                          ) : (
                            <Button
                              variant="outline"
                              size="xs"
                              disabled={agentBusy || isJobRunning}
                              onClick={() => void activateModel(model.id)}
                            >
                              Activate
                            </Button>
                          )}
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </div>

            {inspectedEntry?.metrics?.strategies ? (
              <div className="rounded-lg border border-border bg-surface p-3.5">
                <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 id={baselinesCaptionId} className="text-xs font-semibold text-foreground">
                      Held-Out Backtest Comparison — {inspectedEntry.model.name}
                    </h2>
                    <p className="text-[11px] text-muted-foreground">
                      {inspectedEntry.metrics.symbol} {inspectedEntry.metrics.timeframe} ·{" "}
                      {inspectedEntry.metrics.test_window?.num_bars ?? "—"} bars (stride{" "}
                      {inspectedEntry.metrics.test_window?.decision_stride ?? 1})
                      {inspectedEntry.metrics.retraining?.mode
                        ? ` · Retrained via ${inspectedEntry.metrics.retraining.mode.toUpperCase()} (${inspectedEntry.metrics.retraining.scored_decisions ?? 0} sim decisions)`
                        : ""}
                    </p>
                  </div>
                  {inspectedEntry.metrics.retraining?.peak_vram_mb ? (
                    <Badge variant="outline" className="font-mono text-[10px]">
                      Peak VRAM {inspectedEntry.metrics.retraining.peak_vram_mb.toFixed(0)} MB
                    </Badge>
                  ) : null}
                </div>

                <div
                  tabIndex={0}
                  role="region"
                  aria-labelledby={baselinesCaptionId}
                  className="overflow-x-auto cex-scroll"
                >
                  <Table noContainer className="text-xs">
                    <TableHeader>
                      <TableRow className="hover:bg-transparent">
                        <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Strategy</TableHead>
                        <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Return %</TableHead>
                        <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">vs B&amp;H</TableHead>
                        <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Sharpe</TableHead>
                        <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Max DD</TableHead>
                        <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Win Rate</TableHead>
                        <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Trades</TableHead>
                        <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Valid JSON</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {Object.entries(inspectedEntry.metrics.strategies).map(([key, strat]) => (
                        <StrategyRow
                          key={key}
                          name={
                            key === "buy_and_hold"
                              ? "Buy & Hold (Baseline)"
                              : key === "ema_9_21_crossover"
                                ? "EMA 9/21 Crossover (Baseline)"
                                : key === "lgbm_alpha_baseline"
                                  ? "LightGBM Alpha (Baseline)"
                                  : key === "base_model"
                                    ? "Base Qwen3-0.6B (Zero-Shot)"
                                    : key
                          }
                          metrics={strat}
                          highlight={key === inspectedEntry.model.name}
                        />
                      ))}
                    </TableBody>
                  </Table>
                </div>
              </div>
            ) : (
              <div className="rounded-lg border border-border bg-surface p-5 text-center text-xs text-muted-foreground">
                Select a fine-tuned checkpoint above to inspect its held-out backtest report against baselines.
              </div>
            )}
          </TabsContent>

          {/* TAB 2: RETRAIN FROM SIMULATION HISTORY */}
          <TabsContent
            value="retrain"
            className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-5 cex-scroll"
          >
            <Alert className="border-warning/30 bg-warning/10 text-foreground">
              <AlertTriangle className="size-4 text-warning" />
              <AlertDescription className="text-xs leading-relaxed text-foreground/90">
                <span className="font-semibold">GPU VRAM Isolation (ADR-06):</span> Starting
                retraining automatically pauses live inference and unloads CUDA weights so the
                isolated training subprocess has full GPU headroom. Leveraged perpetual and spot
                simulation logs are auto-detected and scored with replay mixing and held-out
                backtesting.
              </AlertDescription>
            </Alert>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {/* Left Column: Select Simulation Runs */}
              <div className="flex flex-col rounded-lg border border-border bg-surface p-3.5">
                <div className="mb-2.5 flex items-center justify-between">
                  <div>
                    <h2 className="text-xs font-semibold text-foreground">
                      1. Source Simulation Runs
                    </h2>
                    <p className="text-[11px] text-muted-foreground">
                      {selectedRunIds.length === 0
                        ? "All logged runs will be exported"
                        : `${selectedRunIds.length} run(s) selected`}
                    </p>
                  </div>
                  <div className="flex gap-1">
                    <Button
                      variant="ghost"
                      size="xs"
                      onClick={() => setSelectedRunIds(runs.map((r) => r.id))}
                    >
                      All
                    </Button>
                    <Button
                      variant="ghost"
                      size="xs"
                      onClick={() => setSelectedRunIds([])}
                    >
                      Clear
                    </Button>
                  </div>
                </div>

                <div className="max-h-56 space-y-1.5 overflow-y-auto pr-1 cex-scroll">
                  {runs.length === 0 ? (
                    <div className="py-6 text-center text-xs text-muted-foreground">
                      No simulation runs logged yet. Start a run first to accumulate decisions.
                    </div>
                  ) : (
                    runs.map((run) => {
                      const checked = selectedRunIds.includes(run.id);
                      return (
                        <label
                          key={run.id}
                          className={cn(
                            "flex cursor-pointer items-center justify-between rounded-md border px-2.5 py-2 text-xs transition-colors",
                            checked
                              ? "border-foreground/40 bg-accent/60"
                              : "border-border bg-card hover:bg-accent/30",
                          )}
                        >
                          <div className="flex items-center gap-2.5">
                            <Checkbox
                              checked={checked}
                              onCheckedChange={() => toggleRunSelection(run.id)}
                            />
                            <div>
                              <div className="flex items-center gap-1.5 font-mono font-medium text-foreground">
                                <span>Run #{run.id}</span>
                                <span className="text-muted-foreground">
                                  {run.symbol} {run.timeframe}
                                </span>
                              </div>
                              <div className="font-mono text-[10px] text-muted-foreground">
                                {run.decision_count ?? 0} decisions · {run.trade_count ?? 0} trades
                              </div>
                            </div>
                          </div>
                          <Badge
                            variant={
                              run.status === "RUNNING"
                                ? "positive"
                                : run.status === "PAUSED"
                                  ? "warning"
                                  : "secondary"
                            }
                            className="h-5 px-1.5 font-mono text-[10px]"
                          >
                            {run.status}
                          </Badge>
                        </label>
                      );
                    })
                  )}
                </div>
              </div>

              {/* Right Column: Retraining Settings */}
              <div className="flex flex-col gap-3 rounded-lg border border-border bg-surface p-3.5">
                <h2 className="text-xs font-semibold text-foreground">
                  2. Training Mode &amp; Checkpoint
                </h2>

                <div className="space-y-1.5">
                  <Label className="text-[11px] text-muted-foreground">Retraining Algorithm</Label>
                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      disabled={isJobRunning}
                      onClick={() => handleModeChange("sft")}
                      className={cn(
                        "cursor-pointer rounded-md border px-2.5 py-2 text-left transition-colors",
                        mode === "sft"
                          ? "border-foreground/50 bg-card text-foreground shadow-xs"
                          : "border-border bg-card/40 text-muted-foreground hover:text-foreground",
                      )}
                    >
                      <div className="text-xs font-semibold">Filtered SFT</div>
                      <div className="text-[10px] text-muted-foreground">
                        Top sim decisions + replay mix
                      </div>
                    </button>
                    <button
                      type="button"
                      disabled={isJobRunning}
                      onClick={() => handleModeChange("dpo")}
                      className={cn(
                        "cursor-pointer rounded-md border px-2.5 py-2 text-left transition-colors",
                        mode === "dpo"
                          ? "border-foreground/50 bg-card text-foreground shadow-xs"
                          : "border-border bg-card/40 text-muted-foreground hover:text-foreground",
                      )}
                    >
                      <div className="text-xs font-semibold">LoRA DPO</div>
                      <div className="text-[10px] text-muted-foreground">
                        Chosen vs losing preference pairs
                      </div>
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <div className="space-y-1">
                    <Label htmlFor="retrain-version-name" className="text-[11px] text-muted-foreground">
                      New Version Name
                    </Label>
                    <Input
                      id="retrain-version-name"
                      value={effectiveVersionName}
                      onChange={(e) => setVersionNameOverride(e.target.value)}
                      disabled={isJobRunning}
                      placeholder="qwen3-0.6b-perp-sft-v3"
                      className="h-8 font-mono text-xs"
                    />
                  </div>
                  <div className="space-y-1">
                    <Label className="text-[11px] text-muted-foreground">Starting Checkpoint</Label>
                    <Select
                      value={effectiveBaseModelId}
                      onValueChange={(val) => {
                        if (val) setBaseModelIdOverride(val);
                      }}
                      disabled={isJobRunning || models.length === 0}
                    >
                      <SelectTrigger aria-label="Starting checkpoint" className="w-full text-xs">
                        <SelectValue placeholder="Select checkpoint">
                          {effectiveBaseModel?.name ?? "Select checkpoint"}
                        </SelectValue>
                      </SelectTrigger>
                      <SelectContent align="start">
                        {models.map((m) => (
                          <SelectItem key={m.id} value={String(m.id)} className="text-xs">
                            {m.name}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <div className="space-y-1">
                    <Label className="text-[11px] text-muted-foreground">Compute Budget</Label>
                    <Select
                      value={presetKey}
                      onValueChange={(val) => {
                        if (val) setPresetKey(val);
                      }}
                      disabled={isJobRunning}
                    >
                      <SelectTrigger aria-label="Training compute preset" className="w-full text-xs">
                        <SelectValue>{selectedPreset.label}</SelectValue>
                      </SelectTrigger>
                      <SelectContent align="start">
                        {TRAINING_PRESETS.map((p) => (
                          <SelectItem key={p.value} value={p.value} className="text-xs">
                            {p.label}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-1">
                    <Label htmlFor="retrain-replay-ratio" className="text-[11px] text-muted-foreground">
                      Replay Mix Ratio (0–0.85)
                    </Label>
                    <Input
                      id="retrain-replay-ratio"
                      type="number"
                      min={0}
                      max={0.85}
                      step={0.05}
                      value={replayRatio}
                      onChange={(e) => setReplayRatio(e.target.value)}
                      disabled={isJobRunning || mode === "dpo"}
                      className="h-8 font-mono text-xs tabular-nums"
                    />
                  </div>
                </div>

                <label className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
                  <Checkbox
                    checked={activateOnComplete}
                    onCheckedChange={(checked) => setActivateOnComplete(Boolean(checked))}
                    disabled={isJobRunning}
                  />
                  <span>Automatically activate new checkpoint after backtest gate completes</span>
                </label>

                {retrainError ? (
                  <Alert variant="destructive" className="px-2.5 py-2">
                    <AlertDescription className="font-mono text-[11px]">{retrainError}</AlertDescription>
                  </Alert>
                ) : null}

                <Button
                  variant="default"
                  size="lg"
                  className="mt-auto w-full"
                  disabled={isJobRunning || submittingJob}
                  onClick={() => void handleStartRetrain()}
                >
                  {isJobRunning || submittingJob ? (
                    <>
                      <Loader2 className="size-4 animate-spin" />
                      Retraining in Progress…
                    </>
                  ) : (
                    <>
                      <Sparkles className="size-4" />
                      Start {mode.toUpperCase()} Retraining ({effectiveVersionName})
                    </>
                  )}
                </Button>
              </div>
            </div>

            {/* Live Job Status & Log Tail */}
            {activeJob ? (
              <div className="rounded-lg border border-border bg-surface p-3.5">
                <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    {activeJob.status === "COMPLETED" ? (
                      <CheckCircle2 className="size-4 text-positive" />
                    ) : activeJob.status === "FAILED" ? (
                      <XCircle className="size-4 text-negative" />
                    ) : (
                      <Cpu className="size-4 animate-pulse text-info" />
                    )}
                    <span className="font-mono text-xs font-semibold text-foreground">
                      {activeJob.version_name}
                    </span>
                    <Badge
                      variant={
                        activeJob.status === "COMPLETED"
                          ? "positive"
                          : activeJob.status === "FAILED"
                            ? "negative"
                            : "info"
                      }
                      className="h-5 px-1.5 font-mono text-[10px]"
                    >
                      {activeJob.status} · {activeJob.stage}
                    </Badge>
                    <span className="font-mono text-[10px] text-muted-foreground">
                      {activeJob.job_id}
                    </span>
                  </div>

                  <div className="flex items-center gap-2">
                    {activeJob.status === "COMPLETED" ? (
                      <Button
                        variant="positive"
                        size="xs"
                        onClick={() => {
                          if (activeJob.model_version_id) {
                            setSelectedInspectId(activeJob.model_version_id);
                          }
                          setActiveTab("checkpoints");
                        }}
                      >
                        View Backtest Metrics
                      </Button>
                    ) : null}
                    <Button
                      variant="ghost"
                      size="xs"
                      onClick={() => setShowLogs((prev) => !prev)}
                    >
                      <Terminal className="size-3" />
                      {showLogs ? "Hide Logs" : "Show Logs"}
                    </Button>
                  </div>
                </div>

                <div className="mb-2.5 h-1.5 w-full overflow-hidden rounded-full bg-muted">
                  <div
                    className={cn(
                      "h-full transition-all duration-300",
                      activeJob.status === "FAILED"
                        ? "bg-negative"
                        : activeJob.status === "COMPLETED"
                          ? "bg-positive"
                          : "bg-foreground",
                    )}
                    style={{ width: `${Math.max(4, activeJob.progress_pct)}%` }}
                  />
                </div>

                <div className="mb-2.5 grid grid-cols-2 gap-1.5 sm:grid-cols-4">
                  {STAGES.map((st, idx) => {
                    const thresholds = [15, 45, 78, 94];
                    const done =
                      activeJob.status === "COMPLETED" ||
                      activeJob.progress_pct > thresholds[idx];
                    const current =
                      activeJob.status === "RUNNING" && activeJob.stage === st.key;
                    return (
                      <div
                        key={st.key}
                        className={cn(
                          "rounded-md border px-2.5 py-1 text-[10px] font-medium",
                          done
                            ? "border-positive/35 bg-positive/10 text-positive"
                            : current
                              ? "border-info/40 bg-info/10 text-info"
                              : "border-border text-muted-foreground",
                        )}
                      >
                        {st.label}
                      </div>
                    );
                  })}
                </div>

                {activeJob.error ? (
                  <Alert variant="destructive" className="mb-2.5 px-2.5 py-2">
                    <AlertDescription className="font-mono text-[11px]">
                      {activeJob.error}
                    </AlertDescription>
                  </Alert>
                ) : null}

                {showLogs && activeJob.logs.length > 0 ? (
                  <pre className="max-h-40 overflow-auto rounded-md border border-border bg-background p-2.5 font-mono text-[10px] leading-relaxed text-muted-foreground cex-scroll">
                    {activeJob.logs.slice(-40).join("\n")}
                  </pre>
                ) : null}
              </div>
            ) : null}
          </TabsContent>
        </Tabs>
      </DialogContent>
    </Dialog>
  );
}
