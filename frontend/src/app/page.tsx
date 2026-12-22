"use client";

import { useEffect, useState } from "react";
import { AlertTriangle, X } from "lucide-react";
import { ActivityTabs } from "@/components/ActivityTabs";
import { AgentPanel } from "@/components/AgentPanel";
import { AgentStreamPanel } from "@/components/AgentStreamPanel";
import { ModelModal } from "@/components/ModelModal";
import { OrderBook } from "@/components/OrderBook";
import { PnlHeader } from "@/components/PnlHeader";
import { PriceChart } from "@/components/PriceChart";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { useTradingStore } from "@/store/tradingStore";

export default function TradingWorkstationPage() {
  const initialize = useTradingStore((s) => s.initialize);
  const disconnectWS = useTradingStore((s) => s.disconnectWS);
  const errorBanner = useTradingStore((s) => s.errorBanner);
  const clearError = useTradingStore((s) => s.clearError);

  const [modelModalOpen, setModelModalOpen] = useState(false);

  useEffect(() => {
    void initialize();
    return () => {
      disconnectWS();
    };
  }, [initialize, disconnectWS]);

  return (
    <div className="flex min-h-screen flex-col bg-sidebar text-sidebar-foreground lg:h-screen lg:overflow-hidden">
      <PnlHeader onOpenModels={() => setModelModalOpen(true)} />

      {errorBanner ? (
        <div className="px-2.5 pb-2">
          <Alert
            variant="destructive"
            className="flex items-center justify-between gap-2 rounded-xl border border-destructive/30 bg-destructive/10 px-3 py-1.5 text-xs"
          >
            <div className="flex items-center gap-2">
              <AlertTriangle className="size-3.5 shrink-0" />
              <AlertDescription className="text-xs text-destructive">
                {errorBanner}
              </AlertDescription>
            </div>
            <Button
              variant="ghost"
              size="icon-xs"
              onClick={clearError}
              aria-label="Dismiss error"
              className="text-destructive hover:bg-destructive/15 hover:text-destructive"
            >
              <X className="size-3.5" />
            </Button>
          </Alert>
        </div>
      ) : null}

      {/* Exact 4-Zone Layout with Two-Surface Inset Depth:
          Left Sidebar on recessed under-surface; Main Trading Sheet elevated & rounded on top */}
      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[276px_minmax(0,1fr)] xl:grid-cols-[296px_minmax(0,1fr)]">
        {/* Zone 1: Recessed Left Sidebar — Real-Time AI Agent Activity & Thinking Stream */}
        <div className="min-h-[260px] max-h-[380px] border-b border-sidebar-border lg:min-h-0 lg:max-h-none lg:border-b-0">
          <AgentStreamPanel />
        </div>

        {/* Zones 2–4: Elevated Floating Main Surface on Top of the Recessed Shell */}
        <div className="flex min-h-0 flex-1 p-2 lg:pb-2.5 lg:pl-1 lg:pr-2.5 lg:pt-0">
          <div className="grid min-h-0 flex-1 grid-cols-1 overflow-hidden rounded-2xl border border-border bg-background text-foreground lg:grid-cols-[minmax(0,1fr)_265px_276px] xl:grid-cols-[minmax(0,1fr)_275px_284px]">
            {/* Zone 2: Candlestick Chart (with Market Selector) + Activity Tabs */}
            <div className="flex min-h-0 flex-col border-b border-border/75 lg:border-b-0">
              <div className="min-h-[360px] flex-[1.55] lg:min-h-0">
                <PriceChart />
              </div>
              <div className="min-h-[220px] flex-1 lg:min-h-0">
                <ActivityTabs />
              </div>
            </div>

            {/* Zone 3: Virtualized Live L2 Order Book */}
            <div className="min-h-[300px] max-h-[420px] border-b border-border/75 lg:min-h-0 lg:max-h-none lg:border-b-0">
              <OrderBook />
            </div>

            {/* Zone 4: Tabbed AI Agent Controls & Manual Perp Order Rail */}
            <div className="min-h-0">
              <AgentPanel onOpenModels={() => setModelModalOpen(true)} />
            </div>
          </div>
        </div>
      </main>

      <ModelModal open={modelModalOpen} onClose={() => setModelModalOpen(false)} />
    </div>
  );
}
