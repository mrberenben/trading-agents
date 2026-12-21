"use client";

import { useEffect } from "react";
import { AlertTriangle, X } from "lucide-react";
import { ActivityTabs } from "@/components/ActivityTabs";
import { AgentPanel } from "@/components/AgentPanel";
import { AssetSidebar } from "@/components/AssetSidebar";
import { OrderBook } from "@/components/OrderBook";
import { PnlHeader } from "@/components/PnlHeader";
import { PriceChart } from "@/components/PriceChart";
import { useTradingStore } from "@/store/tradingStore";

export default function TradingWorkstationPage() {
  const initialize = useTradingStore((s) => s.initialize);
  const disconnectWS = useTradingStore((s) => s.disconnectWS);
  const errorBanner = useTradingStore((s) => s.errorBanner);
  const clearError = useTradingStore((s) => s.clearError);

  useEffect(() => {
    void initialize();
    return () => {
      disconnectWS();
    };
  }, [initialize, disconnectWS]);

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)] lg:h-screen lg:overflow-hidden">
      <PnlHeader />

      {errorBanner ? (
        <div
          role="alert"
          className="flex items-center justify-between gap-2 border-b border-[#f6465d]/30 bg-[#f6465d]/10 px-3 py-1.5 text-xs text-[#ff8a99]"
        >
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-[#f6465d]" />
            <span>{errorBanner}</span>
          </div>
          <button
            type="button"
            onClick={clearError}
            aria-label="Dismiss error"
            className="cursor-pointer rounded p-0.5 hover:bg-[#f6465d]/20"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      ) : null}

      {/* Main CEX Workstation Grid */}
      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[190px_minmax(0,1fr)_225px_270px] xl:grid-cols-[215px_minmax(0,1fr)_255px_295px]">
        {/* Watched Markets */}
        <div className="min-h-[200px] lg:min-h-0">
          <AssetSidebar />
        </div>

        {/* Center: Candlestick Chart + Activity Tabs */}
        <div className="flex min-h-0 flex-col">
          <div className="min-h-[360px] flex-[1.55] lg:min-h-0">
            <PriceChart />
          </div>
          <div className="min-h-[220px] flex-1 lg:min-h-0">
            <ActivityTabs />
          </div>
        </div>

        {/* Live L2 Order Book */}
        <div className="min-h-[300px] lg:min-h-0">
          <OrderBook />
        </div>

        {/* AI Agent Controls & Quick Paper Execution */}
        <div className="min-h-0">
          <AgentPanel />
        </div>
      </main>
    </div>
  );
}
