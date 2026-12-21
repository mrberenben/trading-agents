"use client";

import { Fragment, memo, useMemo, useState } from "react";
import { Brain, ChevronDown, ChevronRight } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  formatCurrency,
  formatPercent,
  formatPrice,
  formatQty,
  formatTime,
} from "@/lib/format";
import type { PositionOut } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useTradingStore } from "@/store/tradingStore";

const EMPTY_POSITIONS: PositionOut[] = [];

export const ActivityTabs = memo(function ActivityTabs() {
  const [expandedDecisionIds, setExpandedDecisionIds] = useState<Record<number, boolean>>({});
  const orders = useTradingStore((s) => s.orders);
  const trades = useTradingStore((s) => s.trades);
  const decisions = useTradingStore((s) => s.decisions);
  const positions = useTradingStore((s) => s.portfolio?.positions ?? EMPTY_POSITIONS);
  const selectSymbol = useTradingStore((s) => s.selectSymbol);

  const openOrders = useMemo(
    () => orders.filter((o) => o.status === "OPEN"),
    [orders],
  );

  const toggleDecision = (id: number) => {
    setExpandedDecisionIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  return (
    <section
      aria-label="Trading activity"
      className="flex h-full min-h-[210px] flex-col border-t border-[var(--border-subtle)] bg-[var(--bg-panel)]"
    >
      <Tabs defaultValue="positions" className="flex h-full min-h-0 flex-col">
        <TabsList aria-label="Activity views">
          <TabsTrigger value="positions">
            Positions
            <CountPill count={positions.length} />
          </TabsTrigger>
          <TabsTrigger value="open-orders">
            Open Orders
            <CountPill count={openOrders.length} />
          </TabsTrigger>
          <TabsTrigger value="orders">
            Order History
            <CountPill count={orders.length} />
          </TabsTrigger>
          <TabsTrigger value="trades">
            Trade History
            <CountPill count={trades.length} />
          </TabsTrigger>
          <TabsTrigger value="decisions">
            <span className="inline-flex items-center gap-1">
              <Brain className="h-3 w-3 text-sky-400" />
              AI Decision Log
            </span>
            <CountPill count={decisions.length} />
          </TabsTrigger>
        </TabsList>

        {/* Current Positions */}
        <TabsContent value="positions" className="flex flex-col">
          <div
            tabIndex={0}
            role="region"
            aria-label="Current positions table"
            className="flex-1 overflow-auto cex-scroll"
          >
            <table className="w-full border-separate border-spacing-0 text-left text-xs">
              <thead className="sticky top-0 z-10 bg-[var(--bg-panel)] text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                <tr>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">
                    Asset
                  </th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">
                    Qty
                  </th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">
                    Avg Entry
                  </th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">
                    Mark Price
                  </th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">
                    Market Value
                  </th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">
                    Unrealized PnL
                  </th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                {positions.length === 0 ? (
                  <EmptyRow colSpan={6} message="No open spot positions. Place a simulated BUY order to open one." />
                ) : (
                  positions.map((pos) => {
                    const isUp = pos.unrealized_pnl >= 0;
                    return (
                      <tr
                        key={pos.symbol}
                        className="border-b border-[var(--border-subtle)]/40 hover:bg-[var(--bg-elevated)]/60"
                      >
                        <th className="border-b border-[var(--border-subtle)]/40 px-3 py-2 font-sans font-semibold text-[var(--text-primary)]">
                          <button
                            type="button"
                            onClick={() => void selectSymbol(pos.symbol)}
                            className="cursor-pointer hover:text-amber-300"
                          >
                            {pos.symbol}
                          </button>
                        </th>
                        <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                          {formatQty(pos.qty)}
                        </td>
                        <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                          ${formatPrice(pos.avg_entry_price)}
                        </td>
                        <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                          ${formatPrice(pos.mark_price)}
                        </td>
                        <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                          {formatCurrency(pos.market_value)}
                        </td>
                        <td
                          className={cn(
                            "border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right font-medium",
                            isUp ? "text-[var(--color-up)]" : "text-[var(--color-down)]",
                          )}
                        >
                          {formatCurrency(pos.unrealized_pnl, true)} ({formatPercent(pos.unrealized_pnl_pct)})
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </TabsContent>

        {/* Open Orders */}
        <TabsContent value="open-orders" className="flex flex-col">
          <div
            tabIndex={0}
            role="region"
            aria-label="Open orders table"
            className="flex-1 overflow-auto cex-scroll"
          >
            <table className="w-full border-separate border-spacing-0 text-left text-xs">
              <thead className="sticky top-0 z-10 bg-[var(--bg-panel)] text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                <tr>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Time</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Pair</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Type</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Side</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Qty</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Limit Price</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                {openOrders.length === 0 ? (
                  <EmptyRow
                    colSpan={7}
                    message="No open resting orders (market orders fill immediately — see Order History & Trade History)."
                  />
                ) : (
                  openOrders.map((ord) => (
                    <tr key={ord.id} className="hover:bg-[var(--bg-elevated)]/60">
                      <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-[var(--text-secondary)]">
                        {formatTime(ord.created_at)}
                      </td>
                      <th className="border-b border-[var(--border-subtle)]/40 px-3 py-2 font-sans font-semibold">
                        {ord.symbol}
                      </th>
                      <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2">
                        {ord.order_type}
                      </td>
                      <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2">
                        <Badge variant={ord.side === "BUY" ? "up" : "down"}>{ord.side}</Badge>
                      </td>
                      <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                        {formatQty(ord.requested_qty)}
                      </td>
                      <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                        {ord.limit_price ? `$${formatPrice(ord.limit_price)}` : "MKT"}
                      </td>
                      <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                        <Badge variant="accent">{ord.status}</Badge>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </TabsContent>

        {/* Full Order History (Filled / Rejected / Open) */}
        <TabsContent value="orders" className="flex flex-col">
          <div
            tabIndex={0}
            role="region"
            aria-label="Order history table"
            className="flex-1 overflow-auto cex-scroll"
          >
            <table className="w-full border-separate border-spacing-0 text-left text-xs">
              <thead className="sticky top-0 z-10 bg-[var(--bg-panel)] text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                <tr>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Time</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Pair</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Side</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Filled Qty</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Avg Fill</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Fee</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                {orders.length === 0 ? (
                  <EmptyRow colSpan={7} message="No simulated orders recorded in this run yet." />
                ) : (
                  orders.map((ord) => (
                    <tr key={ord.id} className="hover:bg-[var(--bg-elevated)]/60">
                      <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-[var(--text-secondary)]">
                        {formatTime(ord.created_at)}
                      </td>
                      <th className="border-b border-[var(--border-subtle)]/40 px-3 py-2 font-sans font-semibold">
                        {ord.symbol}
                      </th>
                      <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2">
                        <Badge variant={ord.side === "BUY" ? "up" : "down"}>{ord.side}</Badge>
                      </td>
                      <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                        {formatQty(ord.filled_qty)}
                      </td>
                      <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                        {ord.avg_fill_price ? `$${formatPrice(ord.avg_fill_price)}` : "--"}
                      </td>
                      <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right text-[var(--text-secondary)]">
                        {formatCurrency(ord.fee_usdt)}
                      </td>
                      <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                        <Badge
                          variant={
                            ord.status === "FILLED"
                              ? "up"
                              : ord.status === "REJECTED"
                                ? "down"
                                : "neutral"
                          }
                          title={ord.reject_reason ?? undefined}
                        >
                          {ord.status}
                          {ord.reject_reason ? ` (${ord.reject_reason})` : ""}
                        </Badge>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </TabsContent>

        {/* Trade History */}
        <TabsContent value="trades" className="flex flex-col">
          <div
            tabIndex={0}
            role="region"
            aria-label="Trade history table"
            className="flex-1 overflow-auto cex-scroll"
          >
            <table className="w-full border-separate border-spacing-0 text-left text-xs">
              <thead className="sticky top-0 z-10 bg-[var(--bg-panel)] text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                <tr>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Time</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Pair</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Side</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Fill Price</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Qty</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Fee</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Realized PnL</th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                {trades.length === 0 ? (
                  <EmptyRow colSpan={7} message="No executed fills yet. Executed BUY/SELL fills also appear as chart markers." />
                ) : (
                  trades.map((tr) => {
                    const isSell = tr.side === "SELL";
                    return (
                      <tr key={tr.id} className="hover:bg-[var(--bg-elevated)]/60">
                        <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-[var(--text-secondary)]">
                          {formatTime(tr.executed_at)}
                        </td>
                        <th className="border-b border-[var(--border-subtle)]/40 px-3 py-2 font-sans font-semibold">
                          {tr.symbol}
                        </th>
                        <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2">
                          <Badge variant={tr.side === "BUY" ? "up" : "down"}>{tr.side}</Badge>
                        </td>
                        <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                          ${formatPrice(tr.price)}
                        </td>
                        <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                          {formatQty(tr.qty)}
                        </td>
                        <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right text-[var(--text-secondary)]">
                          {formatCurrency(tr.fee_usdt)}
                        </td>
                        <td
                          className={cn(
                            "border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right font-medium",
                            !isSell && "text-[var(--text-muted)]",
                            isSell && tr.realized_pnl >= 0 && "text-[var(--color-up)]",
                            isSell && tr.realized_pnl < 0 && "text-[var(--color-down)]",
                          )}
                        >
                          {isSell ? formatCurrency(tr.realized_pnl, true) : "--"}
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </TabsContent>

        {/* AI Decision Log with expandable <think> viewer */}
        <TabsContent value="decisions" className="flex flex-col">
          <div
            tabIndex={0}
            role="region"
            aria-label="AI decision log table"
            className="flex-1 overflow-auto cex-scroll"
          >
            <table className="w-full border-separate border-spacing-0 text-left text-xs">
              <thead className="sticky top-0 z-10 bg-[var(--bg-panel)] text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                <tr>
                  <th className="w-8 border-b border-[var(--border-subtle)] px-2 py-2" />
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Time</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Pair</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-medium">Action</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Size</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Conf.</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Latency</th>
                  <th className="border-b border-[var(--border-subtle)] px-3 py-2 text-right font-medium">Trace</th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                {decisions.length === 0 ? (
                  <EmptyRow
                    colSpan={8}
                    message="No AI decisions logged yet. Click Start Run in the AI Agent panel to run autonomous Qwen3-0.6B inference."
                  />
                ) : (
                  decisions.map((dec) => {
                    const expanded = Boolean(expandedDecisionIds[dec.id]);
                    return (
                      <Fragment key={dec.id}>
                        <tr className="hover:bg-[var(--bg-elevated)]/60">
                          <td className="border-b border-[var(--border-subtle)]/40 px-2 py-2">
                            <button
                              type="button"
                              onClick={() => toggleDecision(dec.id)}
                              aria-expanded={expanded}
                              aria-label={`Toggle trace for decision ${dec.id}`}
                              className="inline-flex h-5 w-5 cursor-pointer items-center justify-center rounded text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
                            >
                              {expanded ? (
                                <ChevronDown className="h-3.5 w-3.5" />
                              ) : (
                                <ChevronRight className="h-3.5 w-3.5" />
                              )}
                            </button>
                          </td>
                          <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-[var(--text-secondary)]">
                            {formatTime(dec.timestamp)}
                          </td>
                          <th className="border-b border-[var(--border-subtle)]/40 px-3 py-2 font-sans font-semibold">
                            {dec.symbol}
                          </th>
                          <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2">
                            <Badge
                              variant={
                                dec.action === "BUY"
                                  ? "up"
                                  : dec.action === "SELL"
                                    ? "down"
                                    : "neutral"
                              }
                            >
                              {dec.action}
                            </Badge>
                          </td>
                          <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                            {(dec.size_pct * 100).toFixed(0)}%
                          </td>
                          <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                            {(dec.confidence * 100).toFixed(0)}%
                          </td>
                          <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right text-[var(--text-secondary)]">
                            {dec.latency_ms.toFixed(0)}ms
                          </td>
                          <td className="border-b border-[var(--border-subtle)]/40 px-3 py-2 text-right">
                            <div className="inline-flex items-center gap-1">
                              {dec.thinking_text ? <Badge variant="ai">&lt;think&gt;</Badge> : null}
                              <Badge variant={dec.valid_json ? "up" : "down"}>
                                {dec.valid_json ? "JSON" : "FALLBACK"}
                              </Badge>
                            </div>
                          </td>
                        </tr>
                        {expanded ? (
                          <tr className="bg-[var(--bg-inset)]">
                            <td colSpan={8} className="border-b border-[var(--border-subtle)] px-4 py-3">
                              <div className="grid gap-2.5 lg:grid-cols-2">
                                <div>
                                  <div className="mb-1 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-sky-300">
                                    <Brain className="h-3 w-3" />
                                    &lt;think&gt; Reasoning Trace
                                  </div>
                                  <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2 font-mono text-[11px] text-[var(--text-secondary)] cex-scroll">
                                    {dec.thinking_text || "Thinking mode was disabled for this decision."}
                                  </pre>
                                </div>
                                <div>
                                  <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-amber-300">
                                    Raw Model Output
                                  </div>
                                  <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2 font-mono text-[11px] text-[var(--text-primary)] cex-scroll">
                                    {dec.raw_output}
                                  </pre>
                                </div>
                              </div>
                            </td>
                          </tr>
                        ) : null}
                      </Fragment>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </TabsContent>
      </Tabs>
    </section>
  );
});

function CountPill({ count }: { count: number }) {
  return (
    <span className="ml-1.5 rounded bg-[var(--bg-elevated)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)] tabular-nums">
      {count}
    </span>
  );
}

function EmptyRow({ colSpan, message }: { colSpan: number; message: string }) {
  return (
    <tr>
      <td
        colSpan={colSpan}
        className="px-4 py-8 text-center font-sans text-xs text-[var(--text-muted)]"
      >
        {message}
      </td>
    </tr>
  );
}
