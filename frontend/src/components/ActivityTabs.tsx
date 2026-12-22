"use client";

import { Fragment, memo, useMemo, useState } from "react";
import {
  Brain,
  ChevronDown,
  ChevronRight,
  Download,
  X,
} from "lucide-react";
import { EquityCurveChart } from "@/components/EquityCurveChart";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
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
  const equityCount = useTradingStore((s) => s.equitySnapshots.length);
  const runId = useTradingStore((s) => s.agentStatus?.run?.id);
  const positions = useTradingStore((s) => s.portfolio?.positions ?? EMPTY_POSITIONS);
  const cancellingOrderId = useTradingStore((s) => s.cancellingOrderId);
  const closingSymbol = useTradingStore((s) => s.closingSymbol);
  const selectSymbol = useTradingStore((s) => s.selectSymbol);
  const cancelManualOrder = useTradingStore((s) => s.cancelManualOrder);
  const closePosition = useTradingStore((s) => s.closePosition);

  const openOrders = useMemo(
    () => orders.filter((o) => o.status === "OPEN"),
    [orders],
  );

  const toggleDecision = (id: number) => {
    setExpandedDecisionIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const triggerExport = (kind: "trades" | "decisions", format: "csv" | "jsonl") => {
    if (!runId) return;
    const url = api.getExportUrl(runId, kind, format);
    const link = document.createElement("a");
    link.href = url;
    link.download = `run_${runId}_${kind}.${format}`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  };

  return (
    <section
      aria-label="Trading activity"
      className="flex h-full min-h-[210px] flex-col border-t border-border/75 bg-background"
    >
      <Tabs defaultValue="positions" className="flex h-full min-h-0 flex-col gap-0">
        <div className="overflow-x-auto border-b border-border/75 px-2.5 cex-scroll">
          <TabsList variant="line" aria-label="Activity views" className="h-9 gap-0.5">
            <TabsTrigger value="positions" className="px-2 text-xs">
              Positions
              <CountPill count={positions.length} />
            </TabsTrigger>
            <TabsTrigger value="equity" className="px-2 text-xs">
              Equity
              <CountPill count={equityCount} />
            </TabsTrigger>
            <TabsTrigger value="open-orders" className="px-2 text-xs">
              Open
              <CountPill count={openOrders.length} />
            </TabsTrigger>
            <TabsTrigger value="orders" className="px-2 text-xs">
              Orders
              <CountPill count={orders.length} />
            </TabsTrigger>
            <TabsTrigger value="trades" className="px-2 text-xs">
              Trades
              <CountPill count={trades.length} />
            </TabsTrigger>
            <TabsTrigger value="decisions" className="px-2 text-xs">
              Decisions
              <CountPill count={decisions.length} />
            </TabsTrigger>
          </TabsList>
        </div>

        {/* Current Positions */}
        <TabsContent value="positions" className="flex min-h-0 flex-1 flex-col">
          <div
            tabIndex={0}
            role="region"
            aria-label="Current positions table"
            className="flex-1 overflow-auto cex-scroll"
          >
            <Table noContainer className="text-xs">
              <TableHeader className="sticky top-0 z-10 bg-background">
                <TableRow className="hover:bg-transparent">
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">
                    Pair
                  </TableHead>
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">
                    Side / Lev
                  </TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">
                    Size / Notional
                  </TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">
                    Margin
                  </TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">
                    Entry
                  </TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">
                    Mark
                  </TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">
                    Liq. Price
                  </TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">
                    TP / SL
                  </TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">
                    Unrealized PnL (ROE)
                  </TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">
                    Action
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className="font-mono tabular-nums">
                {positions.length === 0 ? (
                  <EmptyRow
                    colSpan={10}
                    message="No open leveraged positions. Place a simulated order on the Manual tab or start the AI Agent."
                  />
                ) : (
                  positions.map((pos) => {
                    const isUp = pos.unrealized_pnl >= 0;
                    const isShort = pos.side === "SHORT";
                    const roe = pos.roe_pct ?? pos.unrealized_pnl_pct;
                    return (
                      <TableRow key={pos.symbol}>
                        <TableCell className="px-3 py-2 font-sans font-semibold text-foreground">
                          <button
                            type="button"
                            onClick={() => void selectSymbol(pos.symbol)}
                            className="cursor-pointer underline-offset-4 hover:underline font-semibold"
                          >
                            {pos.symbol}
                          </button>
                        </TableCell>
                        <TableCell className="px-3 py-2">
                          {/* <Badge variant={isShort ? "negative" : "positive"} className="h-5 px-1.5 font-mono text-[10px]">
                            {pos.side || "LONG"} {pos.leverage || 1}x
                          </Badge> */}
                          <span className={cn("text-xs font-medium", isShort ? "text-negative" : "text-positive")}>{pos.side || "LONG"} {pos.leverage || 1}x</span>
                        </TableCell>
                        <TableCell className="px-3 py-2 text-right">
                          <div>{formatQty(pos.qty)}</div>
                          <div className="text-[10px] text-muted-foreground">
                            {formatCurrency(pos.notional_value || pos.market_value)}
                          </div>
                        </TableCell>
                        <TableCell className="px-3 py-2 text-right">
                          {formatCurrency(pos.margin_used || pos.market_value)}
                        </TableCell>
                        <TableCell className="px-3 py-2 text-right">
                          ${formatPrice(pos.avg_entry_price)}
                        </TableCell>
                        <TableCell className="px-3 py-2 text-right">
                          ${formatPrice(pos.mark_price)}
                        </TableCell>
                        <TableCell className="px-3 py-2 text-right font-medium">
                          {pos.liquidation_price ? `$${formatPrice(pos.liquidation_price)}` : "--"}
                        </TableCell>
                        <TableCell className="px-3 py-2 text-right text-[10px]">
                          <div className="text-muted-foreground">
                            {pos.take_profit_price ? `TP $${formatPrice(pos.take_profit_price)}` : "TP --"}
                          </div>
                          <div className="text-muted-foreground">
                            {pos.stop_loss_price ? `SL $${formatPrice(pos.stop_loss_price)}` : "SL --"}
                          </div>
                        </TableCell>
                        <TableCell
                          className={cn(
                            "px-3 py-2 text-right font-medium",
                            isUp ? "text-positive" : "text-negative",
                          )}
                        >
                          {formatCurrency(pos.unrealized_pnl, true)} ({formatPercent(roe)})
                        </TableCell>
                        <TableCell className="px-3 py-2 text-right">
                          <Button
                            variant="ghost"
                            size="xs"
                            disabled={closingSymbol === pos.symbol}
                            onClick={() => void closePosition(pos.symbol, 1.0)}
                            aria-label={`Close ${pos.side} position for ${pos.symbol}`}
                          >
                            <X className="size-3" />
                            {closingSymbol === pos.symbol ? "Closing…" : "Close"}
                          </Button>
                        </TableCell>
                      </TableRow>
                    );
                  })
                )}
              </TableBody>
            </Table>
          </div>
        </TabsContent>

        {/* Equity Curve */}
        <TabsContent value="equity" className="flex min-h-0 flex-1 flex-col">
          <EquityCurveChart />
        </TabsContent>

        {/* Open Orders */}
        <TabsContent value="open-orders" className="flex min-h-0 flex-1 flex-col">
          <div
            tabIndex={0}
            role="region"
            aria-label="Open orders table"
            className="flex-1 overflow-auto cex-scroll"
          >
            <Table noContainer className="text-xs">
              <TableHeader className="sticky top-0 z-10 bg-background">
                <TableRow className="hover:bg-transparent">
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Time</TableHead>
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Pair</TableHead>
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Type</TableHead>
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Side</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Qty</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Limit Price</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Status</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Action</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className="font-mono tabular-nums">
                {openOrders.length === 0 ? (
                  <EmptyRow
                    colSpan={8}
                    message="No open resting limit orders. Switch Manual to Limit to place a resting order."
                  />
                ) : (
                  openOrders.map((ord) => (
                    <TableRow key={ord.id}>
                      <TableCell className="px-3 py-2 text-muted-foreground">
                        {formatTime(ord.created_at)}
                      </TableCell>
                      <TableCell className="px-3 py-2 font-sans font-semibold text-foreground">
                        {ord.symbol}
                      </TableCell>
                      <TableCell className="px-3 py-2">{ord.order_type}</TableCell>
                      <TableCell className="px-3 py-2">
                        <div className="inline-flex items-center gap-1">
                          <Badge variant={ord.side === "BUY" ? "positive" : "negative"} className="h-5 px-1.5 font-mono text-[10px]">
                            {ord.position_side
                              ? `${ord.reduce_only ? "CLOSE " : ""}${ord.position_side}`
                              : ord.side}
                          </Badge>
                          {ord.leverage && ord.leverage > 1 ? (
                            <Badge variant="secondary" className="h-5 px-1.5 font-mono text-[10px]">
                              {ord.leverage}x
                            </Badge>
                          ) : null}
                          {ord.order_type !== "MARKET" && ord.order_type !== "LIMIT" ? (
                            <Badge
                              variant={ord.order_type === "TAKE_PROFIT" ? "positive" : "negative"}
                              className="h-5 px-1.5 font-mono text-[10px]"
                            >
                              {ord.order_type.replace("_", " ")}
                            </Badge>
                          ) : null}
                        </div>
                      </TableCell>
                      <TableCell className="px-3 py-2 text-right">
                        {formatQty(ord.requested_qty)}
                      </TableCell>
                      <TableCell className="px-3 py-2 text-right">
                        {ord.limit_price ? `$${formatPrice(ord.limit_price)}` : "MKT"}
                      </TableCell>
                      <TableCell className="px-3 py-2 text-right">
                        <Badge variant="warning" className="h-5 px-1.5 font-mono text-[10px]">
                          {ord.status}
                        </Badge>
                      </TableCell>
                      <TableCell className="px-3 py-2 text-right">
                        <Button
                          variant="destructive"
                          size="xs"
                          disabled={cancellingOrderId === ord.id}
                          onClick={() => void cancelManualOrder(ord.id)}
                          aria-label={`Cancel open ${ord.side} limit order #${ord.id} for ${ord.symbol}`}
                        >
                          <X className="size-3" />
                          {cancellingOrderId === ord.id ? "Cancelling…" : "Cancel"}
                        </Button>
                      </TableCell>
                    </TableRow>
                  ))
                )}
              </TableBody>
            </Table>
          </div>
        </TabsContent>

        {/* Order History */}
        <TabsContent value="orders" className="flex min-h-0 flex-1 flex-col">
          <div
            tabIndex={0}
            role="region"
            aria-label="Order history table"
            className="flex-1 overflow-auto cex-scroll"
          >
            <Table noContainer className="text-xs">
              <TableHeader className="sticky top-0 z-10 bg-background">
                <TableRow className="hover:bg-transparent">
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Time</TableHead>
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Pair</TableHead>
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Side</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Filled Qty</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Avg Fill</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Fee</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Status</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className="font-mono tabular-nums">
                {orders.length === 0 ? (
                  <EmptyRow colSpan={7} message="No simulated orders recorded in this run yet." />
                ) : (
                  orders.map((ord) => (
                    <TableRow key={ord.id}>
                      <TableCell className="px-3 py-2 text-muted-foreground">
                        {formatTime(ord.created_at)}
                      </TableCell>
                      <TableCell className="px-3 py-2 font-sans font-semibold text-foreground">
                        {ord.symbol}
                      </TableCell>
                      <TableCell className="px-3 py-2">
                        <div className="inline-flex items-center gap-1">
                          <Badge variant={ord.side === "BUY" ? "positive" : "negative"} className="h-5 px-1.5 font-mono text-[10px]">
                            {ord.position_side
                              ? `${ord.reduce_only ? "CLOSE " : ""}${ord.position_side}`
                              : ord.side}
                          </Badge>
                          {ord.leverage && ord.leverage > 1 ? (
                            <Badge variant="secondary" className="h-5 px-1.5 font-mono text-[10px]">
                              {ord.leverage}x
                            </Badge>
                          ) : null}
                          {ord.order_type !== "MARKET" && ord.order_type !== "LIMIT" ? (
                            <Badge
                              variant={ord.order_type === "TAKE_PROFIT" ? "positive" : "negative"}
                              className="h-5 px-1.5 font-mono text-[10px]"
                            >
                              {ord.order_type.replace("_", " ")}
                            </Badge>
                          ) : null}
                        </div>
                      </TableCell>
                      <TableCell className="px-3 py-2 text-right">
                        {formatQty(ord.filled_qty)}
                      </TableCell>
                      <TableCell className="px-3 py-2 text-right">
                        {ord.avg_fill_price ? `$${formatPrice(ord.avg_fill_price)}` : "--"}
                      </TableCell>
                      <TableCell className="px-3 py-2 text-right text-muted-foreground">
                        {formatCurrency(ord.fee_usdt)}
                      </TableCell>
                      <TableCell className="px-3 py-2 text-right">
                        <Badge
                          variant={
                            ord.status === "FILLED"
                              ? "positive"
                              : ord.status === "REJECTED"
                                ? "negative"
                                : "secondary"
                          }
                          title={ord.reject_reason ?? undefined}
                          className="h-5 px-1.5 font-mono text-[10px]"
                        >
                          {ord.status}
                          {ord.reject_reason ? ` (${ord.reject_reason})` : ""}
                        </Badge>
                      </TableCell>
                    </TableRow>
                  ))
                )}
              </TableBody>
            </Table>
          </div>
        </TabsContent>

        {/* Trade History */}
        <TabsContent value="trades" className="flex min-h-0 flex-1 flex-col">
          <ExportToolbar
            label={runId ? `Run #${runId} · ${trades.length} executed fills` : "No active run"}
            disabled={!runId}
            kind="trades"
            onExport={(fmt) => triggerExport("trades", fmt)}
          />
          <div
            tabIndex={0}
            role="region"
            aria-label="Trade history table"
            className="flex-1 overflow-auto cex-scroll"
          >
            <Table noContainer className="text-xs">
              <TableHeader className="sticky top-0 z-10 bg-background">
                <TableRow className="hover:bg-transparent">
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Time</TableHead>
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Pair</TableHead>
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Side</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Fill Price</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Qty</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Fee</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Realized PnL</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className="font-mono tabular-nums">
                {trades.length === 0 ? (
                  <EmptyRow
                    colSpan={7}
                    message="No executed fills yet. Executed fills also appear as chart markers."
                  />
                ) : (
                  trades.map((tr) => {
                    const isClosing =
                      (tr.margin_released !== undefined && tr.margin_released > 0) ||
                      (!tr.position_side && tr.side === "SELL");
                    return (
                      <TableRow key={tr.id}>
                        <TableCell className="px-3 py-2 text-muted-foreground">
                          {formatTime(tr.executed_at)}
                        </TableCell>
                        <TableCell className="px-3 py-2 font-sans font-semibold text-foreground">
                          {tr.symbol}
                        </TableCell>
                        <TableCell className="px-3 py-2">
                          <div className="inline-flex items-center gap-1">
                            <Badge variant={tr.side === "BUY" ? "positive" : "negative"} className="h-5 px-1.5 font-mono text-[10px]">
                              {tr.position_side
                                ? `${isClosing ? "CLOSE " : "OPEN "}${tr.position_side}`
                                : tr.side}
                            </Badge>
                            {tr.leverage && tr.leverage > 1 ? (
                              <Badge variant="secondary" className="h-5 px-1.5 font-mono text-[10px]">
                                {tr.leverage}x
                              </Badge>
                            ) : null}
                          </div>
                        </TableCell>
                        <TableCell className="px-3 py-2 text-right">
                          ${formatPrice(tr.price)}
                        </TableCell>
                        <TableCell className="px-3 py-2 text-right">
                          {formatQty(tr.qty)}
                        </TableCell>
                        <TableCell className="px-3 py-2 text-right text-muted-foreground">
                          {formatCurrency(tr.fee_usdt)}
                        </TableCell>
                        <TableCell
                          className={cn(
                            "px-3 py-2 text-right font-medium",
                            !isClosing && "text-muted-foreground",
                            isClosing && tr.realized_pnl >= 0 && "text-positive",
                            isClosing && tr.realized_pnl < 0 && "text-negative",
                          )}
                        >
                          {isClosing ? formatCurrency(tr.realized_pnl, true) : "--"}
                        </TableCell>
                      </TableRow>
                    );
                  })
                )}
              </TableBody>
            </Table>
          </div>
        </TabsContent>

        {/* AI Decision Log */}
        <TabsContent value="decisions" className="flex min-h-0 flex-1 flex-col">
          <ExportToolbar
            label={runId ? `Run #${runId} · ${decisions.length} logged decisions` : "No active run"}
            disabled={!runId}
            kind="decisions"
            onExport={(fmt) => triggerExport("decisions", fmt)}
          />
          <div
            tabIndex={0}
            role="region"
            aria-label="AI decision log table"
            className="flex-1 overflow-auto cex-scroll"
          >
            <Table noContainer className="text-xs">
              <TableHeader className="sticky top-0 z-10 bg-background">
                <TableRow className="hover:bg-transparent">
                  <TableHead className="h-8 w-8 px-2" />
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Time</TableHead>
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Pair</TableHead>
                  <TableHead className="h-8 px-3 text-[10px] uppercase tracking-wider text-muted-foreground">Action</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Size</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Conf.</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Latency</TableHead>
                  <TableHead className="h-8 px-3 text-right text-[10px] uppercase tracking-wider text-muted-foreground">Trace</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className="font-mono tabular-nums">
                {decisions.length === 0 ? (
                  <EmptyRow
                    colSpan={8}
                    message="No AI decisions logged yet. Start a run in the AI Agent rail to stream decisions."
                  />
                ) : (
                  decisions.map((dec) => {
                    const expanded = Boolean(expandedDecisionIds[dec.id]);
                    return (
                      <Fragment key={dec.id}>
                        <TableRow>
                          <TableCell className="px-2 py-2">
                            <Button
                              variant="ghost"
                              size="icon-xs"
                              onClick={() => toggleDecision(dec.id)}
                              aria-expanded={expanded}
                              aria-label={`Toggle trace for decision ${dec.id}`}
                            >
                              {expanded ? (
                                <ChevronDown className="size-3.5" />
                              ) : (
                                <ChevronRight className="size-3.5" />
                              )}
                            </Button>
                          </TableCell>
                          <TableCell className="px-3 py-2 text-muted-foreground">
                            {formatTime(dec.timestamp)}
                          </TableCell>
                          <TableCell className="px-3 py-2 font-sans font-semibold text-foreground">
                            {dec.symbol}
                          </TableCell>
                          <TableCell className="px-3 py-2">
                            <div className="inline-flex items-center gap-1">
                              <Badge
                                variant={
                                  dec.action === "BUY" || dec.action === "OPEN_LONG"
                                    ? "positive"
                                    : dec.action === "SELL" || dec.action === "OPEN_SHORT"
                                      ? "negative"
                                      : dec.action === "CLOSE"
                                        ? "warning"
                                        : "secondary"
                                }
                                className="h-5 px-1.5 font-mono text-[10px]"
                              >
                                {dec.action}
                              </Badge>
                              {dec.leverage && dec.leverage > 1 ? (
                                <Badge variant="secondary" className="h-5 px-1.5 font-mono text-[10px]">
                                  {dec.leverage}x
                                </Badge>
                              ) : null}
                            </div>
                          </TableCell>
                          <TableCell className="px-3 py-2 text-right">
                            {(dec.size_pct * 100).toFixed(0)}%
                          </TableCell>
                          <TableCell className="px-3 py-2 text-right">
                            {(dec.confidence * 100).toFixed(0)}%
                          </TableCell>
                          <TableCell className="px-3 py-2 text-right text-muted-foreground">
                            {dec.latency_ms.toFixed(0)}ms
                          </TableCell>
                          <TableCell className="px-3 py-2 text-right">
                            <div className="inline-flex items-center gap-1">
                              {dec.thinking_text ? (
                                <Badge variant="info" className="h-5 px-1.5 font-mono text-[10px]">
                                  &lt;think&gt;
                                </Badge>
                              ) : null}
                              <Badge
                                variant={dec.valid_json ? "positive" : "negative"}
                                className="h-5 px-1.5 font-mono text-[10px]"
                              >
                                {dec.valid_json ? "JSON" : "FALLBACK"}
                              </Badge>
                            </div>
                          </TableCell>
                        </TableRow>
                        {expanded ? (
                          <TableRow className="bg-surface hover:bg-surface">
                            <TableCell colSpan={8} className="px-4 py-3 whitespace-normal">
                              <div className="grid gap-3 lg:grid-cols-2">
                                <div>
                                  <div className="mb-1 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-info">
                                    <Brain className="size-3" />
                                    &lt;think&gt; Reasoning Trace
                                  </div>
                                  <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-md border border-border bg-card p-2.5 font-mono text-[11px] text-muted-foreground cex-scroll">
                                    {dec.thinking_text || "Thinking mode was disabled for this decision."}
                                  </pre>
                                </div>
                                <div>
                                  <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                                    Raw Model Output
                                  </div>
                                  <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-md border border-border bg-card p-2.5 font-mono text-[11px] text-foreground cex-scroll">
                                    {dec.raw_output}
                                  </pre>
                                </div>
                              </div>
                            </TableCell>
                          </TableRow>
                        ) : null}
                      </Fragment>
                    );
                  })
                )}
              </TableBody>
            </Table>
          </div>
        </TabsContent>
      </Tabs>
    </section>
  );
});

function ExportToolbar({
  label,
  disabled,
  kind,
  onExport,
}: {
  label: string;
  disabled: boolean;
  kind: "trades" | "decisions";
  onExport: (format: "csv" | "jsonl") => void;
}) {
  const humanKind = kind === "trades" ? "trade history" : "AI decision log";
  return (
    <div className="flex items-center justify-between gap-2 border-b border-border bg-surface px-3 py-1.5">
      <span className="font-mono text-[11px] text-muted-foreground">{label}</span>
      <div className="flex items-center gap-1.5">
        <Button
          variant="outline"
          size="xs"
          disabled={disabled}
          onClick={() => onExport("csv")}
          aria-label={`Export ${humanKind} as CSV`}
        >
          <Download className="size-3" />
          Export CSV
        </Button>
        <Button
          variant="outline"
          size="xs"
          disabled={disabled}
          onClick={() => onExport("jsonl")}
          aria-label={`Export ${humanKind} as JSONL`}
        >
          <Download className="size-3" />
          Export JSONL
        </Button>
      </div>
    </div>
  );
}

function CountPill({ count }: { count: number }) {
  return (
    <span className="ml-1 rounded-full bg-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground tabular-nums">
      {count}
    </span>
  );
}

function EmptyRow({ colSpan, message }: { colSpan: number; message: string }) {
  return (
    <TableRow className="hover:bg-transparent">
      <TableCell
        colSpan={colSpan}
        className="px-4 py-8 text-center font-sans text-xs whitespace-normal text-muted-foreground"
      >
        {message}
      </TableCell>
    </TableRow>
  );
}
