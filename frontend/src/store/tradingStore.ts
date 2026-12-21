"use client";

import { create } from "zustand";
import { api } from "@/lib/api";
import type {
  AgentStartRequest,
  AgentStatusOut,
  Candle,
  DecisionOut,
  MarketSummary,
  ModelVersionOut,
  OrderBookSnapshot,
  OrderOut,
  PlaceOrderRequest,
  PortfolioSummary,
  TickerData,
  Timeframe,
  TradeOut,
  WSEventEnvelope,
} from "@/lib/types";
import { TradingWSClient, type WSConnectionState } from "@/lib/ws";

export interface OrderFeedback {
  side: "BUY" | "SELL";
  status: string;
  message: string;
  ts: number;
}

interface TradingState {
  activeSymbol: string;
  activeInterval: Timeframe;
  wsStatus: WSConnectionState;
  markets: Record<string, MarketSummary>;
  marketOrder: string[];
  candlesRevision: number;
  orderBook: OrderBookSnapshot | null;

  models: ModelVersionOut[];
  agentStatus: AgentStatusOut | null;
  portfolio: PortfolioSummary | null;
  orders: OrderOut[];
  trades: TradeOut[];
  decisions: DecisionOut[];

  initialized: boolean;
  loadingChart: boolean;
  submittingOrder: boolean;
  agentBusy: boolean;
  errorBanner: string | null;
  lastOrderFeedback: OrderFeedback | null;

  initialize: () => Promise<void>;
  disconnectWS: () => void;
  selectSymbol: (symbol: string) => Promise<void>;
  selectInterval: (interval: Timeframe) => Promise<void>;
  activateModel: (modelVersionId: number) => Promise<void>;
  startAgent: (payload: AgentStartRequest) => Promise<void>;
  pauseAgent: () => Promise<void>;
  stopAgent: () => Promise<void>;
  resetAgent: (payload?: AgentStartRequest) => Promise<void>;
  placeManualOrder: (payload: PlaceOrderRequest) => Promise<void>;
  refreshRunHistory: (runId: number) => Promise<void>;
  clearError: () => void;
  handleWSEvent: (event: WSEventEnvelope) => void;
}

// Non-React hot-path buffers so KLineChart and high-frequency WS streams never freeze the main thread
let wsClient: TradingWSClient | null = null;
let marketRequestSeq = 0;

let cachedCandles: Candle[] = [];
const klineListeners = new Set<(candle: Candle) => void>();

export function getCachedCandles(): Candle[] {
  return cachedCandles;
}

export function subscribeLiveKline(listener: (candle: Candle) => void): () => void {
  klineListeners.add(listener);
  return () => {
    klineListeners.delete(listener);
  };
}

// Batched WS coalescing buffer (~8Hz / 120ms for DOM panels, immediate for orders/trades/decisions)
const UI_FLUSH_INTERVAL_MS = 120;
const pendingTickers = new Map<string, TickerData>();
let pendingOrderBook: OrderBookSnapshot | null = null;
let pendingPortfolio: PortfolioSummary | null = null;
let flushTimer: ReturnType<typeof setTimeout> | null = null;
let flushRaf: number | null = null;

function clearPendingBuffers(): void {
  pendingTickers.clear();
  pendingOrderBook = null;
  pendingPortfolio = null;
  if (flushTimer !== null) {
    clearTimeout(flushTimer);
    flushTimer = null;
  }
  if (flushRaf !== null && typeof cancelAnimationFrame === "function") {
    cancelAnimationFrame(flushRaf);
    flushRaf = null;
  }
}

function upsertById<T extends { id: number }>(list: T[], item: T, maxItems = 250): T[] {
  const idx = list.findIndex((existing) => existing.id === item.id);
  if (idx >= 0) {
    const next = list.slice();
    next[idx] = item;
    return next;
  }
  return [item, ...list].slice(0, maxItems);
}

function applyMarkPricesToPortfolio(
  portfolio: PortfolioSummary,
  priceUpdates: Map<string, number>,
): PortfolioSummary {
  if (priceUpdates.size === 0) return portfolio;
  let relevant = priceUpdates.has(portfolio.symbol);
  if (!relevant) {
    for (const pos of portfolio.positions) {
      if (priceUpdates.has(pos.symbol)) {
        relevant = true;
        break;
      }
    }
  }
  if (!relevant) return portfolio;

  let holdingsValue = 0;
  let unrealizedPnl = 0;
  let totalCostBasis = 0;

  const updatedPositions = portfolio.positions.map((pos) => {
    const nextPrice = priceUpdates.get(pos.symbol);
    const mark = nextPrice && nextPrice > 0 ? nextPrice : pos.mark_price;
    const marketValue = pos.qty * mark;
    const cost = pos.qty * pos.avg_entry_price;
    const uPnl = (mark - pos.avg_entry_price) * pos.qty;
    const uPnlPct = cost > 0 ? (uPnl / cost) * 100 : 0;
    holdingsValue += marketValue;
    unrealizedPnl += uPnl;
    totalCostBasis += cost;
    return {
      ...pos,
      mark_price: mark,
      market_value: marketValue,
      unrealized_pnl: uPnl,
      unrealized_pnl_pct: uPnlPct,
    };
  });

  const totalEquity = portfolio.cash_usdt + holdingsValue;
  const allTimePnl = totalEquity - portfolio.initial_capital;
  const allTimePnlPct =
    portfolio.initial_capital > 0 ? (allTimePnl / portfolio.initial_capital) * 100 : 0;
  const unrealizedPnlPct = totalCostBasis > 0 ? (unrealizedPnl / totalCostBasis) * 100 : 0;
  const mainMark = priceUpdates.get(portfolio.symbol) ?? portfolio.mark_price;

  return {
    ...portfolio,
    mark_price: mainMark,
    holdings_value: holdingsValue,
    unrealized_pnl: unrealizedPnl,
    unrealized_pnl_pct: unrealizedPnlPct,
    total_equity: totalEquity,
    all_time_pnl: allTimePnl,
    all_time_pnl_pct: allTimePnlPct,
    cash_pct: totalEquity > 0 ? portfolio.cash_usdt / totalEquity : 0,
    position_pct: totalEquity > 0 ? holdingsValue / totalEquity : 0,
    positions: updatedPositions,
  };
}

export const useTradingStore = create<TradingState>((set, get) => {
  const flushBufferedUpdates = () => {
    flushTimer = null;
    flushRaf = null;

    if (pendingTickers.size === 0 && !pendingOrderBook && !pendingPortfolio) {
      return;
    }

    const tickerBatch = new Map(pendingTickers);
    pendingTickers.clear();
    const obSnapshot = pendingOrderBook;
    pendingOrderBook = null;
    const portfolioUpdate = pendingPortfolio;
    pendingPortfolio = null;

    set((state) => {
      const patch: Partial<TradingState> = {};

      if (tickerBatch.size > 0) {
        let marketsChanged = false;
        const nextMarkets = { ...state.markets };
        const priceUpdates = new Map<string, number>();

        for (const [sym, t] of tickerBatch) {
          const existing = nextMarkets[sym];
          if (
            existing &&
            existing.price === t.price &&
            existing.bid === t.bid &&
            existing.ask === t.ask &&
            existing.change_24h_pct === t.change_24h_pct &&
            (t.quote_volume_24h === 0 || existing.quote_volume_24h === t.quote_volume_24h)
          ) {
            continue;
          }

          marketsChanged = true;
          priceUpdates.set(sym, t.price);
          nextMarkets[sym] = existing
            ? {
                ...existing,
                price: t.price,
                bid: t.bid,
                ask: t.ask,
                change_24h_pct: t.change_24h_pct,
                high_24h: t.high_24h || existing.high_24h,
                low_24h: t.low_24h || existing.low_24h,
                volume_24h: t.volume_24h || existing.volume_24h,
                quote_volume_24h: t.quote_volume_24h || existing.quote_volume_24h,
                timestamp_ms: t.timestamp_ms,
              }
            : {
                symbol: sym,
                base_asset: sym.replace(/USDT$/, ""),
                quote_asset: "USDT",
                price: t.price,
                bid: t.bid,
                ask: t.ask,
                change_24h_pct: t.change_24h_pct,
                high_24h: t.high_24h,
                low_24h: t.low_24h,
                volume_24h: t.volume_24h,
                quote_volume_24h: t.quote_volume_24h,
                timestamp_ms: t.timestamp_ms,
              };
        }

        if (marketsChanged) {
          patch.markets = nextMarkets;
          if (!portfolioUpdate && state.portfolio && priceUpdates.size > 0) {
            const updatedPortfolio = applyMarkPricesToPortfolio(state.portfolio, priceUpdates);
            if (updatedPortfolio !== state.portfolio) {
              patch.portfolio = updatedPortfolio;
            }
          }
        }
      }

      if (obSnapshot && obSnapshot.symbol.toUpperCase() === state.activeSymbol) {
        patch.orderBook = obSnapshot;
      }

      if (portfolioUpdate) {
        const activeRunId = state.agentStatus?.run?.id;
        if (!activeRunId || portfolioUpdate.run_id === activeRunId) {
          patch.portfolio = portfolioUpdate;
          if (state.agentStatus) {
            patch.agentStatus = { ...state.agentStatus, portfolio: portfolioUpdate };
          }
        }
      }

      return Object.keys(patch).length > 0 ? patch : state;
    });
  };

  const scheduleFlush = () => {
    if (flushTimer !== null || flushRaf !== null) return;
    flushTimer = setTimeout(() => {
      flushTimer = null;
      if (typeof requestAnimationFrame === "function") {
        flushRaf = requestAnimationFrame(flushBufferedUpdates);
      } else {
        flushBufferedUpdates();
      }
    }, UI_FLUSH_INTERVAL_MS);
  };

  return {
    activeSymbol: "BTCUSDT",
    activeInterval: "1m",
    wsStatus: "disconnected",
    markets: {},
    marketOrder: ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"],
    candlesRevision: 0,
    orderBook: null,

    models: [],
    agentStatus: null,
    portfolio: null,
    orders: [],
    trades: [],
    decisions: [],

    initialized: false,
    loadingChart: true,
    submittingOrder: false,
    agentBusy: false,
    errorBanner: null,
    lastOrderFeedback: null,

    initialize: async () => {
      const { activeSymbol, activeInterval } = get();
      set({ loadingChart: true, errorBanner: null });

      if (!wsClient) {
        wsClient = new TradingWSClient({
          symbol: activeSymbol,
          interval: activeInterval,
          onEvent: (evt) => get().handleWSEvent(evt),
          onStatusChange: (wsStatus) => set({ wsStatus }),
        });
        wsClient.connect();
      }

      const reqId = ++marketRequestSeq;

      try {
        const [marketsRes, modelsRes, statusRes, candlesRes, obRes] = await Promise.allSettled([
          api.getMarkets(),
          api.getModels(),
          api.getAgentStatus(),
          api.getCandles(activeSymbol, activeInterval, 300),
          api.getOrderBook(activeSymbol, 20),
        ]);

        if (reqId !== marketRequestSeq) return;

        const patch: Partial<TradingState> = {
          initialized: true,
          loadingChart: false,
        };

        if (marketsRes.status === "fulfilled") {
          const map: Record<string, MarketSummary> = {};
          const order: string[] = [];
          for (const m of marketsRes.value) {
            map[m.symbol] = m;
            order.push(m.symbol);
          }
          patch.markets = map;
          if (order.length > 0) patch.marketOrder = order;
        }

        if (modelsRes.status === "fulfilled") {
          patch.models = modelsRes.value;
        }

        if (candlesRes.status === "fulfilled") {
          cachedCandles = candlesRes.value;
          patch.candlesRevision = get().candlesRevision + 1;
        }

        if (obRes.status === "fulfilled") {
          patch.orderBook = obRes.value;
        }

        if (statusRes.status === "fulfilled") {
          patch.agentStatus = statusRes.value;
          patch.portfolio = statusRes.value.portfolio;
        }

        if (
          marketsRes.status === "rejected" &&
          candlesRes.status === "rejected" &&
          statusRes.status === "rejected"
        ) {
          patch.errorBanner =
            "Unable to reach Trading Agents backend at http://127.0.0.1:8000. Ensure the API server is running.";
        }

        set(patch);

        if (statusRes.status === "fulfilled" && statusRes.value.run) {
          await get().refreshRunHistory(statusRes.value.run.id);
        }
      } catch (err) {
        set({
          initialized: true,
          loadingChart: false,
          errorBanner: err instanceof Error ? err.message : "Failed to initialize workstation",
        });
      }
    },

    disconnectWS: () => {
      clearPendingBuffers();
      if (wsClient) {
        wsClient.disconnect();
        wsClient = null;
      }
    },

    selectSymbol: async (symbol: string) => {
      const clean = symbol.toUpperCase();
      const { activeSymbol, activeInterval } = get();
      if (clean === activeSymbol) return;

      const reqId = ++marketRequestSeq;
      pendingOrderBook = null;
      set({
        activeSymbol: clean,
        loadingChart: true,
        orderBook: null,
        errorBanner: null,
      });
      wsClient?.subscribe(clean, activeInterval);

      try {
        const [candles, orderBook] = await Promise.all([
          api.getCandles(clean, activeInterval, 300),
          api.getOrderBook(clean, 20),
        ]);
        if (reqId !== marketRequestSeq) return;
        cachedCandles = candles;
        set((state) => ({
          candlesRevision: state.candlesRevision + 1,
          orderBook,
          loadingChart: false,
        }));
      } catch (err) {
        if (reqId !== marketRequestSeq) return;
        set({
          loadingChart: false,
          errorBanner: err instanceof Error ? err.message : `Failed to load ${clean}`,
        });
      }
    },

    selectInterval: async (interval: Timeframe) => {
      const { activeSymbol, activeInterval } = get();
      if (interval === activeInterval) return;

      const reqId = ++marketRequestSeq;
      set({
        activeInterval: interval,
        loadingChart: true,
        errorBanner: null,
      });
      wsClient?.subscribe(activeSymbol, interval);

      try {
        const candles = await api.getCandles(activeSymbol, interval, 300);
        if (reqId !== marketRequestSeq) return;
        cachedCandles = candles;
        set((state) => ({
          candlesRevision: state.candlesRevision + 1,
          loadingChart: false,
        }));
      } catch (err) {
        if (reqId !== marketRequestSeq) return;
        set({
          loadingChart: false,
          errorBanner: err instanceof Error ? err.message : `Failed to load ${interval} candles`,
        });
      }
    },

    activateModel: async (modelVersionId: number) => {
      set({ agentBusy: true, errorBanner: null });
      try {
        const updated = await api.activateModel(modelVersionId);
        set((state) => ({
          models: state.models.map((m) => ({
            ...m,
            is_active: m.id === updated.id,
          })),
          agentStatus: state.agentStatus
            ? { ...state.agentStatus, active_model: updated }
            : state.agentStatus,
          agentBusy: false,
        }));
      } catch (err) {
        set({
          agentBusy: false,
          errorBanner: err instanceof Error ? err.message : "Failed to switch model checkpoint",
        });
      }
    },

    startAgent: async (payload: AgentStartRequest) => {
      set({ agentBusy: true, errorBanner: null });
      try {
        const status = await api.startAgent(payload);
        set({
          agentStatus: status,
          portfolio: status.portfolio,
          agentBusy: false,
        });
        if (status.run) {
          await get().refreshRunHistory(status.run.id);
        }
      } catch (err) {
        set({
          agentBusy: false,
          errorBanner: err instanceof Error ? err.message : "Failed to start simulation run",
        });
      }
    },

    pauseAgent: async () => {
      set({ agentBusy: true, errorBanner: null });
      try {
        const status = await api.pauseAgent();
        set({ agentStatus: status, portfolio: status.portfolio, agentBusy: false });
      } catch (err) {
        set({
          agentBusy: false,
          errorBanner: err instanceof Error ? err.message : "Failed to pause run",
        });
      }
    },

    stopAgent: async () => {
      set({ agentBusy: true, errorBanner: null });
      try {
        const status = await api.stopAgent();
        set({ agentStatus: status, portfolio: status.portfolio, agentBusy: false });
      } catch (err) {
        set({
          agentBusy: false,
          errorBanner: err instanceof Error ? err.message : "Failed to stop run",
        });
      }
    },

    resetAgent: async (payload?: AgentStartRequest) => {
      set({ agentBusy: true, errorBanner: null });
      try {
        const status = await api.resetAgent(payload);
        pendingPortfolio = null;
        set({
          agentStatus: status,
          portfolio: status.portfolio,
          orders: [],
          trades: [],
          decisions: [],
          lastOrderFeedback: null,
          agentBusy: false,
        });
        if (status.run) {
          await get().refreshRunHistory(status.run.id);
        }
      } catch (err) {
        set({
          agentBusy: false,
          errorBanner: err instanceof Error ? err.message : "Failed to reset simulation",
        });
      }
    },

    placeManualOrder: async (payload: PlaceOrderRequest) => {
      const state = get();
      set({ submittingOrder: true, errorBanner: null });

      try {
        let runId = state.agentStatus?.run?.id;
        if (!runId || state.agentStatus?.status === "STOPPED") {
          const started = await api.startAgent({
            symbol: payload.symbol ?? state.activeSymbol,
            timeframe: state.activeInterval,
            decision_interval_sec: state.agentStatus?.decision_interval_sec ?? 60,
            model_version_id: state.agentStatus?.active_model?.id ?? null,
            thinking_enabled: state.agentStatus?.run?.thinking_enabled ?? false,
            initial_capital: state.agentStatus?.run?.initial_capital ?? 10_000,
            resume_if_paused: true,
          });
          set({ agentStatus: started, portfolio: started.portfolio });
          runId = started.run?.id;
        }

        if (!runId) {
          throw new Error("Could not initialize an active paper-trading run.");
        }

        const order = await api.placeOrder(runId, {
          ...payload,
          symbol: (payload.symbol ?? state.activeSymbol).toUpperCase(),
        });

        const feedback: OrderFeedback = {
          side: order.side,
          status: order.status,
          message:
            order.status === "FILLED"
              ? `${order.side} ${order.filled_qty.toFixed(5)} ${order.symbol} @ $${order.avg_fill_price?.toFixed(2) ?? "--"}`
              : `Order rejected: ${order.reject_reason ?? "guardrail check"}`,
          ts: Date.now(),
        };

        set((prev) => ({
          orders: upsertById(prev.orders, order),
          submittingOrder: false,
          lastOrderFeedback: feedback,
        }));

        const [status, tradesRes] = await Promise.all([
          api.getAgentStatus(),
          api.getRunTrades(runId, 200),
        ]);
        pendingPortfolio = null;
        set({
          agentStatus: status,
          portfolio: status.portfolio,
          trades: tradesRes.items,
        });
      } catch (err) {
        set({
          submittingOrder: false,
          errorBanner: err instanceof Error ? err.message : "Simulated order failed",
        });
      }
    },

    refreshRunHistory: async (runId: number) => {
      try {
        const [ordersRes, tradesRes, decisionsRes] = await Promise.all([
          api.getRunOrders(runId, 100),
          api.getRunTrades(runId, 200),
          api.getRunDecisions(runId, 100),
        ]);
        set({
          orders: ordersRes.items,
          trades: tradesRes.items,
          decisions: decisionsRes.items,
        });
      } catch {
        // Non-fatal history sync error
      }
    },

    clearError: () => set({ errorBanner: null }),

    handleWSEvent: (event: WSEventEnvelope) => {
      switch (event.type) {
        case "market.ticker": {
          const sym = event.data.symbol.toUpperCase();
          pendingTickers.set(sym, event.data);
          scheduleFlush();
          break;
        }

        case "market.kline": {
          const candle = event.data;
          const state = get();
          if (
            candle.symbol.toUpperCase() !== state.activeSymbol ||
            candle.interval !== state.activeInterval
          ) {
            return;
          }
          // Update non-React cache & push directly to KLineChart listeners (zero React rerenders)
          const last = cachedCandles[cachedCandles.length - 1];
          if (last && last.open_time_ms === candle.open_time_ms) {
            cachedCandles[cachedCandles.length - 1] = candle;
          } else if (!last || candle.open_time_ms > last.open_time_ms) {
            cachedCandles.push(candle);
            if (cachedCandles.length > 500) cachedCandles.shift();
          }
          for (const listener of klineListeners) {
            listener(candle);
          }
          break;
        }

        case "market.orderbook": {
          if (event.data.symbol.toUpperCase() !== get().activeSymbol) return;
          pendingOrderBook = event.data;
          scheduleFlush();
          break;
        }

        case "sim.portfolio": {
          const activeRunId = get().agentStatus?.run?.id;
          if (activeRunId && event.data.run_id !== activeRunId) return;
          pendingPortfolio = event.data;
          scheduleFlush();
          break;
        }

        case "sim.order_update": {
          const order = event.data;
          const activeRunId = get().agentStatus?.run?.id;
          if (activeRunId && order.run_id !== activeRunId) return;
          set((state) => ({
            orders: upsertById(state.orders, order),
          }));
          break;
        }

        case "sim.trade": {
          const trade = event.data;
          const activeRunId = get().agentStatus?.run?.id;
          if (activeRunId && trade.run_id !== activeRunId) return;
          set((state) => ({
            trades: upsertById(state.trades, trade),
          }));
          break;
        }

        case "agent.decision": {
          const decision = event.data;
          const activeRunId = get().agentStatus?.run?.id;
          if (activeRunId && decision.run_id !== activeRunId) return;
          set((state) => ({
            decisions: upsertById(state.decisions, decision),
          }));
          break;
        }

        case "pong":
          break;
      }
    },
  };
});
