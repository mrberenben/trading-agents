"use client";

import { create } from "zustand";
import { api } from "@/lib/api";
import type {
  AgentConfigUpdateRequest,
  AgentLiveStatusEvent,
  AgentStartRequest,
  AgentStatusOut,
  Candle,
  DecisionOut,
  EquitySnapshotOut,
  MarketModeStatus,
  MarketSummary,
  ModelVersionOut,
  OrderBookSnapshot,
  OrderOut,
  PlaceOrderRequest,
  PortfolioSummary,
  ReplayControlRequest,
  SwitchMarketModeRequest,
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
  priceDirection: Record<string, "up" | "down">;
  marketOrder: string[];
  candlesRevision: number;
  orderBook: OrderBookSnapshot | null;

  models: ModelVersionOut[];
  agentStatus: AgentStatusOut | null;
  agentLivePhase: AgentLiveStatusEvent | null;
  lastCycleCompletedAtMs: number | null;
  portfolio: PortfolioSummary | null;
  orders: OrderOut[];
  trades: TradeOut[];
  decisions: DecisionOut[];
  equitySnapshots: EquitySnapshotOut[];
  marketMode: MarketModeStatus | null;

  initialized: boolean;
  loadingChart: boolean;
  submittingOrder: boolean;
  closingSymbol: string | null;
  cancellingOrderId: number | null;
  switchingFeedMode: boolean;
  agentBusy: boolean;
  errorBanner: string | null;
  lastOrderFeedback: OrderFeedback | null;

  initialize: () => Promise<void>;
  disconnectWS: () => void;
  selectSymbol: (symbol: string) => Promise<void>;
  selectInterval: (interval: Timeframe) => Promise<void>;
  switchFeedMode: (payload: SwitchMarketModeRequest) => Promise<void>;
  controlReplay: (payload: ReplayControlRequest) => Promise<void>;
  refreshMarketMode: () => Promise<void>;
  activateModel: (modelVersionId: number) => Promise<void>;
  refreshModels: () => Promise<void>;
  refreshAgentStatus: () => Promise<void>;
  updateAgentConfig: (payload: AgentConfigUpdateRequest) => Promise<void>;
  startAgent: (payload: AgentStartRequest) => Promise<void>;
  pauseAgent: () => Promise<void>;
  stopAgent: () => Promise<void>;
  resetAgent: (payload?: AgentStartRequest) => Promise<void>;
  placeManualOrder: (payload: PlaceOrderRequest) => Promise<void>;
  closePosition: (symbol: string, sizePct?: number) => Promise<void>;
  cancelManualOrder: (orderId: number) => Promise<void>;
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
let lastLiveEquityTs = 0;
let liveEquitySeq = -1;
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
  let usedMargin = 0;
  let totalNotional = 0;

  const updatedPositions = portfolio.positions.map((pos) => {
    const nextPrice = priceUpdates.get(pos.symbol);
    const mark = nextPrice && nextPrice > 0 ? nextPrice : pos.mark_price;
    const notional = pos.qty * mark;
    const margin =
      pos.margin_used > 0
        ? pos.margin_used
        : (pos.qty * pos.avg_entry_price) / Math.max(1, pos.leverage || 1);
    const direction = pos.side === "SHORT" ? -1 : 1;
    const uPnl = direction * (mark - pos.avg_entry_price) * pos.qty;
    const roePct = margin > 0 ? (uPnl / margin) * 100 : 0;
    const posEquity = Math.max(0, margin + uPnl);

    holdingsValue += posEquity;
    unrealizedPnl += uPnl;
    usedMargin += margin;
    totalNotional += notional;

    return {
      ...pos,
      mark_price: mark,
      notional_value: notional,
      market_value: notional,
      unrealized_pnl: uPnl,
      unrealized_pnl_pct: roePct,
      roe_pct: roePct,
    };
  });

  const totalEquity = portfolio.cash_usdt + holdingsValue;
  const allTimePnl = totalEquity - portfolio.initial_capital;
  const allTimePnlPct =
    portfolio.initial_capital > 0 ? (allTimePnl / portfolio.initial_capital) * 100 : 0;
  const unrealizedPnlPct = usedMargin > 0 ? (unrealizedPnl / usedMargin) * 100 : 0;
  const mainMark = priceUpdates.get(portfolio.symbol) ?? portfolio.mark_price;

  return {
    ...portfolio,
    mark_price: mainMark,
    used_margin_usdt: usedMargin,
    total_notional_usdt: totalNotional,
    holdings_value: holdingsValue,
    unrealized_pnl: unrealizedPnl,
    unrealized_pnl_pct: unrealizedPnlPct,
    total_equity: totalEquity,
    all_time_pnl: allTimePnl,
    all_time_pnl_pct: allTimePnlPct,
    cash_pct: totalEquity > 0 ? portfolio.cash_usdt / totalEquity : 0,
    position_pct: totalEquity > 0 ? usedMargin / totalEquity : 0,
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
        let directionChanged = false;
        const nextMarkets = { ...state.markets };
        const nextDirection = { ...state.priceDirection };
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

          if (existing && t.price !== existing.price) {
            const dir: "up" | "down" = t.price > existing.price ? "up" : "down";
            if (nextDirection[sym] !== dir) {
              nextDirection[sym] = dir;
              directionChanged = true;
            }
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

        if (directionChanged) {
          patch.priceDirection = nextDirection;
        }
        if (marketsChanged) {
          patch.markets = nextMarkets;
          const runFeedMode = state.agentStatus?.run?.feed_mode;
          const activeFeedMode = state.marketMode?.mode;
          const feedMatches = !runFeedMode || !activeFeedMode || runFeedMode === activeFeedMode;
          if (!portfolioUpdate && state.portfolio && priceUpdates.size > 0 && feedMatches) {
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
          // Append live point to equity curve (throttled to ~1.5s to keep curve smooth)
          const nowMs = Date.now();
          const prevSnaps = state.equitySnapshots;
          const lastSnap = prevSnaps[prevSnaps.length - 1];
          const valueMoved =
            !lastSnap ||
            Math.abs(lastSnap.total_equity - portfolioUpdate.total_equity) > 0.01 ||
            Math.abs(lastSnap.benchmark_equity - portfolioUpdate.benchmark_equity) > 0.01;
          if (valueMoved && nowMs - lastLiveEquityTs >= 1500) {
            lastLiveEquityTs = nowMs;
            const livePoint: EquitySnapshotOut = {
              id: liveEquitySeq--,
              run_id: portfolioUpdate.run_id,
              timestamp: new Date(nowMs).toISOString(),
              cash_usdt: portfolioUpdate.cash_usdt,
              holdings_value: portfolioUpdate.holdings_value,
              unrealized_pnl: portfolioUpdate.unrealized_pnl,
              realized_pnl: portfolioUpdate.realized_pnl,
              total_equity: portfolioUpdate.total_equity,
              benchmark_equity: portfolioUpdate.benchmark_equity,
            };
            const nextSnaps = [...prevSnaps, livePoint];
            patch.equitySnapshots =
              nextSnaps.length > 600 ? nextSnaps.slice(nextSnaps.length - 600) : nextSnaps;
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
    priceDirection: {},
    marketOrder: ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"],
    candlesRevision: 0,
    orderBook: null,

    models: [],
    agentStatus: null,
    agentLivePhase: null,
    lastCycleCompletedAtMs: null,
    portfolio: null,
    orders: [],
    trades: [],
    decisions: [],
    equitySnapshots: [],
    marketMode: null,

    initialized: false,
    loadingChart: true,
    submittingOrder: false,
    closingSymbol: null,
    cancellingOrderId: null,
    switchingFeedMode: false,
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
          onStatusChange: (nextStatus) => {
            const prevStatus = get().wsStatus;
            set({ wsStatus: nextStatus });
            if (prevStatus === "reconnecting" && nextStatus === "connected") {
              void api
                .getAgentStatus()
                .then((status) => {
                  set((state) => ({
                    agentStatus: status,
                    portfolio: status.portfolio ?? state.portfolio,
                    agentLivePhase: status.is_inferring ? state.agentLivePhase : null,
                  }));
                })
                .catch(() => {
                  // Non-fatal reconnect sync error
                });
            }
          },
        });
        wsClient.connect();
      }

      const reqId = ++marketRequestSeq;

      try {
        const [marketsRes, modelsRes, statusRes, candlesRes, obRes, modeRes] =
          await Promise.allSettled([
            api.getMarkets(),
            api.getModels(),
            api.getAgentStatus(),
            api.getCandles(activeSymbol, activeInterval, 300),
            api.getOrderBook(activeSymbol, 20),
            api.getMarketMode(activeSymbol),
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

        if (modeRes.status === "fulfilled") {
          patch.marketMode = modeRes.value;
          if (modeRes.value.mode === "replay") {
            const replayIv = modeRes.value.interval as Timeframe;
            patch.activeInterval = replayIv;
            wsClient?.subscribe(activeSymbol, replayIv);
          }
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

    refreshMarketMode: async () => {
      try {
        const mode = await api.getMarketMode(get().activeSymbol);
        set({ marketMode: mode });
      } catch {
        // Non-fatal mode refresh error
      }
    },

    switchFeedMode: async (payload: SwitchMarketModeRequest) => {
      const { activeSymbol } = get();
      const reqId = ++marketRequestSeq;
      set({ switchingFeedMode: true, loadingChart: true, errorBanner: null });
      try {
        const nextMode = await api.switchMarketMode({
          ...payload,
          focus_symbol: payload.focus_symbol ?? activeSymbol,
        });
        const targetInterval = (
          nextMode.mode === "replay" ? nextMode.interval : get().activeInterval
        ) as Timeframe;
        pendingOrderBook = null;
        pendingTickers.clear();
        wsClient?.subscribe(activeSymbol, targetInterval);

        const [markets, candles, orderBook] = await Promise.all([
          api.getMarkets(),
          api.getCandles(activeSymbol, targetInterval, 300),
          api.getOrderBook(activeSymbol, 20),
        ]);
        if (reqId !== marketRequestSeq) return;

        const map: Record<string, MarketSummary> = {};
        const order: string[] = [];
        for (const m of markets) {
          map[m.symbol] = m;
          order.push(m.symbol);
        }
        cachedCandles = candles;
        set((state) => ({
          marketMode: nextMode,
          activeInterval: targetInterval,
          markets: map,
          marketOrder: order.length > 0 ? order : state.marketOrder,
          candlesRevision: state.candlesRevision + 1,
          orderBook,
          switchingFeedMode: false,
          loadingChart: false,
        }));
      } catch (err) {
        set({
          switchingFeedMode: false,
          loadingChart: false,
          errorBanner: err instanceof Error ? err.message : "Failed to switch market feed mode",
        });
      }
    },

    controlReplay: async (payload: ReplayControlRequest) => {
      const { activeSymbol, activeInterval } = get();
      set({ switchingFeedMode: true, errorBanner: null });
      try {
        const nextMode = await api.controlReplay({
          ...payload,
          focus_symbol: payload.focus_symbol ?? activeSymbol,
        });
        set({ marketMode: nextMode, switchingFeedMode: false });

        if (payload.action === "seek") {
          const reqId = ++marketRequestSeq;
          const [candles, orderBook] = await Promise.all([
            api.getCandles(activeSymbol, activeInterval, 300),
            api.getOrderBook(activeSymbol, 20),
          ]);
          if (reqId !== marketRequestSeq) return;
          cachedCandles = candles;
          set((state) => ({
            candlesRevision: state.candlesRevision + 1,
            orderBook,
          }));
        }
      } catch (err) {
        set({
          switchingFeedMode: false,
          errorBanner: err instanceof Error ? err.message : "Replay control failed",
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

    refreshModels: async () => {
      try {
        const models = await api.getModels();
        set({ models });
      } catch {
        // Non-fatal refresh error
      }
    },

    refreshAgentStatus: async () => {
      try {
        const status = await api.getAgentStatus();
        set({ agentStatus: status, portfolio: status.portfolio });
      } catch {
        // Non-fatal refresh error
      }
    },

    updateAgentConfig: async (payload: AgentConfigUpdateRequest) => {
      try {
        const status = await api.updateAgentConfig(payload);
        set({
          agentStatus: status,
          portfolio: status.portfolio ?? get().portfolio,
        });
      } catch (err) {
        set({
          errorBanner: err instanceof Error ? err.message : "Failed to update agent configuration",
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
        set({
          agentStatus: status,
          agentLivePhase: null,
          portfolio: status.portfolio,
          agentBusy: false,
        });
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
        set({
          agentStatus: status,
          agentLivePhase: null,
          portfolio: status.portfolio,
          agentBusy: false,
        });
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
        lastLiveEquityTs = 0;
        set({
          agentStatus: status,
          agentLivePhase: null,
          lastCycleCompletedAtMs: null,
          portfolio: status.portfolio,
          orders: [],
          trades: [],
          decisions: [],
          equitySnapshots: [],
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
          const prevRun = state.agentStatus?.run;
          const started = await api.startAgent({
            symbol: payload.symbol ?? state.activeSymbol,
            timeframe: state.activeInterval,
            decision_interval_sec: state.agentStatus?.decision_interval_sec ?? 60,
            model_version_id: state.agentStatus?.active_model?.id ?? null,
            thinking_enabled: prevRun?.thinking_enabled ?? false,
            initial_capital: prevRun?.initial_capital ?? 10_000,
            risk_control_enabled: prevRun?.risk_control_enabled ?? true,
            risk_profile: (prevRun?.risk_profile as "SAFE" | "MODERATE" | "BALANCED" | "HIGH_RISK" | "EXTREME" | undefined) ?? "BALANCED",
            leverage: prevRun?.leverage ?? payload.leverage ?? 25,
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

        const levTag = order.leverage && order.leverage > 1 ? `${order.leverage}x ` : "";
        const sideLabel = order.position_side ? `${order.reduce_only ? "CLOSE " : "OPEN "}${order.position_side}` : order.side;
        const feedback: OrderFeedback = {
          side: order.side,
          status: order.status,
          message:
            order.status === "FILLED"
              ? `${sideLabel} ${levTag}${order.filled_qty.toFixed(5)} ${order.symbol} @ $${order.avg_fill_price?.toFixed(2) ?? "--"}`
              : order.status === "OPEN"
                ? `LIMIT ${sideLabel} ${levTag}resting: ${order.requested_qty.toFixed(5)} ${order.symbol} @ $${order.limit_price?.toFixed(2) ?? "--"}`
                : `Order rejected: ${order.reject_reason ?? "guardrail check"}`,
          ts: Date.now(),
        };

        set((prev) => ({
          orders: upsertById(prev.orders, order),
          submittingOrder: false,
          lastOrderFeedback: feedback,
        }));

        const [status, tradesRes, equityRes] = await Promise.all([
          api.getAgentStatus(),
          api.getRunTrades(runId, 200),
          api.getRunEquity(runId, 600),
        ]);
        pendingPortfolio = null;
        set({
          agentStatus: status,
          portfolio: status.portfolio,
          trades: tradesRes.items,
          equitySnapshots: equityRes.items,
        });
      } catch (err) {
        set({
          submittingOrder: false,
          errorBanner: err instanceof Error ? err.message : "Simulated order failed",
        });
      }
    },

    closePosition: async (symbol: string, sizePct = 1.0) => {
      const runId = get().agentStatus?.run?.id;
      if (!runId) return;
      const cleanSym = symbol.toUpperCase();
      set({ closingSymbol: cleanSym, errorBanner: null });
      try {
        const order = await api.closePosition(runId, cleanSym, sizePct);
        const [status, tradesRes, equityRes] = await Promise.all([
          api.getAgentStatus(),
          api.getRunTrades(runId, 200),
          api.getRunEquity(runId, 600),
        ]);
        pendingPortfolio = null;
        set((prev) => ({
          orders: upsertById(prev.orders, order),
          agentStatus: status,
          portfolio: status.portfolio,
          trades: tradesRes.items,
          equitySnapshots: equityRes.items,
          closingSymbol: null,
          lastOrderFeedback: {
            side: order.side,
            status: order.status,
            message:
              order.status === "FILLED"
                ? `CLOSED ${order.position_side ?? ""} ${order.filled_qty.toFixed(5)} ${order.symbol} @ $${order.avg_fill_price?.toFixed(2) ?? "--"}`
                : `Close rejected: ${order.reject_reason ?? order.status}`,
            ts: Date.now(),
          },
        }));
      } catch (err) {
        set({
          closingSymbol: null,
          errorBanner: err instanceof Error ? err.message : `Failed to close ${cleanSym} position`,
        });
      }
    },

    cancelManualOrder: async (orderId: number) => {
      const runId = get().agentStatus?.run?.id;
      if (!runId) return;
      set({ cancellingOrderId: orderId, errorBanner: null });
      try {
        const cancelled = await api.cancelOrder(runId, orderId);
        const status = await api.getAgentStatus();
        set((prev) => ({
          orders: upsertById(prev.orders, cancelled),
          agentStatus: status,
          portfolio: status.portfolio,
          cancellingOrderId: null,
          lastOrderFeedback: {
            side: cancelled.side,
            status: cancelled.status,
            message: `Cancelled LIMIT ${cancelled.side} #${cancelled.id} (${cancelled.symbol})`,
            ts: Date.now(),
          },
        }));
      } catch (err) {
        set({
          cancellingOrderId: null,
          errorBanner: err instanceof Error ? err.message : "Failed to cancel order",
        });
      }
    },

    refreshRunHistory: async (runId: number) => {
      try {
        const [ordersRes, tradesRes, decisionsRes, equityRes] = await Promise.all([
          api.getRunOrders(runId, 100),
          api.getRunTrades(runId, 200),
          api.getRunDecisions(runId, 100),
          api.getRunEquity(runId, 600),
        ]);
        set({
          orders: ordersRes.items,
          trades: tradesRes.items,
          decisions: decisionsRes.items,
          equitySnapshots: equityRes.items,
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

        case "market.mode": {
          set({ marketMode: event.data });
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
            lastCycleCompletedAtMs: Date.now(),
          }));
          break;
        }

        case "agent.status": {
          const live = event.data;
          const activeRunId = get().agentStatus?.run?.id;
          if (activeRunId && live.run_id !== activeRunId) return;
          set((state) => ({
            agentLivePhase: live,
            lastCycleCompletedAtMs:
              live.phase === "idle" ? Date.now() : state.lastCycleCompletedAtMs,
            agentStatus: state.agentStatus
              ? { ...state.agentStatus, is_inferring: live.is_inferring }
              : state.agentStatus,
          }));
          break;
        }

        case "pong":
          break;
      }
    },
  };
});
