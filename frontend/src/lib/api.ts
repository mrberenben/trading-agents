import type {
  AgentConfigUpdateRequest,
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
  PaginatedResponse,
  PlaceOrderRequest,
  ReplayControlRequest,
  RetrainRequest,
  RunOut,
  SwitchMarketModeRequest,
  TradeOut,
  TrainingJobOut,
} from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000/api/v1";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });

  if (!res.ok) {
    let message = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (errBody?.detail) message = errBody.detail;
    } catch {
      // Ignore non-JSON error body
    }
    throw new Error(message);
  }

  return (await res.json()) as T;
}

export const api = {
  getMarkets: () => request<MarketSummary[]>("/markets"),

  getCandles: (symbol: string, interval: string, limit = 300) =>
    request<Candle[]>(
      `/markets/${encodeURIComponent(symbol)}/candles?interval=${encodeURIComponent(interval)}&limit=${limit}`,
    ),

  getOrderBook: (symbol: string, depth = 20) =>
    request<OrderBookSnapshot>(
      `/markets/${encodeURIComponent(symbol)}/orderbook?depth=${depth}`,
    ),

  getMarketMode: (symbol = "BTCUSDT") =>
    request<MarketModeStatus>(`/markets/mode?symbol=${encodeURIComponent(symbol)}`),

  switchMarketMode: (payload: SwitchMarketModeRequest) =>
    request<MarketModeStatus>("/markets/mode", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  controlReplay: (payload: ReplayControlRequest) =>
    request<MarketModeStatus>("/markets/replay/control", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getModels: () => request<ModelVersionOut[]>("/models"),

  activateModel: (modelVersionId: number) =>
    request<ModelVersionOut>("/models/activate", {
      method: "POST",
      body: JSON.stringify({ model_version_id: modelVersionId }),
    }),

  getAgentStatus: () => request<AgentStatusOut>("/agent/status"),

  updateAgentConfig: (payload: AgentConfigUpdateRequest) =>
    request<AgentStatusOut>("/agent/config", {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),

  startAgent: (payload: AgentStartRequest) =>
    request<AgentStatusOut>("/agent/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  pauseAgent: () =>
    request<AgentStatusOut>("/agent/pause", {
      method: "POST",
    }),

  stopAgent: () =>
    request<AgentStatusOut>("/agent/stop", {
      method: "POST",
    }),

  resetAgent: (payload?: AgentStartRequest) =>
    request<AgentStatusOut>("/agent/reset", {
      method: "POST",
      body: payload ? JSON.stringify(payload) : undefined,
    }),

  placeOrder: (runId: number, payload: PlaceOrderRequest) =>
    request<OrderOut>(`/runs/${runId}/orders`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  closePosition: (runId: number, symbol: string, sizePct = 1.0) =>
    request<OrderOut>(`/runs/${runId}/positions/${encodeURIComponent(symbol)}/close`, {
      method: "POST",
      body: JSON.stringify({ size_pct: sizePct }),
    }),

  cancelOrder: (runId: number, orderId: number) =>
    request<OrderOut>(`/runs/${runId}/orders/${orderId}`, {
      method: "DELETE",
    }),

  getRunOrders: (runId: number, limit = 100) =>
    request<PaginatedResponse<OrderOut>>(`/runs/${runId}/orders?limit=${limit}`),

  getRunTrades: (runId: number, limit = 200) =>
    request<PaginatedResponse<TradeOut>>(`/runs/${runId}/trades?limit=${limit}`),

  getRunDecisions: (runId: number, limit = 100) =>
    request<PaginatedResponse<DecisionOut>>(`/runs/${runId}/decisions?limit=${limit}`),

  getRunEquity: (runId: number, limit = 600) =>
    request<PaginatedResponse<EquitySnapshotOut>>(`/runs/${runId}/equity?limit=${limit}`),

  getExportUrl: (runId: number, kind: "trades" | "decisions", format: "csv" | "jsonl") =>
    `${API_BASE}/runs/${runId}/export?kind=${kind}&format=${format}`,

  getRuns: (limit = 50) => request<RunOut[]>(`/runs?limit=${limit}`),

  getTrainingJobs: () => request<TrainingJobOut[]>("/training/jobs"),

  getTrainingJob: (jobId: string) =>
    request<TrainingJobOut>(`/training/jobs/${encodeURIComponent(jobId)}`),

  triggerRetrain: (payload: RetrainRequest) =>
    request<TrainingJobOut>("/training/retrain", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
