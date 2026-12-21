export type Timeframe = "1m" | "5m" | "15m" | "1h" | "4h" | "1d";

export const SUPPORTED_TIMEFRAMES: Timeframe[] = ["1m", "5m", "15m", "1h", "4h", "1d"];

export interface MarketSummary {
  symbol: string;
  base_asset: string;
  quote_asset: string;
  price: number;
  bid: number;
  ask: number;
  change_24h_pct: number;
  high_24h: number;
  low_24h: number;
  volume_24h: number;
  quote_volume_24h: number;
  timestamp_ms: number;
}

export interface TickerData {
  symbol: string;
  price: number;
  bid: number;
  ask: number;
  change_24h_pct: number;
  price_change_24h: number;
  high_24h: number;
  low_24h: number;
  volume_24h: number;
  quote_volume_24h: number;
  timestamp_ms: number;
}

export interface Candle {
  symbol: string;
  interval: string;
  open_time_ms: number;
  close_time_ms: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  quote_volume: number;
  taker_buy_base_vol: number;
  is_closed: boolean;
}

export interface OrderBookSnapshot {
  symbol: string;
  last_update_id: number;
  bids: [number, number][];
  asks: [number, number][];
  spread: number;
  spread_bps: number;
  timestamp_ms: number;
}

export interface PositionOut {
  symbol: string;
  qty: number;
  avg_entry_price: number;
  mark_price: number;
  market_value: number;
  unrealized_pnl: number;
  unrealized_pnl_pct: number;
}

export interface PortfolioSummary {
  run_id: number;
  symbol: string;
  cash_usdt: number;
  position_qty: number;
  avg_entry_price: number;
  mark_price: number;
  holdings_value: number;
  unrealized_pnl: number;
  unrealized_pnl_pct: number;
  realized_pnl: number;
  all_time_pnl: number;
  all_time_pnl_pct: number;
  total_equity: number;
  initial_capital: number;
  benchmark_equity: number;
  cash_pct: number;
  position_pct: number;
  trade_count: number;
  closed_trade_count: number;
  win_count: number;
  win_rate: number;
  positions: PositionOut[];
}

export interface RunOut {
  id: number;
  symbol: string;
  timeframe: string;
  model_version_id: number | null;
  thinking_enabled: boolean;
  initial_capital: number;
  status: string;
  started_at: string;
  ended_at: string | null;
}

export interface OrderOut {
  id: number;
  run_id: number;
  symbol: string;
  side: "BUY" | "SELL";
  order_type: "MARKET" | "LIMIT";
  status: "OPEN" | "FILLED" | "CANCELLED" | "REJECTED";
  requested_qty: number;
  filled_qty: number;
  limit_price: number | null;
  avg_fill_price: number | null;
  fee_usdt: number;
  reject_reason: string | null;
  created_at: string;
  filled_at: string | null;
}

export interface TradeOut {
  id: number;
  run_id: number;
  order_id: number;
  symbol: string;
  side: "BUY" | "SELL";
  qty: number;
  price: number;
  fee_usdt: number;
  realized_pnl: number;
  executed_at: string;
}

export interface DecisionOut {
  id: number;
  run_id: number;
  symbol: string;
  timestamp: string;
  state_json: string;
  prompt_text: string;
  thinking_text: string | null;
  raw_output: string;
  action: "BUY" | "SELL" | "HOLD";
  size_pct: number;
  confidence: number;
  valid_json: boolean;
  latency_ms: number;
  executed_order_id: number | null;
}

export interface ModelVersionOut {
  id: number;
  name: string;
  base_model: string;
  adapter_path: string | null;
  training_type: string;
  metrics_json: string | null;
  is_active: boolean;
  created_at: string;
}

export interface AgentStatusOut {
  status: "IDLE" | "RUNNING" | "PAUSED" | "STOPPED" | string;
  mode: string;
  decision_interval_sec: number;
  model_loaded?: boolean;
  is_inferring?: boolean;
  device?: string | null;
  last_error?: string | null;
  run: RunOut | null;
  active_model: ModelVersionOut | null;
  portfolio: PortfolioSummary | null;
}

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface AgentStartRequest {
  symbol: string;
  timeframe: string;
  decision_interval_sec: number;
  model_version_id?: number | null;
  thinking_enabled: boolean;
  initial_capital: number;
  resume_if_paused?: boolean;
}

export interface PlaceOrderRequest {
  symbol?: string;
  side: "BUY" | "SELL";
  size_pct?: number;
  notional_usdt?: number;
  qty?: number;
  order_type?: "MARKET" | "LIMIT";
}

export type WSEventEnvelope =
  | { type: "market.ticker"; ts: number; data: TickerData }
  | { type: "market.kline"; ts: number; data: Candle }
  | { type: "market.orderbook"; ts: number; data: OrderBookSnapshot }
  | { type: "sim.order_update"; ts: number; data: OrderOut }
  | { type: "sim.trade"; ts: number; data: TradeOut }
  | { type: "sim.portfolio"; ts: number; data: PortfolioSummary }
  | { type: "agent.decision"; ts: number; data: DecisionOut }
  | { type: "pong"; ts: number; data: Record<string, never> };
