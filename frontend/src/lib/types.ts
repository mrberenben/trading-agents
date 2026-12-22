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

export type PositionSide = "FLAT" | "LONG" | "SHORT";

export type RiskProfile = "SAFE" | "MODERATE" | "BALANCED" | "HIGH_RISK" | "EXTREME";
export type RiskTone = "safe" | "moderate" | "balanced" | "high" | "extreme";

export interface RiskTierSpec {
  step: number;
  profile: RiskProfile;
  label: string;
  shortLabel: string;
  leverage: number;
  maxMarginPct: number;
  maxTotalMarginPct: number;
  tpPricePct: number;
  slPricePct: number;
  tone: RiskTone;
}

export const RISK_TIERS: RiskTierSpec[] = [
  {
    step: 0,
    profile: "SAFE",
    label: "Safe",
    shortLabel: "Safe",
    leverage: 5,
    maxMarginPct: 0.15,
    maxTotalMarginPct: 0.4,
    tpPricePct: 0.8,
    slPricePct: 0.5,
    tone: "safe",
  },
  {
    step: 1,
    profile: "MODERATE",
    label: "Moderate",
    shortLabel: "Mod",
    leverage: 15,
    maxMarginPct: 0.2,
    maxTotalMarginPct: 0.5,
    tpPricePct: 0.4,
    slPricePct: 0.27,
    tone: "moderate",
  },
  {
    step: 2,
    profile: "BALANCED",
    label: "Balanced",
    shortLabel: "Bal",
    leverage: 25,
    maxMarginPct: 0.25,
    maxTotalMarginPct: 0.6,
    tpPricePct: 0.4,
    slPricePct: 0.24,
    tone: "balanced",
  },
  {
    step: 3,
    profile: "HIGH_RISK",
    label: "High Risk",
    shortLabel: "High",
    leverage: 50,
    maxMarginPct: 0.3,
    maxTotalMarginPct: 0.75,
    tpPricePct: 0.3,
    slPricePct: 0.2,
    tone: "high",
  },
  {
    step: 4,
    profile: "EXTREME",
    label: "Extreme",
    shortLabel: "Max",
    leverage: 100,
    maxMarginPct: 0.35,
    maxTotalMarginPct: 0.85,
    tpPricePct: 0.25,
    slPricePct: 0.15,
    tone: "extreme",
  },
];

export function getRiskTier(profile: string | null | undefined): RiskTierSpec {
  const clean = (profile ?? "BALANCED").toUpperCase();
  return RISK_TIERS.find((t) => t.profile === clean) ?? RISK_TIERS[2];
}

export interface PositionOut {
  symbol: string;
  side: PositionSide;
  qty: number;
  avg_entry_price: number;
  mark_price: number;
  leverage: number;
  margin_used: number;
  notional_value: number;
  liquidation_price: number | null;
  take_profit_price: number | null;
  stop_loss_price: number | null;
  market_value: number;
  unrealized_pnl: number;
  unrealized_pnl_pct: number;
  roe_pct: number;
}

export interface PortfolioSummary {
  run_id: number;
  symbol: string;
  cash_usdt: number;
  reserved_cash_usdt?: number;
  available_cash_usdt?: number;
  used_margin_usdt?: number;
  total_notional_usdt?: number;
  position_side?: PositionSide;
  position_leverage?: number;
  liquidation_price?: number | null;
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
  feed_mode?: string;
  risk_control_enabled?: boolean;
  risk_profile?: RiskProfile | string;
  leverage?: number;
  tp_price_pct?: number | null;
  sl_price_pct?: number | null;
  started_at: string;
  ended_at: string | null;
  decision_count?: number;
  trade_count?: number;
}

export interface OrderOut {
  id: number;
  run_id: number;
  symbol: string;
  side: "BUY" | "SELL";
  position_side?: PositionSide | string | null;
  leverage?: number;
  reduce_only?: boolean;
  order_type: "MARKET" | "LIMIT" | "TAKE_PROFIT" | "STOP_LOSS" | "LIQUIDATION";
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
  position_side?: PositionSide | string | null;
  leverage?: number;
  margin_released?: number;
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
  action: "OPEN_LONG" | "OPEN_SHORT" | "CLOSE" | "BUY" | "SELL" | "HOLD" | string;
  size_pct: number;
  leverage?: number | null;
  tp_pct?: number | null;
  sl_pct?: number | null;
  confidence: number;
  valid_json: boolean;
  latency_ms: number;
  executed_order_id: number | null;
}

export interface EquitySnapshotOut {
  id: number;
  run_id: number;
  timestamp: string;
  cash_usdt: number;
  holdings_value: number;
  unrealized_pnl: number;
  realized_pnl: number;
  total_equity: number;
  benchmark_equity: number;
}

export interface ReplayPresetInfo {
  id: string;
  label: string;
  description: string;
  start_index: number;
  start_timestamp_ms: number | null;
  volatility_pct: number | null;
}

export interface MarketModeStatus {
  mode: "live" | "replay";
  interval: string;
  speed_multiplier: number;
  is_paused: boolean;
  preset: string;
  focus_symbol: string;
  current_bar_index: number;
  total_bars: number;
  current_timestamp_ms: number | null;
  progress_pct: number;
  available_replay_intervals: string[];
  presets: ReplayPresetInfo[];
}

export interface SwitchMarketModeRequest {
  mode: "live" | "replay";
  interval?: string;
  speed_multiplier?: number;
  preset?: "volatile" | "recent" | "start";
  focus_symbol?: string;
  paused?: boolean;
}

export interface ReplayControlRequest {
  action: "pause" | "resume" | "set_speed" | "seek";
  speed_multiplier?: number;
  preset?: "volatile" | "recent" | "start";
  focus_symbol?: string;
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
  risk_control_enabled?: boolean;
  risk_profile?: RiskProfile;
  leverage?: number;
  tp_price_pct?: number | null;
  sl_price_pct?: number | null;
  resume_if_paused?: boolean;
}

export interface AgentConfigUpdateRequest {
  decision_interval_sec?: number;
  thinking_enabled?: boolean;
  risk_control_enabled?: boolean;
  risk_profile?: RiskProfile;
  leverage?: number;
  tp_price_pct?: number | null;
  sl_price_pct?: number | null;
}

export interface PlaceOrderRequest {
  symbol?: string;
  side: "BUY" | "SELL";
  position_side?: PositionSide;
  leverage?: number;
  margin_usdt?: number;
  size_pct?: number;
  notional_usdt?: number;
  qty?: number;
  order_type?: "MARKET" | "LIMIT";
  limit_price?: number;
  reduce_only?: boolean;
  take_profit_price?: number;
  stop_loss_price?: number;
  tp_price_pct?: number;
  sl_price_pct?: number;
}

export type TrainingMode = "sft" | "dpo";
export type TrainingJobStatus = "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED";

export interface StrategyEvalMetrics {
  initial_capital?: number;
  final_equity?: number;
  total_return_pct: number;
  sharpe_ratio: number;
  max_drawdown_pct: number;
  win_rate_pct: number;
  profit_factor: number;
  trade_count: number;
  closed_trade_count?: number;
  decision_count?: number;
  valid_json_rate_pct: number;
  buy_and_hold_delta_pct: number;
  avg_latency_ms?: number;
  action_counts?: { BUY: number; SELL: number; HOLD: number };
}

export interface EvalReportMetrics {
  checkpoint_name?: string;
  symbol?: string;
  timeframe?: string;
  evaluated_at?: string;
  test_window?: {
    num_bars: number;
    decision_stride: number;
    start_iso?: string;
    end_iso?: string;
  };
  summary?: StrategyEvalMetrics;
  strategies?: Record<string, StrategyEvalMetrics>;
  retraining?: {
    mode?: string;
    run_ids?: number[];
    scored_decisions?: number;
    sim_sft_examples?: number;
    sim_dpo_pairs?: number;
    training_loss?: number;
    global_step?: number;
    peak_vram_mb?: number;
  };
}

export interface RetrainRequest {
  version_name: string;
  mode: TrainingMode;
  run_ids: number[];
  base_model_version_id?: number | null;
  replay_ratio?: number;
  max_steps?: number;
  max_train_samples?: number;
  max_val_samples?: number;
  eval_symbol?: string;
  eval_timeframe?: string;
  eval_max_bars?: number;
  eval_stride?: number;
  activate_on_complete?: boolean;
}

export interface TrainingJobOut {
  job_id: string;
  version_name: string;
  mode: TrainingMode;
  status: TrainingJobStatus;
  stage: string;
  progress_pct: number;
  run_ids: number[];
  base_model: string;
  base_adapter_path: string | null;
  model_version_id: number | null;
  started_at: string;
  completed_at: string | null;
  error: string | null;
  logs: string[];
  result_summary: Record<string, unknown> | null;
}

export type AgentLivePhase = "analyzing" | "inferring" | "idle";

export interface AgentLiveStatusEvent {
  run_id: number;
  symbol: string;
  timeframe: string;
  phase: AgentLivePhase;
  is_inferring: boolean;
  model_name?: string | null;
  thinking_enabled?: boolean;
  mark_price?: number | null;
  alpha_signal?: { pl: number; ps: number; pf: number; eb?: number } | null;
  signal_bias?: "BULL" | "BEAR" | "NEUT" | string | null;
  next_cycle_sec?: number;
  started_at_ms?: number;
}

export type WSEventEnvelope =
  | { type: "market.ticker"; ts: number; data: TickerData }
  | { type: "market.kline"; ts: number; data: Candle }
  | { type: "market.orderbook"; ts: number; data: OrderBookSnapshot }
  | { type: "market.mode"; ts: number; data: MarketModeStatus }
  | { type: "sim.order_update"; ts: number; data: OrderOut }
  | { type: "sim.trade"; ts: number; data: TradeOut }
  | { type: "sim.portfolio"; ts: number; data: PortfolioSummary }
  | { type: "agent.decision"; ts: number; data: DecisionOut }
  | { type: "agent.status"; ts: number; data: AgentLiveStatusEvent }
  | { type: "pong"; ts: number; data: Record<string, never> };
