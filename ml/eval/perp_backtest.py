"""Deterministic offline leveraged perpetual backtester (Long + Short, 5x-100x isolated margin).

Standalone in ``ml/`` (zero dependency on ``backend/``). Mirrors the exact isolated-margin
accounting, 0.04% taker fee, 2 bps slippage, 0.4% MMR, wick trigger priority
(LIQUIDATION > STOP_LOSS > TAKE_PROFIT), peak_roe_pct tracking, and no-pyramiding guardrail
of ``backend/app/engine/simulator.py`` and ``guardrails.py``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.alpha.features import extract_alpha_feature_frame
from ml.alpha.lgbm_signal import AlphaSignalPredictor
from ml.eval.backtest import (
    BARS_PER_YEAR,
    parse_decision_json,
    resolve_test_slice_indices,
    run_buy_and_hold_baseline,
)
from ml.features.derivatives import compute_derivatives_df
from ml.features.indicators import compute_indicators_df
from ml.features.state_builder import (
    PERP_SYSTEM_PROMPT,
    build_messages,
    build_perp_trading_state,
)
from ml.models.base import BaseTradingModel
from ml.models.registry import create_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PerpBacktestConfig:
    """Isolated-margin perpetual simulation & guardrail configuration."""

    initial_capital: float = 10_000.0
    fee_rate: float = 0.0004
    slippage_bps: float = 2.0
    mmr: float = 0.004
    default_leverage: int = 25
    risk_managed: bool = True
    risk_profile: str = "BALANCED"
    default_tp_pct: float = 0.40
    default_sl_pct: float = 0.24
    min_size_pct: float = 0.05
    max_size_pct: float = 0.25
    max_margin_pct: float = 0.60
    min_margin_usdt: float = 10.0
    allow_pyramiding: bool = False


class PerpBacktestEngine:
    """Deterministic isolated-margin Long + Short perpetual simulator."""

    def __init__(self, cfg: PerpBacktestConfig | None = None) -> None:
        self.cfg = cfg or PerpBacktestConfig()
        self.cash_usdt = float(self.cfg.initial_capital)
        self.side: str = "FLAT"
        self.qty: float = 0.0
        self.entry_price: float = 0.0
        self.leverage: int = self.cfg.default_leverage
        self.margin_usdt: float = 0.0
        self.liq_price: float = 0.0
        self.tp_price: float | None = None
        self.sl_price: float | None = None
        self.peak_roe_pct: float = 0.0

        self.realized_pnl: float = 0.0
        self.trade_count: int = 0
        self.closed_trade_count: int = 0
        self.long_trades: int = 0
        self.short_trades: int = 0
        self.close_trades: int = 0
        self.liquidations: int = 0
        self.win_count: int = 0
        self.gross_profit: float = 0.0
        self.gross_loss: float = 0.0

        self.bars_in_position: int = 0
        self.last_action: str = "HOLD"
        self.equity_curve: list[float] = []
        self.action_counts: Counter[str] = Counter()
        self.decision_count: int = 0
        self.valid_json_count: int = 0
        self.latencies_ms: list[float] = []
        self.tokens_per_sec_list: list[float] = []

    def unrealized_pnl(self, mark_price: float) -> float:
        if self.side == "FLAT" or self.qty <= 0.0:
            return 0.0
        if self.side == "LONG":
            return (mark_price - self.entry_price) * self.qty
        return (self.entry_price - mark_price) * self.qty

    def roe_pct(self, mark_price: float) -> float:
        if self.side == "FLAT" or self.margin_usdt <= 0.0:
            return 0.0
        return (self.unrealized_pnl(mark_price) / self.margin_usdt) * 100.0

    def total_equity(self, mark_price: float) -> float:
        if self.side == "FLAT":
            return self.cash_usdt
        pos_val = max(0.0, self.margin_usdt + self.unrealized_pnl(mark_price))
        return self.cash_usdt + pos_val

    def _reset_position(self) -> None:
        self.side = "FLAT"
        self.qty = 0.0
        self.entry_price = 0.0
        self.margin_usdt = 0.0
        self.liq_price = 0.0
        self.tp_price = None
        self.sl_price = None
        self.peak_roe_pct = 0.0
        self.bars_in_position = 0

    def _close_at_price(self, exec_price: float, is_liquidation: bool = False) -> float:
        """Close active position at exec_price, update cash/stats, and reset state."""
        if self.side == "FLAT" or self.qty <= 0.0:
            return 0.0
        if is_liquidation:
            rpnl = -self.margin_usdt
            self.realized_pnl += rpnl
            self.closed_trade_count += 1
            self.liquidations += 1
            self.gross_loss += self.margin_usdt
            self._reset_position()
            return rpnl

        slip = self.cfg.slippage_bps / 10_000.0
        fill = exec_price * (1.0 - slip) if self.side == "LONG" else exec_price * (1.0 + slip)
        raw_pnl = (
            (fill - self.entry_price) * self.qty
            if self.side == "LONG"
            else (self.entry_price - fill) * self.qty
        )
        close_fee = self.qty * fill * self.cfg.fee_rate
        net_pnl = raw_pnl - close_fee
        returned = max(0.0, self.margin_usdt + net_pnl)
        self.cash_usdt += returned
        self.realized_pnl += net_pnl
        self.trade_count += 1
        self.closed_trade_count += 1
        self.close_trades += 1
        if net_pnl > 0.0:
            self.win_count += 1
            self.gross_profit += net_pnl
        elif net_pnl < 0.0:
            self.gross_loss += abs(net_pnl)
        self._reset_position()
        return net_pnl

    def check_triggers(self, high: float, low: float) -> str | None:
        """Check intra-bar wick triggers with strict priority: LIQUIDATION > STOP_LOSS > TAKE_PROFIT."""
        if self.side == "FLAT":
            return None
        if self.side == "LONG":
            if low <= self.liq_price:
                self._close_at_price(self.liq_price, is_liquidation=True)
                self.last_action = "LIQUIDATION"
                return "LIQUIDATION"
            if self.sl_price is not None and low <= self.sl_price:
                self._close_at_price(self.sl_price, is_liquidation=False)
                self.last_action = "CLOSE"
                return "STOP_LOSS"
            if self.tp_price is not None and high >= self.tp_price:
                self._close_at_price(self.tp_price, is_liquidation=False)
                self.last_action = "CLOSE"
                return "TAKE_PROFIT"
        else:
            if high >= self.liq_price:
                self._close_at_price(self.liq_price, is_liquidation=True)
                self.last_action = "LIQUIDATION"
                return "LIQUIDATION"
            if self.sl_price is not None and high >= self.sl_price:
                self._close_at_price(self.sl_price, is_liquidation=False)
                self.last_action = "CLOSE"
                return "STOP_LOSS"
            if self.tp_price is not None and low <= self.tp_price:
                self._close_at_price(self.tp_price, is_liquidation=False)
                self.last_action = "CLOSE"
                return "TAKE_PROFIT"
        return None

    def portfolio_snapshot(self, mark_price: float) -> dict[str, Any]:
        eq = self.total_equity(mark_price)
        cash_pct = (self.cash_usdt / eq) if eq > 0 else 1.0
        margin_pct = (self.margin_usdt / eq) if eq > 0 else 0.0
        roe = self.roe_pct(mark_price)
        if self.side != "FLAT":
            self.peak_roe_pct = max(self.peak_roe_pct, roe)
            liq_dist = (
                max(0.0, (mark_price - self.liq_price) / mark_price * 100.0)
                if self.side == "LONG"
                else max(0.0, (self.liq_price - mark_price) / mark_price * 100.0)
            )
        else:
            liq_dist = None
        return {
            "side": self.side,
            "cash_pct": cash_pct,
            "margin_pct": margin_pct,
            "roe_pct": roe,
            "peak_roe_pct": self.peak_roe_pct,
            "leverage": self.leverage if self.side != "FLAT" else self.cfg.default_leverage,
            "liq_dist_pct": liq_dist,
            "bars_in_position": self.bars_in_position,
            "last_action": self.last_action,
        }

    def mark_to_market(self, close: float, high: float | None = None, low: float | None = None) -> float:
        if high is not None and low is not None and self.side != "FLAT":
            self.check_triggers(high, low)
        if self.side != "FLAT":
            self.bars_in_position += 1
            self.peak_roe_pct = max(self.peak_roe_pct, self.roe_pct(close))
        eq = self.total_equity(close)
        self.equity_curve.append(eq)
        return eq

    def apply_decision(
        self,
        price: float,
        action: str,
        size_pct: float = 0.0,
        leverage: int | None = None,
        tp_pct: float | None = None,
        sl_pct: float | None = None,
        high: float | None = None,
        low: float | None = None,
        valid_json: bool = True,
        latency_ms: float | None = None,
        tokens_per_sec: float | None = None,
    ) -> str:
        """Check intra-bar triggers, enforce perp guardrails, execute decision, and record equity."""
        if high is not None and low is not None and self.side != "FLAT":
            self.check_triggers(high, low)

        self.decision_count += 1
        if valid_json:
            self.valid_json_count += 1
        if latency_ms is not None:
            self.latencies_ms.append(float(latency_ms))
        if tokens_per_sec is not None and tokens_per_sec > 0.0:
            self.tokens_per_sec_list.append(float(tokens_per_sec))

        cfg = self.cfg
        raw_act = action.upper() if valid_json else "HOLD"
        if raw_act == "BUY":
            act = "OPEN_LONG"
        elif raw_act == "SELL":
            act = "CLOSE" if self.side == "LONG" else "OPEN_SHORT"
        elif raw_act in ("OPEN_LONG", "OPEN_SHORT", "CLOSE", "HOLD"):
            act = raw_act
        else:
            act = "HOLD"

        # Opposite-side signal while in position translates cleanly to CLOSE (flip step 1)
        if self.side == "LONG" and act == "OPEN_SHORT" or self.side == "SHORT" and act == "OPEN_LONG":
            act = "CLOSE"

        # Anti-pyramiding guardrail: never repeat same-side open when allow_pyramiding=False
        if not cfg.allow_pyramiding and (
            (self.side == "LONG" and act == "OPEN_LONG")
            or (self.side == "SHORT" and act == "OPEN_SHORT")
        ):
            act = "HOLD"

        executed = "HOLD"
        if act == "CLOSE":
            if self.side != "FLAT":
                self._close_at_price(price, is_liquidation=False)
                executed = "CLOSE"
        elif act in ("OPEN_LONG", "OPEN_SHORT") and self.side == "FLAT":
            eq = self.total_equity(price)
            clamped_size = max(cfg.min_size_pct, min(cfg.max_size_pct, float(size_pct or 0.25)))
            margin = min(self.cash_usdt * clamped_size, eq * cfg.max_margin_pct, self.cash_usdt)
            if margin >= cfg.min_margin_usdt:
                eff_lev = cfg.default_leverage if cfg.risk_managed else int(max(5, min(100, leverage or cfg.default_leverage)))
                slip = cfg.slippage_bps / 10_000.0
                fill = price * (1.0 + slip) if act == "OPEN_LONG" else price * (1.0 - slip)
                notional = margin * eff_lev
                open_fee = notional * cfg.fee_rate
                net_margin = margin - open_fee
                if net_margin > 1.0:
                    self.cash_usdt = max(0.0, self.cash_usdt - margin)
                    self.side = "LONG" if act == "OPEN_LONG" else "SHORT"
                    self.leverage = eff_lev
                    self.margin_usdt = net_margin
                    self.entry_price = fill
                    self.qty = (net_margin * eff_lev) / fill
                    self.liq_price = (
                        fill * (1.0 - 1.0 / eff_lev + cfg.mmr)
                        if self.side == "LONG"
                        else fill * (1.0 + 1.0 / eff_lev - cfg.mmr)
                    )
                    eff_tp = cfg.default_tp_pct if cfg.risk_managed else tp_pct
                    eff_sl = cfg.default_sl_pct if cfg.risk_managed else sl_pct
                    if eff_tp and eff_tp > 0:
                        self.tp_price = (
                            fill * (1.0 + eff_tp / 100.0)
                            if self.side == "LONG"
                            else fill * (1.0 - eff_tp / 100.0)
                        )
                    if eff_sl and eff_sl > 0:
                        self.sl_price = (
                            fill * (1.0 - eff_sl / 100.0)
                            if self.side == "LONG"
                            else fill * (1.0 + eff_sl / 100.0)
                        )
                    self.peak_roe_pct = 0.0
                    self.bars_in_position = 0
                    self.trade_count += 1
                    if self.side == "LONG":
                        self.long_trades += 1
                    else:
                        self.short_trades += 1
                    executed = act

        if self.side != "FLAT" and executed == "HOLD":
            self.bars_in_position += 1
            self.peak_roe_pct = max(self.peak_roe_pct, self.roe_pct(price))

        self.last_action = executed
        self.action_counts[executed] += 1
        self.equity_curve.append(self.total_equity(price))
        return executed


def compute_perp_metrics(
    engine: PerpBacktestEngine,
    timeframe: str,
    buy_and_hold_return_pct: float | None = None,
) -> dict[str, Any]:
    """Compute standardized ModelModal-compatible metrics + leveraged perpetual breakdown."""
    initial = engine.cfg.initial_capital
    curve = engine.equity_curve
    final_equity = float(curve[-1]) if curve else initial
    total_return_pct = ((final_equity - initial) / initial) * 100.0 if initial > 0 else 0.0

    max_dd_pct = 0.0
    if curve:
        arr = np.asarray(curve, dtype=np.float64)
        peaks = np.maximum.accumulate(arr)
        drawdowns = np.where(peaks > 0.0, (peaks - arr) / peaks, 0.0)
        max_dd_pct = float(np.max(drawdowns)) * 100.0

    sharpe = 0.0
    if len(curve) >= 3:
        arr = np.asarray(curve, dtype=np.float64)
        prev = arr[:-1]
        rets = np.where(prev > 0.0, (arr[1:] - prev) / prev, 0.0)
        std = float(np.std(rets, ddof=1))
        if std > 1e-12:
            bars_yr = BARS_PER_YEAR.get(timeframe, 105_120.0)
            sharpe = float((np.mean(rets) / std) * math.sqrt(bars_yr))

    win_rate_pct = (
        (engine.win_count / engine.closed_trade_count) * 100.0
        if engine.closed_trade_count > 0
        else 0.0
    )
    if engine.gross_loss > 1e-12:
        profit_factor = engine.gross_profit / engine.gross_loss
    elif engine.gross_profit > 1e-12:
        profit_factor = 99.99
    else:
        profit_factor = 0.0

    valid_json_rate_pct = (
        (engine.valid_json_count / engine.decision_count) * 100.0
        if engine.decision_count > 0
        else 100.0
    )
    avg_latency_ms = float(np.mean(engine.latencies_ms)) if engine.latencies_ms else 0.0
    avg_tps = float(np.mean(engine.tokens_per_sec_list)) if engine.tokens_per_sec_list else 0.0
    bh_delta = (
        round(total_return_pct - buy_and_hold_return_pct, 4)
        if buy_and_hold_return_pct is not None
        else 0.0
    )

    return {
        "initial_capital": round(initial, 2),
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(total_return_pct, 4),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "win_rate_pct": round(win_rate_pct, 2),
        "profit_factor": round(profit_factor, 4),
        "trade_count": int(engine.trade_count),
        "closed_trade_count": int(engine.closed_trade_count),
        "long_trades": int(engine.long_trades),
        "short_trades": int(engine.short_trades),
        "close_trades": int(engine.close_trades),
        "liquidations": int(engine.liquidations),
        "decision_count": int(engine.decision_count),
        "valid_json_rate_pct": round(valid_json_rate_pct, 2),
        "buy_and_hold_delta_pct": bh_delta,
        "avg_latency_ms": round(avg_latency_ms, 2),
        "avg_tokens_per_sec": round(avg_tps, 1),
        "action_counts": {
            "OPEN_LONG": int(engine.action_counts.get("OPEN_LONG", 0)),
            "OPEN_SHORT": int(engine.action_counts.get("OPEN_SHORT", 0)),
            "CLOSE": int(engine.action_counts.get("CLOSE", 0)),
            "HOLD": int(engine.action_counts.get("HOLD", 0)),
        },
    }


def _row_to_perp_state(
    full_df: pd.DataFrame,
    idx: int,
    symbol: str,
    timeframe: str,
    portfolio: dict[str, Any],
    alpha_signal: dict[str, float],
    cfg: PerpBacktestConfig,
) -> dict[str, Any]:
    row = full_df.iloc[idx]
    pre_features = {
        "price": float(row["close"]),
        "returns_pct": {
            "1bar": float(row["ret_1"]),
            "3bar": float(row["ret_3"]),
            "12bar": float(row["ret_12"]),
        },
        "indicators": {
            "ema_9_dist_pct": float(row["ema_9_dist_pct"]),
            "ema_21_dist_pct": float(row["ema_21_dist_pct"]),
            "rsi_14": float(row["rsi_14"]),
            "atr_14_pct": float(row["atr_14_pct"]),
            "bb_pos": float(row["bb_pos"]),
            "vol_zscore_20": float(row["vol_zscore_20"]),
        },
    }
    deriv = {
        "oi5": float(row["oi_chg_5m_pct"]),
        "oi15": float(row["oi_chg_15m_pct"]),
        "fnd": float(row["funding_bps"]),
        "bas": float(row["basis_bps"]),
        "cvd": float(row["cvd_3bar_z"]),
        "wrd": float(row["whale_retail_div"]),
        "db1": float(row["depth_imb_1pct"]),
        "la": float(row["liq_above_pct"]),
        "lb": float(row["liq_below_pct"]),
        "ls": float(row["liq_skew"]),
        "htf": round(float(row["htf_trend"])),
    }
    risk_cfg = {
        "managed": cfg.risk_managed,
        "profile": cfg.risk_profile,
        "leverage": cfg.default_leverage,
    }
    return build_perp_trading_state(
        symbol=symbol,
        timeframe=timeframe,
        portfolio=portfolio,
        risk_config=risk_cfg,
        derivatives=deriv,
        alpha_signal=alpha_signal,
        current_price=float(row["close"]),
        precomputed_features=pre_features,
    )


def run_lgbm_alpha_baseline(
    full_df: pd.DataFrame,
    alpha_preds: pd.DataFrame,
    test_start_idx: int,
    test_end_idx: int,
    timeframe: str,
    buy_and_hold_return_pct: float,
    cfg: PerpBacktestConfig | None = None,
) -> dict[str, Any]:
    """Rule-based LightGBM alpha baseline trading directly on calibrated p_long / p_short."""
    config = cfg or PerpBacktestConfig()
    engine = PerpBacktestEngine(config)

    closes = full_df["close"].to_numpy(dtype=np.float64)
    highs = full_df["high"].to_numpy(dtype=np.float64)
    lows = full_df["low"].to_numpy(dtype=np.float64)
    pl = alpha_preds["p_long"].to_numpy(dtype=np.float64)
    ps = alpha_preds["p_short"].to_numpy(dtype=np.float64)

    for idx in range(test_start_idx, test_end_idx):
        c, h, lo = float(closes[idx]), float(highs[idx]), float(lows[idx])
        p_l, p_s = float(pl[idx]), float(ps[idx])
        action = "HOLD"
        size_pct = 0.0

        if engine.side == "FLAT":
            if (p_l - p_s) >= 0.012 and p_l >= 0.36:
                action, size_pct = "OPEN_LONG", 0.25
            elif (p_s - p_l) >= 0.012 and p_s >= 0.36:
                action, size_pct = "OPEN_SHORT", 0.25
        else:
            roe = engine.roe_pct(c)
            if (
                roe >= 8.0
                or (engine.peak_roe_pct >= 6.0 and roe <= engine.peak_roe_pct * 0.65)
                or (engine.side == "LONG" and (p_s - p_l) >= 0.015 and roe < 2.0)
                or (engine.side == "SHORT" and (p_l - p_s) >= 0.015 and roe < 2.0)
            ):
                action, size_pct = "CLOSE", 1.0

        engine.apply_decision(price=c, high=h, low=lo, action=action, size_pct=size_pct, valid_json=True)

    return compute_perp_metrics(engine, timeframe=timeframe, buy_and_hold_return_pct=buy_and_hold_return_pct)


def run_perp_llm_backtest(
    model: BaseTradingModel,
    full_df: pd.DataFrame,
    alpha_preds: pd.DataFrame | None,
    symbol: str,
    timeframe: str,
    test_start_idx: int,
    test_end_idx: int,
    buy_and_hold_return_pct: float,
    cfg: PerpBacktestConfig | None = None,
    decision_stride: int = 1,
    enable_thinking: bool = False,
    max_new_tokens: int = 96,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run a BaseTradingModel sequentially on the held-out perp test slice."""
    config = cfg or PerpBacktestConfig()
    engine = PerpBacktestEngine(config)
    stride = max(1, int(decision_stride))

    closes = full_df["close"].to_numpy(dtype=np.float64)
    highs = full_df["high"].to_numpy(dtype=np.float64)
    lows = full_df["low"].to_numpy(dtype=np.float64)

    total_bars = max(0, test_end_idx - test_start_idx)
    planned = max(1, (total_bars + stride - 1) // stride)
    done = 0

    for offset, idx in enumerate(range(test_start_idx, test_end_idx)):
        c, h, lo = float(closes[idx]), float(highs[idx]), float(lows[idx])
        if offset % stride != 0:
            engine.mark_to_market(close=c, high=h, low=lo)
            continue

        # Check intra-bar triggers before snapshot so LLM sees accurate post-wick state
        if engine.side != "FLAT":
            engine.check_triggers(h, lo)

        portfolio = engine.portfolio_snapshot(c)
        if alpha_preds is not None:
            a_row = alpha_preds.iloc[idx]
            alpha_sig = {
                "pl": float(a_row["p_long"]),
                "ps": float(a_row["p_short"]),
                "pf": float(a_row["p_flat"]),
                "eb": float(a_row["edge_bps"]),
            }
        else:
            alpha_sig = {"pl": 0.33, "ps": 0.33, "pf": 0.34, "eb": 0.0}

        state = _row_to_perp_state(full_df, idx, symbol, timeframe, portfolio, alpha_sig, config)
        msgs = build_messages(state, system_prompt=PERP_SYSTEM_PROMPT)
        out = model.predict(msgs, enable_thinking=enable_thinking, max_new_tokens=max_new_tokens)
        parsed, valid_json, _ = parse_decision_json(out.content_text)

        if valid_json and parsed is not None:
            engine.apply_decision(
                price=c,
                action=parsed["action"],
                size_pct=parsed["size_pct"],
                leverage=parsed.get("leverage"),
                tp_pct=parsed.get("tp_pct"),
                sl_pct=parsed.get("sl_pct"),
                valid_json=True,
                latency_ms=out.latency_ms,
                tokens_per_sec=out.tokens_per_sec,
            )
        else:
            engine.apply_decision(
                price=c,
                action="HOLD",
                size_pct=0.0,
                valid_json=False,
                latency_ms=out.latency_ms,
                tokens_per_sec=out.tokens_per_sec,
            )

        done += 1
        if progress_callback is not None and (done % 25 == 0 or done == planned):
            progress_callback(done, planned)

    return compute_perp_metrics(engine, timeframe=timeframe, buy_and_hold_return_pct=buy_and_hold_return_pct)


def evaluate_perp_checkpoint(
    parquet_path: Path,
    symbol: str,
    timeframe: str,
    checkpoint_name: str,
    base_model: str,
    adapter_path: Path | None,
    output_report_path: Path,
    alpha_model_dir: Path | None = Path("artifacts/alpha/lgbm_perp_v1"),
    cfg: PerpBacktestConfig | None = None,
    max_eval_bars: int = 360,
    decision_stride: int = 2,
    enable_thinking: bool = False,
    skip_base_model: bool = False,
) -> dict[str, Any]:
    """Compare leveraged LoRA checkpoint against LightGBM baseline, Base LLM, and Buy & Hold."""
    raw_df = (
        pd.read_parquet(parquet_path)
        .drop_duplicates(subset=["open_time_ms"], keep="last")
        .sort_values("open_time_ms", ascending=True)
        .reset_index(drop=True)
    )
    ind_df = compute_indicators_df(raw_df)
    full_df = compute_derivatives_df(ind_df, timeframe=timeframe)
    if "open_time_ms" in raw_df.columns:
        full_df["open_time_ms"] = raw_df["open_time_ms"].to_numpy(dtype=np.int64)

    test_start_idx, test_end_idx = resolve_test_slice_indices(
        full_df, test_start_ms=None, test_ratio=0.15, max_eval_bars=max_eval_bars
    )
    eval_start_ms = int(full_df["open_time_ms"].iloc[test_start_idx])
    eval_end_ms = int(full_df["open_time_ms"].iloc[test_end_idx - 1])

    config = cfg or PerpBacktestConfig()
    bh_metrics = run_buy_and_hold_baseline(full_df, test_start_idx, test_end_idx, timeframe=timeframe)
    bh_ret = float(bh_metrics["total_return_pct"])

    alpha_preds: pd.DataFrame | None = None
    strategies: dict[str, dict[str, Any]] = {"buy_and_hold": bh_metrics}

    if alpha_model_dir is not None and (Path(alpha_model_dir) / "model.txt").exists():
        predictor = AlphaSignalPredictor(alpha_model_dir)
        if predictor.load():
            feat_df = extract_alpha_feature_frame(full_df, timeframe=timeframe, precomputed=True)
            alpha_preds = predictor.predict_df(feat_df)
            strategies["lgbm_alpha_baseline"] = run_lgbm_alpha_baseline(
                full_df=full_df,
                alpha_preds=alpha_preds,
                test_start_idx=test_start_idx,
                test_end_idx=test_end_idx,
                timeframe=timeframe,
                buy_and_hold_return_pct=bh_ret,
                cfg=config,
            )

    if not skip_base_model:
        logger.info("Running Base Model (%s) perp backtest...", base_model)
        base_m = create_model(base_model)
        base_m.load(base_model=base_model, adapter_path=None)
        try:
            strategies["base_model"] = run_perp_llm_backtest(
                model=base_m,
                full_df=full_df,
                alpha_preds=alpha_preds,
                symbol=symbol,
                timeframe=timeframe,
                test_start_idx=test_start_idx,
                test_end_idx=test_end_idx,
                buy_and_hold_return_pct=bh_ret,
                cfg=config,
                decision_stride=decision_stride,
                enable_thinking=enable_thinking,
            )
        finally:
            base_m.unload()

    if adapter_path is not None:
        logger.info("Running Leveraged LoRA (%s) perp backtest...", checkpoint_name)
        ft_m = create_model(base_model)
        ft_m.load(base_model=base_model, adapter_path=str(adapter_path))
        try:
            strategies[checkpoint_name] = run_perp_llm_backtest(
                model=ft_m,
                full_df=full_df,
                alpha_preds=alpha_preds,
                symbol=symbol,
                timeframe=timeframe,
                test_start_idx=test_start_idx,
                test_end_idx=test_end_idx,
                buy_and_hold_return_pct=bh_ret,
                cfg=config,
                decision_stride=decision_stride,
                enable_thinking=enable_thinking,
                progress_callback=lambda done, tot: logger.info(
                    "%s progress: %d/%d decisions", checkpoint_name, done, tot
                ),
            )
        finally:
            ft_m.unload()

    primary = strategies.get(checkpoint_name, strategies.get("lgbm_alpha_baseline", bh_metrics))
    report = {
        "evaluation_mode": "perp",
        "checkpoint_name": checkpoint_name,
        "base_model": base_model,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "symbol": symbol.upper(),
        "timeframe": timeframe,
        "parquet_path": str(parquet_path),
        "test_window": {
            "start_idx": test_start_idx,
            "end_idx": test_end_idx,
            "num_bars": test_end_idx - test_start_idx,
            "decision_stride": decision_stride,
            "start_ms": eval_start_ms,
            "end_ms": eval_end_ms,
            "start_iso": datetime.fromtimestamp(eval_start_ms / 1000, tz=UTC).isoformat(),
            "end_iso": datetime.fromtimestamp(eval_end_ms / 1000, tz=UTC).isoformat(),
        },
        "summary": primary,
        "strategies": strategies,
        "evaluated_at": datetime.now(UTC).isoformat(),
    }
    output_report_path.parent.mkdir(parents=True, exist_ok=True)
    output_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved perp evaluation report to %s", output_report_path)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline leveraged perpetual backtest evaluator.")
    parser.add_argument("--parquet", type=Path, default=Path("data/futures/BTCUSDT_5m.parquet"))
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--timeframe", type=str, default="5m")
    parser.add_argument("--checkpoint-name", type=str, default="qwen3-0.6b-perp-dpo-v1")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter-path", type=Path, default=Path("artifacts/adapters/qwen3-0.6b-perp-dpo-v1"))
    parser.add_argument("--alpha-model-dir", type=Path, default=Path("artifacts/alpha/lgbm_perp_v1"))
    parser.add_argument("--output-report", type=Path, default=Path("artifacts/eval_reports/qwen3-0.6b-perp-dpo-v1.json"))
    parser.add_argument("--max-eval-bars", type=int, default=360)
    parser.add_argument("--decision-stride", type=int, default=2)
    parser.add_argument("--leverage", type=int, default=25)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--skip-base-model", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = PerpBacktestConfig(default_leverage=args.leverage)
    report = evaluate_perp_checkpoint(
        parquet_path=args.parquet,
        symbol=args.symbol,
        timeframe=args.timeframe,
        checkpoint_name=args.checkpoint_name,
        base_model=args.base_model,
        adapter_path=args.adapter_path if args.adapter_path.exists() else None,
        output_report_path=args.output_report,
        alpha_model_dir=args.alpha_model_dir,
        cfg=cfg,
        max_eval_bars=args.max_eval_bars,
        decision_stride=args.decision_stride,
        enable_thinking=args.enable_thinking,
        skip_base_model=args.skip_base_model,
    )
    print(json.dumps(report["strategies"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
