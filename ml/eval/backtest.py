"""Deterministic offline spot backtester comparing LoRA checkpoints against baselines.

Standalone in ``ml/`` (zero dependency on ``backend/``). Replicates the exact
spot-only fee, slippage, weighted-average entry, realized/unrealized PnL, and
guardrail rules of ``backend/app/engine/simulator.py`` and ``guardrails.py``.

Compares four strategies on the exact same held-out chronological test slice:
1. Fine-tuned LoRA checkpoint (e.g., ``qwen3-0.6b-sft-v1``)
2. Untrained Base Model (``Qwen/Qwen3-0.6B`` zero-shot)
3. Buy & Hold
4. Simple Rule Baseline (EMA 9/21 Crossover)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.data.build_sft_dataset import _build_state_at_index
from ml.features.indicators import _causal_ema, compute_indicators_df
from ml.features.state_builder import SPOT_SYSTEM_PROMPT, build_messages
from ml.models.base import BaseTradingModel
from ml.models.registry import create_model

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)

BARS_PER_YEAR: dict[str, float] = {
    "1m": 525_600.0,
    "3m": 175_200.0,
    "5m": 105_120.0,
    "15m": 35_040.0,
    "30m": 17_520.0,
    "1h": 8_760.0,
    "4h": 2_190.0,
    "1d": 365.0,
}


@dataclass(frozen=True)
class BacktestConfig:
    """Deterministic simulation & guardrail parameters matching PaperSimulator defaults."""

    initial_capital: float = 10_000.0
    fee_rate: float = 0.001
    slippage_bps: float = 5.0
    half_spread_bps: float = 1.0
    min_size_pct: float = 0.10
    max_size_pct: float = 0.50
    max_position_pct: float = 0.90
    min_order_usdt: float = 10.0
    cooldown_bars: int = 1
    recent_bars: int = 3


def extract_json_object(raw_text: str) -> str | None:
    """Extract the first balanced JSON object after stripping optional <think> / code fences."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    if not cleaned:
        return None
    fence_match = _CODE_FENCE_RE.search(cleaned)
    candidate = fence_match.group(1).strip() if fence_match else cleaned

    start = candidate.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(candidate)):
        ch = candidate[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return candidate[start : idx + 1]
    return None


def parse_decision_json(raw_output: str) -> tuple[dict[str, Any] | None, bool, str | None]:
    """Validate strict trading decision JSON output matching docs/ML_PIPELINE.md."""
    json_str = extract_json_object(raw_output)
    if json_str is None:
        return None, False, "no_json_object_found"

    try:
        payload = json.loads(json_str)
    except json.JSONDecodeError as exc:
        return None, False, f"json_decode_error: {exc.msg}"

    if not isinstance(payload, dict):
        return None, False, "json_root_not_object"

    action_raw = payload.get("action")
    if not isinstance(action_raw, str):
        return None, False, "missing_action"
    action = action_raw.strip().upper()
    if action not in ("BUY", "SELL", "HOLD", "OPEN_LONG", "OPEN_SHORT", "CLOSE"):
        return None, False, f"invalid_action: {action}"

    try:
        size_pct = float(payload.get("size_pct", 0.0))
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        return None, False, "non_numeric_size_or_confidence"

    if not (math.isfinite(size_pct) and math.isfinite(confidence)):
        return None, False, "non_finite_numeric_field"
    if not (0.0 <= size_pct <= 1.0):
        return None, False, "size_pct_out_of_range"
    if not (0.0 <= confidence <= 1.0):
        return None, False, "confidence_out_of_range"

    reason = str(payload.get("reason", "")).strip() or "No reason provided"
    result: dict[str, Any] = {
        "action": action,
        "size_pct": size_pct,
        "confidence": confidence,
        "reason": reason,
    }
    if payload.get("leverage") is not None:
        try:
            lev = round(float(payload["leverage"]))
            if 1 <= lev <= 100:
                result["leverage"] = lev
        except (TypeError, ValueError):
            pass
    for key in ("tp_pct", "sl_pct"):
        if payload.get(key) is not None:
            try:
                val = float(payload[key])
                if math.isfinite(val) and val >= 0.0:
                    result[key] = val
            except (TypeError, ValueError):
                pass
    return result, True, None


class SpotBacktestEngine:
    """Deterministic long-only spot paper-trading simulator for offline evaluation."""

    def __init__(self, cfg: BacktestConfig | None = None) -> None:
        self.cfg = cfg or BacktestConfig()
        self.cash_usdt = float(self.cfg.initial_capital)
        self.pos_qty = 0.0
        self.avg_entry_price = 0.0
        self.realized_pnl = 0.0

        self.trade_count = 0
        self.closed_trade_count = 0
        self.win_count = 0
        self.gross_profit = 0.0
        self.gross_loss = 0.0

        self.bars_in_position = 0
        self.bars_since_last_trade = self.cfg.cooldown_bars + 1
        self.last_action = "HOLD"
        self.last_trade_action: str | None = None

        self.equity_curve: list[float] = []
        self.action_counts: Counter[str] = Counter()
        self.decision_count = 0
        self.valid_json_count = 0
        self.latencies_ms: list[float] = []

    def portfolio_snapshot(self, mark_price: float) -> dict[str, Any]:
        """Return compact portfolio state dict matching live runner / state_builder."""
        holdings = self.pos_qty * mark_price
        equity = self.cash_usdt + holdings
        cash_pct = (self.cash_usdt / equity) if equity > 0 else 1.0
        pos_pct = (holdings / equity) if equity > 0 else 0.0
        cost_basis = self.pos_qty * self.avg_entry_price
        upnl_pct = ((holdings - cost_basis) / cost_basis * 100.0) if cost_basis > 0 else 0.0
        return {
            "cash_pct": cash_pct,
            "position_pct": pos_pct,
            "unrealized_pnl_pct": upnl_pct,
            "bars_in_position": self.bars_in_position,
            "last_action": self.last_action,
        }

    def mark_to_market(self, mark_price: float) -> float:
        """Record equity at ``mark_price`` without placing an order."""
        equity = self.cash_usdt + (self.pos_qty * mark_price)
        self.equity_curve.append(equity)
        self.bars_since_last_trade += 1
        self.bars_in_position = (self.bars_in_position + 1) if self.pos_qty > 0 else 0
        return equity

    def apply_decision(
        self,
        price: float,
        action: str,
        size_pct: float,
        valid_json: bool = True,
        latency_ms: float | None = None,
    ) -> str:
        """Enforce guardrails, simulate market execution, and record equity."""
        self.decision_count += 1
        if valid_json:
            self.valid_json_count += 1
        if latency_ms is not None:
            self.latencies_ms.append(float(latency_ms))

        cfg = self.cfg
        raw_act = action.upper() if valid_json else "HOLD"
        if raw_act == "OPEN_LONG":
            act = "BUY"
        elif raw_act in ("OPEN_SHORT", "CLOSE"):
            act = "SELL"
        else:
            act = raw_act
        executed = "HOLD"

        holdings = self.pos_qty * price
        equity = self.cash_usdt + holdings
        pos_pct = (holdings / equity) if equity > 0 else 0.0

        # Cooldown check for flips
        if (
            act in ("BUY", "SELL")
            and cfg.cooldown_bars > 0
            and self.last_trade_action in ("BUY", "SELL")
            and act != self.last_trade_action
            and self.bars_since_last_trade < cfg.cooldown_bars
        ):
            act = "HOLD"

        if act == "BUY":
            clamped = max(cfg.min_size_pct, min(cfg.max_size_pct, float(size_pct)))
            if pos_pct < cfg.max_position_pct - 1e-9 and self.cash_usdt >= cfg.min_order_usdt:
                max_add = max(0.0, equity * cfg.max_position_pct - holdings)
                notional = min(self.cash_usdt * clamped, max_add, self.cash_usdt)
                if notional >= cfg.min_order_usdt:
                    ask = price * (1.0 + cfg.half_spread_bps / 10_000.0)
                    fill_price = ask * (1.0 + cfg.slippage_bps / 10_000.0)
                    fee = notional * cfg.fee_rate
                    qty = (notional - fee) / fill_price
                    new_qty = self.pos_qty + qty
                    self.avg_entry_price = (
                        (self.pos_qty * self.avg_entry_price) + (qty * fill_price)
                    ) / new_qty
                    self.pos_qty = new_qty
                    self.cash_usdt = max(0.0, self.cash_usdt - notional)
                    self.trade_count += 1
                    self.last_trade_action = "BUY"
                    self.bars_since_last_trade = 0
                    executed = "BUY"
        elif act == "SELL":
            clamped = max(cfg.min_size_pct, min(cfg.max_size_pct, float(size_pct)))
            if self.pos_qty > 0.0:
                sell_notional = self.pos_qty * clamped * price
                full_notional = self.pos_qty * price
                if full_notional >= cfg.min_order_usdt:
                    if sell_notional < cfg.min_order_usdt:
                        clamped = min(1.0, cfg.min_order_usdt / full_notional)
                    sell_qty = min(self.pos_qty, self.pos_qty * clamped)
                    bid = price * (1.0 - cfg.half_spread_bps / 10_000.0)
                    fill_price = bid * (1.0 - cfg.slippage_bps / 10_000.0)
                    gross = sell_qty * fill_price
                    fee = gross * cfg.fee_rate
                    rpnl = (fill_price - self.avg_entry_price) * sell_qty - fee
                    self.cash_usdt += gross - fee
                    self.realized_pnl += rpnl
                    self.trade_count += 1
                    self.closed_trade_count += 1
                    if rpnl > 0:
                        self.win_count += 1
                        self.gross_profit += rpnl
                    elif rpnl < 0:
                        self.gross_loss += abs(rpnl)
                    remaining = self.pos_qty - sell_qty
                    if remaining <= 1e-12:
                        self.pos_qty = 0.0
                        self.avg_entry_price = 0.0
                    else:
                        self.pos_qty = remaining
                    self.last_trade_action = "SELL"
                    self.bars_since_last_trade = 0
                    executed = "SELL"

        if executed == "HOLD":
            self.bars_since_last_trade += 1
        self.last_action = executed
        self.action_counts[executed] += 1
        self.bars_in_position = (self.bars_in_position + 1) if self.pos_qty > 0 else 0
        self.equity_curve.append(self.cash_usdt + self.pos_qty * price)
        return executed


def compute_metrics(
    engine: SpotBacktestEngine,
    timeframe: str,
    buy_and_hold_return_pct: float | None = None,
) -> dict[str, Any]:
    """Compute standardized strategy evaluation metrics from a completed backtest engine."""
    initial = engine.cfg.initial_capital
    curve = engine.equity_curve
    final_equity = float(curve[-1]) if curve else initial
    total_return_pct = ((final_equity - initial) / initial) * 100.0 if initial > 0 else 0.0

    # Max drawdown %
    max_dd_pct = 0.0
    if curve:
        arr = np.asarray(curve, dtype=np.float64)
        peaks = np.maximum.accumulate(arr)
        drawdowns = np.where(peaks > 0.0, (peaks - arr) / peaks, 0.0)
        max_dd_pct = float(np.max(drawdowns)) * 100.0

    # Annualized Sharpe ratio
    sharpe = 0.0
    if len(curve) >= 3:
        arr = np.asarray(curve, dtype=np.float64)
        prev = arr[:-1]
        rets = np.where(prev > 0.0, (arr[1:] - prev) / prev, 0.0)
        std = float(np.std(rets, ddof=1))
        if std > 1e-12:
            bars_yr = BARS_PER_YEAR.get(timeframe, 35_040.0)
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
    avg_latency_ms = (
        float(np.mean(engine.latencies_ms)) if engine.latencies_ms else 0.0
    )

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
        "decision_count": int(engine.decision_count),
        "valid_json_rate_pct": round(valid_json_rate_pct, 2),
        "buy_and_hold_delta_pct": bh_delta,
        "avg_latency_ms": round(avg_latency_ms, 2),
        "action_counts": {
            "BUY": int(engine.action_counts.get("BUY", 0)),
            "SELL": int(engine.action_counts.get("SELL", 0)),
            "HOLD": int(engine.action_counts.get("HOLD", 0)),
        },
    }


def run_buy_and_hold_baseline(
    ind_df: pd.DataFrame,
    test_start_idx: int,
    test_end_idx: int,
    timeframe: str,
    cfg: BacktestConfig | None = None,
) -> dict[str, Any]:
    """Simulate Buy & Hold with identical initial capital, spread, slippage, and fee."""
    config = cfg or BacktestConfig()
    engine = SpotBacktestEngine(config)
    closes = ind_df["close"].to_numpy(dtype=np.float64)
    if test_end_idx <= test_start_idx:
        return compute_metrics(engine, timeframe=timeframe, buy_and_hold_return_pct=0.0)

    first_price = float(closes[test_start_idx])
    ask = first_price * (1.0 + config.half_spread_bps / 10_000.0)
    fill_price = ask * (1.0 + config.slippage_bps / 10_000.0)
    fee = engine.cash_usdt * config.fee_rate
    engine.pos_qty = (engine.cash_usdt - fee) / fill_price
    engine.avg_entry_price = fill_price
    engine.cash_usdt = 0.0
    engine.trade_count = 1
    engine.action_counts["BUY"] = 1
    engine.decision_count = 1
    engine.valid_json_count = 1

    for idx in range(test_start_idx, test_end_idx):
        engine.mark_to_market(float(closes[idx]))

    metrics = compute_metrics(engine, timeframe=timeframe, buy_and_hold_return_pct=None)
    metrics["buy_and_hold_delta_pct"] = 0.0
    return metrics


def run_ema_crossover_baseline(
    ind_df: pd.DataFrame,
    test_start_idx: int,
    test_end_idx: int,
    timeframe: str,
    buy_and_hold_return_pct: float,
    cfg: BacktestConfig | None = None,
) -> dict[str, Any]:
    """Simple causal EMA(9)/EMA(21) crossover baseline under identical spot guardrails."""
    config = cfg or BacktestConfig()
    engine = SpotBacktestEngine(config)

    closes = ind_df["close"]
    ema_fast = _causal_ema(closes, 9).to_numpy(dtype=np.float64)
    ema_slow = _causal_ema(closes, 21).to_numpy(dtype=np.float64)
    close_arr = closes.to_numpy(dtype=np.float64)

    for idx in range(test_start_idx, test_end_idx):
        price = float(close_arr[idx])
        if idx == 0:
            engine.apply_decision(price, "HOLD", 0.0, valid_json=True)
            continue

        crossed_up = ema_fast[idx] > ema_slow[idx] and ema_fast[idx - 1] <= ema_slow[idx - 1]
        crossed_down = ema_fast[idx] < ema_slow[idx] and ema_fast[idx - 1] >= ema_slow[idx - 1]

        if crossed_up:
            engine.apply_decision(price, "BUY", 0.50, valid_json=True)
        elif crossed_down:
            engine.apply_decision(price, "SELL", 0.50, valid_json=True)
        else:
            engine.apply_decision(price, "HOLD", 0.0, valid_json=True)

    return compute_metrics(
        engine,
        timeframe=timeframe,
        buy_and_hold_return_pct=buy_and_hold_return_pct,
    )


def run_llm_backtest(
    model: BaseTradingModel,
    ind_df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    test_start_idx: int,
    test_end_idx: int,
    buy_and_hold_return_pct: float,
    cfg: BacktestConfig | None = None,
    decision_stride: int = 1,
    enable_thinking: bool = False,
    max_new_tokens: int = 96,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run a BaseTradingModel sequentially over the held-out chronological test slice."""
    config = cfg or BacktestConfig()
    engine = SpotBacktestEngine(config)
    stride = max(1, int(decision_stride))
    closes = ind_df["close"].to_numpy(dtype=np.float64)

    total_bars = max(0, test_end_idx - test_start_idx)
    decisions_planned = max(1, (total_bars + stride - 1) // stride)
    decisions_done = 0

    for offset, idx in enumerate(range(test_start_idx, test_end_idx)):
        price = float(closes[idx])
        if offset % stride != 0:
            engine.mark_to_market(price)
            continue

        portfolio_state = engine.portfolio_snapshot(price)
        state = _build_state_at_index(
            ind_df=ind_df,
            idx=idx,
            symbol=symbol,
            timeframe=timeframe,
            portfolio_state=portfolio_state,
            recent_bars=config.recent_bars,
        )
        messages = build_messages(state, system_prompt=SPOT_SYSTEM_PROMPT)
        out = model.predict(
            messages,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
        )
        parsed, valid_json, _ = parse_decision_json(out.content_text)
        if valid_json and parsed is not None:
            engine.apply_decision(
                price=price,
                action=parsed["action"],
                size_pct=parsed["size_pct"],
                valid_json=True,
                latency_ms=out.latency_ms,
            )
        else:
            engine.apply_decision(
                price=price,
                action="HOLD",
                size_pct=0.0,
                valid_json=False,
                latency_ms=out.latency_ms,
            )

        decisions_done += 1
        if progress_callback is not None and (
            decisions_done % 25 == 0 or decisions_done == decisions_planned
        ):
            progress_callback(decisions_done, decisions_planned)

    return compute_metrics(
        engine,
        timeframe=timeframe,
        buy_and_hold_return_pct=buy_and_hold_return_pct,
    )


def resolve_test_slice_indices(
    df: pd.DataFrame,
    test_start_ms: int | None = None,
    test_ratio: float = 0.15,
    max_eval_bars: int | None = None,
) -> tuple[int, int]:
    """Locate the held-out chronological test window [start_idx, end_idx)."""
    n = len(df)
    if n < 2:
        raise ValueError("DataFrame has fewer than 2 bars; cannot run backtest.")

    if test_start_ms is not None and "open_time_ms" in df.columns:
        matches = np.flatnonzero(df["open_time_ms"].to_numpy(dtype=np.int64) >= int(test_start_ms))
        start_idx = int(matches[0]) if matches.size > 0 else int(n * (1.0 - test_ratio))
    else:
        start_idx = int(n * (1.0 - test_ratio))

    start_idx = max(1, min(start_idx, n - 1))
    end_idx = n
    if max_eval_bars is not None and max_eval_bars > 0 and (end_idx - start_idx) > max_eval_bars:
        # Evaluate the most recent held-out segment so it stays strictly inside test slice
        start_idx = end_idx - int(max_eval_bars)
    return start_idx, end_idx


def evaluate_checkpoint(
    parquet_path: Path,
    symbol: str,
    timeframe: str,
    checkpoint_name: str,
    base_model: str,
    adapter_path: Path | None,
    output_report_path: Path,
    dataset_metadata_path: Path | None = None,
    cfg: BacktestConfig | None = None,
    max_eval_bars: int = 240,
    decision_stride: int = 2,
    enable_thinking: bool = False,
    skip_base_model: bool = False,
) -> dict[str, Any]:
    """Run full comparative evaluation on held-out test slice and write JSON report."""
    raw_df = pd.read_parquet(parquet_path)
    raw_df = (
        raw_df.drop_duplicates(subset=["open_time_ms"], keep="last")
        .sort_values("open_time_ms", ascending=True)
        .reset_index(drop=True)
    )
    ind_df = compute_indicators_df(raw_df)
    for col in ("open_time_ms", "close_time_ms", "taker_buy_base_vol"):
        if col in raw_df.columns:
            ind_df[col] = raw_df[col].to_numpy()

    test_start_ms: int | None = None
    if dataset_metadata_path is not None and dataset_metadata_path.exists():
        ds_meta = json.loads(dataset_metadata_path.read_text(encoding="utf-8"))
        split_info = ds_meta.get("splits", {}).get(f"{symbol.upper()}_{timeframe}")
        if split_info and "test_start_ms" in split_info:
            test_start_ms = int(split_info["test_start_ms"])

    test_start_idx, test_end_idx = resolve_test_slice_indices(
        ind_df,
        test_start_ms=test_start_ms,
        max_eval_bars=max_eval_bars,
    )
    eval_start_ms = int(ind_df["open_time_ms"].iloc[test_start_idx])
    eval_end_ms = int(ind_df["open_time_ms"].iloc[test_end_idx - 1])
    logger.info(
        "Evaluating on held-out %s %s test slice: bars [%d..%d) (%d bars, stride=%d)",
        symbol.upper(),
        timeframe,
        test_start_idx,
        test_end_idx,
        test_end_idx - test_start_idx,
        decision_stride,
    )

    config = cfg or BacktestConfig()
    bh_metrics = run_buy_and_hold_baseline(
        ind_df, test_start_idx, test_end_idx, timeframe=timeframe, cfg=config
    )
    bh_ret = float(bh_metrics["total_return_pct"])

    ema_metrics = run_ema_crossover_baseline(
        ind_df,
        test_start_idx,
        test_end_idx,
        timeframe=timeframe,
        buy_and_hold_return_pct=bh_ret,
        cfg=config,
    )

    strategies: dict[str, dict[str, Any]] = {
        "buy_and_hold": bh_metrics,
        "ema_9_21_crossover": ema_metrics,
    }

    if not skip_base_model:
        logger.info("Running Base Model (%s) zero-shot backtest...", base_model)
        base_adapter = create_model(base_model)
        base_adapter.load(base_model=base_model, adapter_path=None)
        try:
            strategies["base_model"] = run_llm_backtest(
                model=base_adapter,
                ind_df=ind_df,
                symbol=symbol,
                timeframe=timeframe,
                test_start_idx=test_start_idx,
                test_end_idx=test_end_idx,
                buy_and_hold_return_pct=bh_ret,
                cfg=config,
                decision_stride=decision_stride,
                enable_thinking=enable_thinking,
                progress_callback=lambda done, tot: logger.info(
                    "Base model progress: %d/%d decisions", done, tot
                ),
            )
        finally:
            base_adapter.unload()

    if adapter_path is not None:
        logger.info("Running Fine-Tuned Model (%s) backtest...", checkpoint_name)
        ft_model = create_model(base_model)
        ft_model.load(base_model=base_model, adapter_path=str(adapter_path))
        try:
            strategies[checkpoint_name] = run_llm_backtest(
                model=ft_model,
                ind_df=ind_df,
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
            ft_model.unload()

    primary_metrics = strategies.get(checkpoint_name, strategies.get("base_model", bh_metrics))
    report = {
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
        # Top-level summary fields for direct UI ModelModal / model_versions.metrics_json display
        "summary": primary_metrics,
        "strategies": strategies,
        "evaluated_at": datetime.now(UTC).isoformat(),
    }

    output_report_path.parent.mkdir(parents=True, exist_ok=True)
    output_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved evaluation report to %s", output_report_path)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic offline backtest comparing LoRA SFT vs baselines."
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path("data/historical/BTCUSDT_15m.parquet"),
        help="Path to historical OHLCV Parquet file",
    )
    parser.add_argument("--symbol", type=str, default="BTCUSDT")
    parser.add_argument("--timeframe", type=str, default="15m")
    parser.add_argument("--checkpoint-name", type=str, default="qwen3-0.6b-sft-v1")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=Path("artifacts/adapters/qwen3-0.6b-sft-v1"),
    )
    parser.add_argument(
        "--dataset-metadata",
        type=Path,
        default=Path("data/datasets/sft_v1/metadata.json"),
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("artifacts/eval_reports/qwen3-0.6b-sft-v1.json"),
    )
    parser.add_argument("--max-eval-bars", type=int, default=240)
    parser.add_argument("--decision-stride", type=int, default=2)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--skip-base-model", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    report = evaluate_checkpoint(
        parquet_path=args.parquet,
        symbol=args.symbol,
        timeframe=args.timeframe,
        checkpoint_name=args.checkpoint_name,
        base_model=args.base_model,
        adapter_path=args.adapter_path if args.adapter_path.exists() else None,
        output_report_path=args.output_report,
        dataset_metadata_path=args.dataset_metadata,
        max_eval_bars=args.max_eval_bars,
        decision_stride=args.decision_stride,
        enable_thinking=args.enable_thinking,
        skip_base_model=args.skip_base_model,
    )
    print(json.dumps(report["strategies"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
