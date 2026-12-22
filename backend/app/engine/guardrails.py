"""Deterministic risk guardrails and JSON schema validation for leveraged trading decisions."""

from __future__ import annotations

import json
import math
import re

from pydantic import ValidationError

from app.schemas.market import SymbolFilters
from app.schemas.trading import (
    Action,
    AgentIntent,
    GuardrailConfig,
    GuardrailDecision,
    PortfolioSummary,
    PositionSide,
    get_risk_preset,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)


def strip_thinking_blocks(raw_text: str) -> str:
    """Remove optional <think>...</think> reasoning blocks before JSON extraction."""
    return _THINK_BLOCK_RE.sub("", raw_text).strip()


def extract_json_object(raw_text: str) -> str | None:
    """Extract the first balanced JSON object from raw model output."""
    cleaned = strip_thinking_blocks(raw_text)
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


def parse_agent_intent(raw_output: str) -> tuple[AgentIntent | None, bool, str | None]:
    """Parse and Pydantic-validate raw LLM text into an AgentIntent."""
    json_str = extract_json_object(raw_output)
    if json_str is None:
        return None, False, "no_json_object_found"

    try:
        payload = json.loads(json_str)
    except json.JSONDecodeError as exc:
        return None, False, f"json_decode_error: {exc.msg}"

    if not isinstance(payload, dict):
        return None, False, "json_root_not_object"

    if isinstance(payload.get("action"), str):
        payload["action"] = payload["action"].strip().upper()

    # Reject non-finite numeric fields (NaN / Infinity) before coercion or Pydantic validation
    for num_key in ("size_pct", "confidence", "leverage", "tp_pct", "sl_pct"):
        raw_val = payload.get(num_key)
        if raw_val is None:
            continue
        try:
            fval = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fval):
            return None, False, "non_finite_numeric_field"

    # Coerce numeric leverage cleanly if model emits float like 25.0 or "25"
    if payload.get("leverage") is not None:
        try:
            payload["leverage"] = round(float(payload["leverage"]))
        except (TypeError, ValueError, OverflowError):
            payload["leverage"] = None

    try:
        intent = AgentIntent.model_validate(payload)
    except ValidationError as exc:
        return None, False, f"schema_validation_error: {exc.errors()[0]['msg']}"

    return intent, True, None


def normalize_action(raw_action: Action | str, current_side: PositionSide) -> Action:
    """Normalize perpetual and legacy spot actions against the current net position side."""
    action = raw_action if isinstance(raw_action, Action) else Action(str(raw_action).strip().upper())

    if action == Action.HOLD:
        return Action.HOLD
    if action == Action.CLOSE:
        return Action.CLOSE
    if action in (Action.OPEN_LONG, Action.BUY):
        return Action.CLOSE if current_side == PositionSide.SHORT else Action.OPEN_LONG
    if action in (Action.OPEN_SHORT, Action.SELL):
        return Action.CLOSE if current_side == PositionSide.LONG else Action.OPEN_SHORT
    return Action.HOLD


def clamp_sl_before_liquidation(
    sl_price_pct: float | None,
    leverage: int,
    mmr: float = 0.004,
) -> float | None:
    """Ensure stop-loss price % stays strictly inside 75% of the isolated liquidation distance."""
    if sl_price_pct is None or sl_price_pct <= 0:
        return None
    val = float(sl_price_pct)
    if leverage <= 1:
        return min(50.0, val)
    liq_dist_pct = max(0.05, ((1.0 / float(leverage)) - mmr) * 100.0)
    max_safe_sl = max(0.05, 0.75 * liq_dist_pct)
    return min(val, max_safe_sl)


def evaluate_guardrails(
    raw_output: str,
    portfolio: PortfolioSummary,
    config: GuardrailConfig | None = None,
    bars_since_last_trade: int | None = None,
    last_trade_action: Action | None = None,
    symbol_filters: SymbolFilters | None = None,
) -> GuardrailDecision:
    """Validate LLM output and enforce deterministic risk, leverage, margin, and TP/SL bounds."""
    cfg = config or GuardrailConfig()
    intent, valid_json, parse_error = parse_agent_intent(raw_output)

    if not valid_json or intent is None:
        return GuardrailDecision(
            action=Action.HOLD,
            size_pct=0.0,
            leverage=cfg.leverage,
            tp_price_pct=None,
            sl_price_pct=None,
            confidence=0.0,
            reason=f"Fallback to HOLD ({parse_error})",
            valid_json=False,
            was_modified=True,
            original_action=None,
            reject_reason=parse_error,
        )

    confidence = max(0.0, min(1.0, float(intent.confidence)))
    original_action = intent.action
    current_side = (
        portfolio.position_side
        if portfolio.position_qty > 0
        else PositionSide.FLAT
    )
    normalized = normalize_action(intent.action, current_side)
    was_modified = (normalized != intent.action) or (confidence != intent.confidence)

    if normalized == Action.HOLD:
        was_modified = was_modified or (intent.size_pct != 0.0)
        return GuardrailDecision(
            action=Action.HOLD,
            size_pct=0.0,
            leverage=cfg.leverage,
            tp_price_pct=None,
            sl_price_pct=None,
            confidence=confidence,
            reason=intent.reason,
            valid_json=True,
            was_modified=was_modified,
            original_action=original_action,
            reject_reason=None,
        )

    # Closing an open position (never blocked by cooldown)
    if normalized == Action.CLOSE:
        if portfolio.position_qty <= 0 or current_side == PositionSide.FLAT:
            return GuardrailDecision(
                action=Action.HOLD,
                size_pct=0.0,
                leverage=cfg.leverage,
                tp_price_pct=None,
                sl_price_pct=None,
                confidence=confidence,
                reason=intent.reason,
                valid_json=True,
                was_modified=True,
                original_action=original_action,
                reject_reason="no_position_to_close",
            )

        # Opposite-side signals (e.g. OPEN_SHORT / SELL while LONG) close 100% cleanly in 1 order
        if original_action != Action.CLOSE:
            close_size = 1.0
            if abs(close_size - intent.size_pct) > 1e-9:
                was_modified = True
        else:
            raw_size = float(intent.size_pct)
            close_size = 1.0 if raw_size <= 0 else max(cfg.min_size_pct, min(1.0, raw_size))
            if abs(close_size - raw_size) > 1e-9:
                was_modified = True

        return GuardrailDecision(
            action=Action.CLOSE,
            size_pct=close_size,
            leverage=portfolio.position_leverage,
            tp_price_pct=None,
            sl_price_pct=None,
            confidence=confidence,
            reason=intent.reason,
            valid_json=True,
            was_modified=was_modified,
            original_action=original_action,
            reject_reason=None,
        )

    # Opening / adding to LONG or SHORT
    if (
        cfg.cooldown_bars > 0
        and bars_since_last_trade is not None
        and bars_since_last_trade < cfg.cooldown_bars
        and last_trade_action in (Action.OPEN_LONG, Action.OPEN_SHORT, Action.CLOSE)
    ):
        return GuardrailDecision(
            action=Action.HOLD,
            size_pct=0.0,
            leverage=cfg.leverage,
            tp_price_pct=None,
            sl_price_pct=None,
            confidence=confidence,
            reason=intent.reason,
            valid_json=True,
            was_modified=True,
            original_action=original_action,
            reject_reason="cooldown_active",
        )

    # Resolve leverage, margin limits, and TP/SL according to Risk Control ON vs OFF
    if cfg.risk_control_enabled:
        preset = get_risk_preset(cfg.risk_profile)
        resolved_leverage = max(cfg.min_leverage, min(cfg.max_leverage, int(cfg.leverage)))
        max_margin_pct = preset.max_margin_pct
        max_total_margin_pct = preset.max_total_margin_pct
        resolved_tp = (
            float(cfg.tp_price_pct)
            if (cfg.tp_price_pct is not None and cfg.tp_price_pct > 0)
            else preset.tp_price_pct
        )
        raw_sl = (
            float(cfg.sl_price_pct)
            if (cfg.sl_price_pct is not None and cfg.sl_price_pct > 0)
            else preset.sl_price_pct
        )
        resolved_sl = clamp_sl_before_liquidation(
            raw_sl, resolved_leverage, cfg.maintenance_margin_rate
        )
        if intent.leverage is not None and intent.leverage != resolved_leverage:
            was_modified = True
        if raw_sl is not None and resolved_sl is not None and abs(resolved_sl - raw_sl) > 1e-9:
            was_modified = True
    else:
        raw_lev = intent.leverage if intent.leverage is not None else cfg.default_ai_leverage
        resolved_leverage = max(cfg.min_leverage, min(cfg.max_leverage, int(raw_lev)))
        if intent.leverage is not None and resolved_leverage != intent.leverage:
            was_modified = True
        max_margin_pct = 0.90
        max_total_margin_pct = 0.95
        resolved_tp = (
            min(50.0, float(intent.tp_pct))
            if (intent.tp_pct is not None and intent.tp_pct > 0)
            else None
        )
        resolved_sl = clamp_sl_before_liquidation(
            intent.sl_pct, resolved_leverage, cfg.maintenance_margin_rate
        )
        if intent.sl_pct is not None and resolved_sl is not None and abs(resolved_sl - intent.sl_pct) > 1e-9:
            was_modified = True

    clamped_size = max(cfg.min_size_pct, min(max_margin_pct, float(intent.size_pct)))
    if abs(clamped_size - float(intent.size_pct)) > 1e-9:
        was_modified = True

    min_notional = cfg.min_order_usdt
    if symbol_filters is not None:
        min_notional = max(min_notional, float(symbol_filters.min_notional))

    avail_cash = (
        portfolio.available_cash_usdt
        if portfolio.available_cash_usdt > 0
        else portfolio.cash_usdt
    )
    used_margin = portfolio.used_margin_usdt
    used_margin_pct = (used_margin / portfolio.total_equity) if portfolio.total_equity > 0 else 0.0

    if used_margin_pct >= max_total_margin_pct - 1e-9:
        return GuardrailDecision(
            action=Action.HOLD,
            size_pct=0.0,
            leverage=resolved_leverage,
            tp_price_pct=None,
            sl_price_pct=None,
            confidence=confidence,
            reason=intent.reason,
            valid_json=True,
            was_modified=True,
            original_action=original_action,
            reject_reason="max_margin_reached",
        )

    # Anti-pyramiding guardrail: prevent AI from stacking repeated same-side opens
    if not cfg.allow_pyramiding and (
        (current_side == PositionSide.LONG and normalized == Action.OPEN_LONG)
        or (current_side == PositionSide.SHORT and normalized == Action.OPEN_SHORT)
    ):
        return GuardrailDecision(
            action=Action.HOLD,
            size_pct=0.0,
            leverage=resolved_leverage,
            tp_price_pct=None,
            sl_price_pct=None,
            confidence=confidence,
            reason=intent.reason,
            valid_json=True,
            was_modified=True,
            original_action=original_action,
            reject_reason="already_in_position",
        )

    min_required_margin = min_notional / float(resolved_leverage)
    if avail_cash < min_required_margin:
        return GuardrailDecision(
            action=Action.HOLD,
            size_pct=0.0,
            leverage=resolved_leverage,
            tp_price_pct=None,
            sl_price_pct=None,
            confidence=confidence,
            reason=intent.reason,
            valid_json=True,
            was_modified=True,
            original_action=original_action,
            reject_reason="insufficient_cash",
        )

    max_allowed_margin = portfolio.total_equity * max_total_margin_pct
    max_additional_margin = max(0.0, max_allowed_margin - used_margin)
    desired_margin = avail_cash * clamped_size
    capped_margin = min(desired_margin, max_additional_margin, avail_cash)

    if capped_margin * float(resolved_leverage) < min_notional:
        return GuardrailDecision(
            action=Action.HOLD,
            size_pct=0.0,
            leverage=resolved_leverage,
            tp_price_pct=None,
            sl_price_pct=None,
            confidence=confidence,
            reason=intent.reason,
            valid_json=True,
            was_modified=True,
            original_action=original_action,
            reject_reason="below_min_notional",
        )

    effective_size_pct = capped_margin / avail_cash if avail_cash > 0 else 0.0
    if abs(effective_size_pct - clamped_size) > 1e-9:
        was_modified = True

    return GuardrailDecision(
        action=normalized,
        size_pct=effective_size_pct,
        leverage=resolved_leverage,
        tp_price_pct=resolved_tp,
        sl_price_pct=resolved_sl,
        confidence=confidence,
        reason=intent.reason,
        valid_json=True,
        was_modified=was_modified,
        original_action=original_action,
        reject_reason=None,
    )
