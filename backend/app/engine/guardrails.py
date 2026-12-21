"""Deterministic risk guardrails and JSON schema validation for trading decisions."""

from __future__ import annotations

import json
import re

from pydantic import ValidationError

from app.schemas.market import SymbolFilters
from app.schemas.trading import (
    Action,
    AgentIntent,
    GuardrailConfig,
    GuardrailDecision,
    PortfolioSummary,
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

    try:
        intent = AgentIntent.model_validate(payload)
    except ValidationError as exc:
        return None, False, f"schema_validation_error: {exc.errors()[0]['msg']}"

    return intent, True, None


def evaluate_guardrails(
    raw_output: str,
    portfolio: PortfolioSummary,
    config: GuardrailConfig | None = None,
    bars_since_last_trade: int | None = None,
    last_trade_action: Action | None = None,
    symbol_filters: SymbolFilters | None = None,
) -> GuardrailDecision:
    """Validate LLM output and enforce deterministic risk, sizing, and cooldown bounds."""
    cfg = config or GuardrailConfig()
    intent, valid_json, parse_error = parse_agent_intent(raw_output)

    if not valid_json or intent is None:
        return GuardrailDecision(
            action=Action.HOLD,
            size_pct=0.0,
            confidence=0.0,
            reason=f"Fallback to HOLD ({parse_error})",
            valid_json=False,
            was_modified=True,
            original_action=None,
            reject_reason=parse_error,
        )

    confidence = max(0.0, min(1.0, float(intent.confidence)))
    original_action = intent.action

    if intent.action == Action.HOLD:
        was_modified = intent.size_pct != 0.0 or confidence != intent.confidence
        return GuardrailDecision(
            action=Action.HOLD,
            size_pct=0.0,
            confidence=confidence,
            reason=intent.reason,
            valid_json=True,
            was_modified=was_modified,
            original_action=original_action,
            reject_reason=None,
        )

    # Cooldown rule to prevent fee-burning direction flips within cooldown_bars
    if (
        cfg.cooldown_bars > 0
        and bars_since_last_trade is not None
        and bars_since_last_trade < cfg.cooldown_bars
        and last_trade_action in (Action.BUY, Action.SELL)
        and intent.action != last_trade_action
    ):
        return GuardrailDecision(
            action=Action.HOLD,
            size_pct=0.0,
            confidence=confidence,
            reason=intent.reason,
            valid_json=True,
            was_modified=True,
            original_action=original_action,
            reject_reason="cooldown_active",
        )

    clamped_size = max(cfg.min_size_pct, min(cfg.max_size_pct, float(intent.size_pct)))
    was_modified = (clamped_size != intent.size_pct) or (confidence != intent.confidence)

    min_notional = cfg.min_order_usdt
    if symbol_filters is not None:
        min_notional = max(min_notional, float(symbol_filters.min_notional))

    if intent.action == Action.BUY:
        if portfolio.position_pct >= cfg.max_position_pct - 1e-9:
            return GuardrailDecision(
                action=Action.HOLD,
                size_pct=0.0,
                confidence=confidence,
                reason=intent.reason,
                valid_json=True,
                was_modified=True,
                original_action=original_action,
                reject_reason="max_position_reached",
            )

        if portfolio.cash_usdt < min_notional:
            return GuardrailDecision(
                action=Action.HOLD,
                size_pct=0.0,
                confidence=confidence,
                reason=intent.reason,
                valid_json=True,
                was_modified=True,
                original_action=original_action,
                reject_reason="insufficient_cash",
            )

        max_allowed_holdings = portfolio.total_equity * cfg.max_position_pct
        max_additional_notional = max(0.0, max_allowed_holdings - portfolio.holdings_value)
        desired_notional = portfolio.cash_usdt * clamped_size
        capped_notional = min(desired_notional, max_additional_notional, portfolio.cash_usdt)

        if capped_notional < min_notional:
            return GuardrailDecision(
                action=Action.HOLD,
                size_pct=0.0,
                confidence=confidence,
                reason=intent.reason,
                valid_json=True,
                was_modified=True,
                original_action=original_action,
                reject_reason="below_min_notional",
            )

        effective_size_pct = capped_notional / portfolio.cash_usdt
        if abs(effective_size_pct - clamped_size) > 1e-9:
            was_modified = True

        return GuardrailDecision(
            action=Action.BUY,
            size_pct=effective_size_pct,
            confidence=confidence,
            reason=intent.reason,
            valid_json=True,
            was_modified=was_modified,
            original_action=original_action,
            reject_reason=None,
        )

    # Action.SELL
    if portfolio.position_qty <= 0:
        return GuardrailDecision(
            action=Action.HOLD,
            size_pct=0.0,
            confidence=confidence,
            reason=intent.reason,
            valid_json=True,
            was_modified=True,
            original_action=original_action,
            reject_reason="no_position_to_sell",
        )

    mark_price = portfolio.mark_price if portfolio.mark_price > 0 else portfolio.avg_entry_price
    sell_notional = portfolio.position_qty * clamped_size * mark_price
    if mark_price > 0 and sell_notional < min_notional:
        full_notional = portfolio.position_qty * mark_price
        if full_notional < min_notional:
            return GuardrailDecision(
                action=Action.HOLD,
                size_pct=0.0,
                confidence=confidence,
                reason=intent.reason,
                valid_json=True,
                was_modified=True,
                original_action=original_action,
                reject_reason="below_min_notional",
            )
        clamped_size = min(1.0, min_notional / full_notional)
        was_modified = True

    return GuardrailDecision(
        action=Action.SELL,
        size_pct=clamped_size,
        confidence=confidence,
        reason=intent.reason,
        valid_json=True,
        was_modified=was_modified,
        original_action=original_action,
        reject_reason=None,
    )
