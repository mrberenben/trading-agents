"""Unit tests for deterministic LLM output parsing and risk guardrails."""

from decimal import Decimal

import pytest

from app.engine.guardrails import evaluate_guardrails, extract_json_object
from app.schemas.market import SymbolFilters
from app.schemas.trading import Action, GuardrailConfig, PortfolioSummary


def _make_portfolio(
    cash_usdt: float = 10_000.0,
    position_qty: float = 0.0,
    avg_entry: float = 0.0,
    mark_price: float = 50_000.0,
) -> PortfolioSummary:
    holdings = position_qty * mark_price
    total = cash_usdt + holdings
    return PortfolioSummary(
        run_id=1,
        symbol="BTCUSDT",
        cash_usdt=cash_usdt,
        position_qty=position_qty,
        avg_entry_price=avg_entry,
        mark_price=mark_price,
        holdings_value=holdings,
        unrealized_pnl=(mark_price - avg_entry) * position_qty if position_qty > 0 else 0.0,
        unrealized_pnl_pct=0.0,
        realized_pnl=0.0,
        all_time_pnl=total - 10_000.0,
        all_time_pnl_pct=(total - 10_000.0) / 100.0,
        total_equity=total,
        initial_capital=10_000.0,
        benchmark_equity=10_000.0,
        cash_pct=cash_usdt / total if total > 0 else 0.0,
        position_pct=holdings / total if total > 0 else 0.0,
    )


def test_thinking_block_and_fenced_json_extraction() -> None:
    raw = (
        "<think>RSI is 58 and EMA9 > EMA21, looks bullish.</think>\n"
        '```json\n{"action": "buy", "size_pct": 0.25, "confidence": 0.78, "reason": "Uptrend"}\n```'
    )
    extracted = extract_json_object(raw)
    assert extracted is not None

    decision = evaluate_guardrails(raw, _make_portfolio())
    assert decision.valid_json is True
    assert decision.action == Action.BUY
    assert decision.size_pct == pytest.approx(0.25)
    assert decision.confidence == pytest.approx(0.78)
    assert decision.reject_reason is None


def test_invalid_json_forces_hold() -> None:
    decision = evaluate_guardrails("I think we should buy now!", _make_portfolio())
    assert decision.valid_json is False
    assert decision.action == Action.HOLD
    assert decision.size_pct == 0.0
    assert decision.was_modified is True
    assert decision.reject_reason == "no_json_object_found"

    bad_action = evaluate_guardrails('{"action": "SHORT", "size_pct": 0.3}', _make_portfolio())
    assert bad_action.valid_json is False
    assert bad_action.action == Action.HOLD


def test_size_pct_and_confidence_clamping() -> None:
    raw = '{"action": "BUY", "size_pct": 0.95, "confidence": 1.8, "reason": "All in"}'
    cfg = GuardrailConfig(min_size_pct=0.10, max_size_pct=0.50, max_position_pct=0.90)
    decision = evaluate_guardrails(raw, _make_portfolio(), config=cfg)
    assert decision.action == Action.BUY
    assert decision.size_pct == pytest.approx(0.50)
    assert decision.confidence == pytest.approx(1.0)
    assert decision.was_modified is True


def test_buy_blocks_on_max_position_or_insufficient_cash() -> None:
    # Already at 92% position -> must convert BUY to HOLD
    heavy = _make_portfolio(cash_usdt=800.0, position_qty=0.184, avg_entry=50_000.0, mark_price=50_000.0)
    d1 = evaluate_guardrails('{"action": "BUY", "size_pct": 0.25, "confidence": 0.7}', heavy)
    assert d1.action == Action.HOLD
    assert d1.reject_reason == "max_position_reached"

    # Cash below min_notional -> HOLD
    broke = _make_portfolio(cash_usdt=5.0, position_qty=0.0)
    filters = SymbolFilters(symbol="BTCUSDT", min_notional=Decimal("10.0"))
    d2 = evaluate_guardrails(
        '{"action": "BUY", "size_pct": 0.50, "confidence": 0.7}',
        broke,
        symbol_filters=filters,
    )
    assert d2.action == Action.HOLD
    assert d2.reject_reason == "insufficient_cash"


def test_sell_requires_inventory_and_respects_cooldown() -> None:
    flat = _make_portfolio(cash_usdt=10_000.0, position_qty=0.0)
    d1 = evaluate_guardrails('{"action": "SELL", "size_pct": 0.5, "confidence": 0.9}', flat)
    assert d1.action == Action.HOLD
    assert d1.reject_reason == "no_position_to_sell"

    # Holding position, but trying to flip SELL right after BUY within cooldown_bars=1
    holding = _make_portfolio(cash_usdt=5_000.0, position_qty=0.1, avg_entry=50_000.0, mark_price=50_000.0)
    d2 = evaluate_guardrails(
        '{"action": "SELL", "size_pct": 0.5, "confidence": 0.8}',
        holding,
        config=GuardrailConfig(cooldown_bars=2),
        bars_since_last_trade=1,
        last_trade_action=Action.BUY,
    )
    assert d2.action == Action.HOLD
    assert d2.reject_reason == "cooldown_active"

    # After cooldown expires, SELL is permitted
    d3 = evaluate_guardrails(
        '{"action": "SELL", "size_pct": 0.5, "confidence": 0.8}',
        holding,
        config=GuardrailConfig(cooldown_bars=2),
        bars_since_last_trade=2,
        last_trade_action=Action.BUY,
    )
    assert d3.action == Action.SELL
    assert d3.size_pct == pytest.approx(0.5)
