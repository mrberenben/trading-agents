"""Unit tests for deterministic LLM output parsing and leveraged risk guardrails."""

from decimal import Decimal

import pytest

from app.engine.guardrails import (
    clamp_sl_before_liquidation,
    evaluate_guardrails,
    extract_json_object,
    normalize_action,
)
from app.schemas.market import SymbolFilters
from app.schemas.trading import (
    Action,
    GuardrailConfig,
    PortfolioSummary,
    PositionSide,
    RiskProfile,
)


def _make_portfolio(
    cash_usdt: float = 10_000.0,
    position_side: PositionSide = PositionSide.FLAT,
    position_qty: float = 0.0,
    avg_entry: float = 0.0,
    mark_price: float = 50_000.0,
    leverage: int = 25,
    used_margin: float = 0.0,
) -> PortfolioSummary:
    direction = 1.0 if position_side == PositionSide.LONG else (-1.0 if position_side == PositionSide.SHORT else 0.0)
    unrealized = direction * (mark_price - avg_entry) * position_qty if position_qty > 0 else 0.0
    holdings = max(0.0, used_margin + unrealized) if position_qty > 0 else 0.0
    total = cash_usdt + holdings
    return PortfolioSummary(
        run_id=1,
        symbol="BTCUSDT",
        cash_usdt=cash_usdt,
        available_cash_usdt=cash_usdt,
        used_margin_usdt=used_margin,
        total_notional_usdt=position_qty * mark_price,
        position_side=position_side if position_qty > 0 else PositionSide.FLAT,
        position_leverage=leverage if position_qty > 0 else 1,
        position_qty=position_qty,
        avg_entry_price=avg_entry,
        mark_price=mark_price,
        holdings_value=holdings,
        unrealized_pnl=unrealized,
        unrealized_pnl_pct=(unrealized / used_margin * 100.0) if used_margin > 0 else 0.0,
        realized_pnl=0.0,
        all_time_pnl=total - 10_000.0,
        all_time_pnl_pct=(total - 10_000.0) / 100.0,
        total_equity=total,
        initial_capital=10_000.0,
        benchmark_equity=10_000.0,
        cash_pct=cash_usdt / total if total > 0 else 0.0,
        position_pct=used_margin / total if total > 0 else 0.0,
    )


def test_thinking_block_and_fenced_json_extraction() -> None:
    raw = (
        "<think>RSI is 58 and EMA9 > EMA21, looks bullish.</think>\n"
        '```json\n{"action": "buy", "size_pct": 0.20, "confidence": 0.78, "reason": "Uptrend"}\n```'
    )
    extracted = extract_json_object(raw)
    assert extracted is not None

    decision = evaluate_guardrails(raw, _make_portfolio())
    assert decision.valid_json is True
    assert decision.action == Action.OPEN_LONG
    assert decision.size_pct == pytest.approx(0.20)
    assert decision.leverage == 25
    assert decision.confidence == pytest.approx(0.78)
    assert decision.reject_reason is None


def test_invalid_json_forces_hold() -> None:
    decision = evaluate_guardrails("I think we should buy now!", _make_portfolio())
    assert decision.valid_json is False
    assert decision.action == Action.HOLD
    assert decision.size_pct == 0.0
    assert decision.was_modified is True
    assert decision.reject_reason == "no_json_object_found"

    bad_action = evaluate_guardrails('{"action": "YOLO", "size_pct": 0.3}', _make_portfolio())
    assert bad_action.valid_json is False
    assert bad_action.action == Action.HOLD


def test_risk_control_on_overrides_llm_leverage_margin_and_clamps_sl_before_liquidation() -> None:
    """Review Focus #1: Risk Control ON overrides LLM params and clamps SL below 75% of liq distance."""
    raw = (
        '{"action": "OPEN_LONG", "size_pct": 0.80, "leverage": 10, '
        '"tp_pct": 2.0, "sl_pct": 1.0, "confidence": 1.4, "reason": "Breakout"}'
    )
    cfg = GuardrailConfig(
        risk_control_enabled=True,
        risk_profile=RiskProfile.EXTREME,
        leverage=100,
        tp_price_pct=0.25,
        sl_price_pct=0.90,  # Wider than 100x liq distance (0.60%) -> must clamp to 0.45%
    )
    decision = evaluate_guardrails(raw, _make_portfolio(), config=cfg)
    assert decision.valid_json is True
    assert decision.action == Action.OPEN_LONG
    assert decision.leverage == 100
    assert decision.size_pct == pytest.approx(0.35)  # EXTREME max_margin_pct
    assert decision.confidence == pytest.approx(1.0)
    assert decision.tp_price_pct == pytest.approx(0.25)
    assert decision.sl_price_pct == pytest.approx(0.45, abs=1e-4)
    assert decision.was_modified is True
    assert clamp_sl_before_liquidation(0.90, 100, mmr=0.004) == pytest.approx(0.45, abs=1e-4)


def test_risk_control_off_lets_ai_choose_leverage_and_handles_legacy_checkpoint_buy_sell() -> None:
    """Review Focus #5: Risk Control OFF lets AI decide leverage/exits & handles legacy BUY/SELL."""
    cfg = GuardrailConfig(risk_control_enabled=False)

    # Legacy checkpoint BUY while FLAT -> OPEN_LONG with default 20x, no auto TP/SL
    d_buy = evaluate_guardrails(
        '{"action": "BUY", "size_pct": 0.30, "confidence": 0.80, "reason": "bounce"}',
        _make_portfolio(),
        config=cfg,
    )
    assert d_buy.valid_json is True
    assert d_buy.action == Action.OPEN_LONG
    assert d_buy.leverage == 20
    assert d_buy.size_pct == pytest.approx(0.30)
    assert d_buy.tp_price_pct is None
    assert d_buy.sl_price_pct is None

    # Legacy checkpoint SELL while FLAT -> OPEN_SHORT with default 20x
    d_short = evaluate_guardrails(
        '{"action": "SELL", "size_pct": 0.25, "confidence": 0.75, "reason": "dump"}',
        _make_portfolio(),
        config=cfg,
    )
    assert d_short.action == Action.OPEN_SHORT
    assert d_short.leverage == 20

    # Legacy checkpoint SELL while LONG -> CLOSE 100%
    long_port = _make_portfolio(
        cash_usdt=8_000.0,
        position_side=PositionSide.LONG,
        position_qty=0.5,
        avg_entry=50_000.0,
        mark_price=50_500.0,
        used_margin=1_000.0,
    )
    d_close = evaluate_guardrails(
        '{"action": "SELL", "size_pct": 0.50, "confidence": 0.85, "reason": "take profit"}',
        long_port,
        config=cfg,
    )
    assert d_close.action == Action.CLOSE
    assert d_close.size_pct == pytest.approx(1.0)

    # AI-chosen leverage clamped to [5, 100]
    d_hi = evaluate_guardrails(
        '{"action": "OPEN_SHORT", "size_pct": 0.40, "leverage": 150, "tp_pct": 0.5, "sl_pct": 0.3, "confidence": 0.9, "reason": "overbought"}',
        _make_portfolio(),
        config=cfg,
    )
    assert d_hi.action == Action.OPEN_SHORT
    assert d_hi.leverage == 100
    assert d_hi.tp_price_pct == pytest.approx(0.5)
    assert d_hi.sl_price_pct == pytest.approx(0.3)

    d_lo = evaluate_guardrails(
        '{"action": "OPEN_LONG", "size_pct": 0.20, "leverage": 2, "confidence": 0.7, "reason": "dip"}',
        _make_portfolio(),
        config=cfg,
    )
    assert d_lo.leverage == 5


def test_opposite_side_ai_action_translates_to_close_and_cooldown_never_blocks_close() -> None:
    """Opposite-side AI signal closes open position cleanly and is never blocked by cooldown."""
    assert normalize_action("OPEN_SHORT", PositionSide.LONG) == Action.CLOSE
    assert normalize_action("OPEN_LONG", PositionSide.SHORT) == Action.CLOSE
    assert normalize_action("BUY", PositionSide.SHORT) == Action.CLOSE
    assert normalize_action("SELL", PositionSide.LONG) == Action.CLOSE

    holding_long = _make_portfolio(
        cash_usdt=8_000.0,
        position_side=PositionSide.LONG,
        position_qty=0.5,
        avg_entry=50_000.0,
        mark_price=50_200.0,
        used_margin=1_000.0,
    )
    d = evaluate_guardrails(
        '{"action": "OPEN_SHORT", "size_pct": 0.25, "confidence": 0.85, "reason": "reversal"}',
        holding_long,
        config=GuardrailConfig(cooldown_bars=2),
        bars_since_last_trade=0,
        last_trade_action=Action.OPEN_LONG,
    )
    assert d.action == Action.CLOSE
    assert d.size_pct == pytest.approx(1.0)
    assert d.reject_reason is None


def test_open_blocks_on_max_total_margin_or_insufficient_cash_and_close_when_flat() -> None:
    # Already at 65% margin utilization under BALANCED (max_total_margin_pct=0.60) -> HOLD
    heavy = _make_portfolio(
        cash_usdt=3_500.0,
        position_side=PositionSide.LONG,
        position_qty=1.0,
        avg_entry=50_000.0,
        mark_price=50_000.0,
        used_margin=6_500.0,
    )
    d1 = evaluate_guardrails(
        '{"action": "OPEN_LONG", "size_pct": 0.20, "confidence": 0.7}',
        heavy,
        config=GuardrailConfig(risk_control_enabled=True, risk_profile=RiskProfile.BALANCED),
    )
    assert d1.action == Action.HOLD
    assert d1.reject_reason == "max_margin_reached"

    # Cash below min_notional / leverage -> HOLD
    broke = _make_portfolio(cash_usdt=0.20)
    filters = SymbolFilters(symbol="BTCUSDT", min_notional=Decimal("10.0"))
    d2 = evaluate_guardrails(
        '{"action": "OPEN_LONG", "size_pct": 0.25, "confidence": 0.7}',
        broke,
        config=GuardrailConfig(risk_control_enabled=True, risk_profile=RiskProfile.SAFE, leverage=5),
        symbol_filters=filters,
    )
    assert d2.action == Action.HOLD
    assert d2.reject_reason == "insufficient_cash"

    # CLOSE when FLAT -> HOLD
    d3 = evaluate_guardrails('{"action": "CLOSE", "size_pct": 1.0, "confidence": 0.8}', _make_portfolio())
    assert d3.action == Action.HOLD
    assert d3.reject_reason == "no_position_to_close"


def test_non_finite_json_numbers_fall_back_to_hold() -> None:
    """Important #7: NaN and Infinity in JSON must safely fall back to HOLD without crashing."""
    for bad_json in (
        '{"action": "OPEN_LONG", "size_pct": 0.2, "leverage": Infinity, "confidence": 0.8}',
        '{"action": "OPEN_LONG", "size_pct": NaN, "leverage": 25, "confidence": 0.8}',
        '{"action": "OPEN_LONG", "size_pct": 0.2, "leverage": 25, "tp_pct": Infinity, "confidence": 0.8}',
    ):
        d = evaluate_guardrails(bad_json, _make_portfolio(), config=GuardrailConfig(risk_control_enabled=False))
        assert d.valid_json is False
        assert d.action == Action.HOLD
        assert d.reject_reason == "non_finite_numeric_field"
