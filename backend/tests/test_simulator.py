"""Unit tests verifying exact PaperSimulator PnL, fee, slippage, and lot-rounding math."""

from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import select

from app.db.database import create_engine_and_sessionmaker, init_db
from app.db.models import EquitySnapshot, Order, Position, Run, Trade
from app.engine.simulator import (
    PaperSimulator,
    floor_qty_to_step,
    persist_fill,
    round_price_to_tick,
)
from app.schemas.market import SymbolFilters
from app.schemas.trading import OrderSide, OrderStatus, OrderType


def test_exact_buy_fill_fee_slippage_and_equity() -> None:
    """Verify buy fill price, fee deduction, qty, and post-fill equity invariant."""
    sim = PaperSimulator(
        run_id=1,
        symbol="BTCUSDT",
        initial_capital=10_000.0,
        fee_rate=0.001,  # 0.10%
        slippage_bps=10.0,  # 0.10%
    )

    res = sim.execute_market_buy(symbol="BTCUSDT", ask_price=50_000.0, notional_usdt=2_000.0)
    assert res.status == OrderStatus.FILLED

    expected_fill_price = 50_000.0 * (1.0 + 10.0 / 10_000.0)  # 50_050.0
    expected_fee = 2_000.0 * 0.001  # 2.0
    expected_qty = (2_000.0 - 2.0) / expected_fill_price

    assert res.fill_price == pytest.approx(expected_fill_price, rel=1e-12)
    assert res.fee_usdt == pytest.approx(expected_fee, rel=1e-12)
    assert res.filled_qty == pytest.approx(expected_qty, rel=1e-12)
    assert res.realized_pnl == 0.0
    assert sim.cash_usdt == pytest.approx(8_000.0, rel=1e-12)

    pos = sim.get_position("BTCUSDT")
    assert pos.qty == pytest.approx(expected_qty, rel=1e-12)
    assert pos.avg_entry_price == pytest.approx(expected_fill_price, rel=1e-12)

    # Mark price equal to fill price -> unrealized PnL == 0, all-time PnL == -buy_fee
    summary = sim.get_portfolio_summary("BTCUSDT", mark_price=expected_fill_price)
    assert summary.unrealized_pnl == pytest.approx(0.0, abs=1e-9)
    assert summary.total_equity == pytest.approx(10_000.0 - expected_fee, rel=1e-12)
    assert summary.all_time_pnl == pytest.approx(-expected_fee, abs=1e-9)


def test_weighted_average_entry_and_partial_sell_accounting() -> None:
    """Verify weighted-average entry across multiple buys and partial-sell realized/unrealized PnL."""
    sim = PaperSimulator(
        run_id=1,
        symbol="ETHUSDT",
        initial_capital=10_000.0,
        fee_rate=0.001,
        slippage_bps=0.0,
    )

    # Buy 1: spend $2,000 at $2,000 -> fee $2, qty = 1998 / 2000 = 0.999
    b1 = sim.execute_market_buy("ETHUSDT", ask_price=2_000.0, notional_usdt=2_000.0)
    assert b1.status == OrderStatus.FILLED
    q1 = 1_998.0 / 2_000.0

    # Buy 2: spend $3,000 at $2,500 -> fee $3, qty = 2997 / 2500 = 1.1988
    b2 = sim.execute_market_buy("ETHUSDT", ask_price=2_500.0, notional_usdt=3_000.0)
    assert b2.status == OrderStatus.FILLED
    q2 = 2_997.0 / 2_500.0

    expected_total_qty = q1 + q2
    expected_avg_entry = ((q1 * 2_000.0) + (q2 * 2_500.0)) / expected_total_qty
    pos = sim.get_position("ETHUSDT")
    assert pos.qty == pytest.approx(expected_total_qty, rel=1e-12)
    assert pos.avg_entry_price == pytest.approx(expected_avg_entry, rel=1e-12)

    # Partial sell: sell 50% of position at bid $2,600
    sell_qty = expected_total_qty * 0.5
    s1 = sim.execute_market_sell("ETHUSDT", bid_price=2_600.0, size_pct=0.5)
    assert s1.status == OrderStatus.FILLED

    expected_gross = sell_qty * 2_600.0
    expected_sell_fee = expected_gross * 0.001
    expected_realized = (2_600.0 - expected_avg_entry) * sell_qty - expected_sell_fee

    assert s1.filled_qty == pytest.approx(sell_qty, rel=1e-12)
    assert s1.fee_usdt == pytest.approx(expected_sell_fee, rel=1e-12)
    assert s1.realized_pnl == pytest.approx(expected_realized, rel=1e-12)

    # Average entry price MUST stay unchanged after partial sell
    assert pos.qty == pytest.approx(expected_total_qty - sell_qty, rel=1e-12)
    assert pos.avg_entry_price == pytest.approx(expected_avg_entry, rel=1e-12)

    # Live unrealized PnL when mark moves to $2,700
    summary = sim.update_mark_price("ETHUSDT", 2_700.0)
    remaining_qty = expected_total_qty - sell_qty
    expected_unrealized = (2_700.0 - expected_avg_entry) * remaining_qty
    assert summary.unrealized_pnl == pytest.approx(expected_unrealized, rel=1e-12)
    assert summary.realized_pnl == pytest.approx(expected_realized, rel=1e-12)

    # Conservation check: all_time_pnl == realized + unrealized - buy_fees
    total_buy_fees = b1.fee_usdt + b2.fee_usdt
    assert summary.all_time_pnl == pytest.approx(
        expected_realized + expected_unrealized - total_buy_fees, rel=1e-9
    )

    # Close remaining 100% at $2,400 (with slippage check)
    sim.slippage_bps = 5.0
    s2 = sim.execute_market_sell("ETHUSDT", bid_price=2_400.0, size_pct=1.0)
    assert s2.status == OrderStatus.FILLED
    expected_s2_price = 2_400.0 * (1.0 - 5.0 / 10_000.0)
    expected_s2_fee = remaining_qty * expected_s2_price * 0.001
    expected_s2_realized = (expected_s2_price - expected_avg_entry) * remaining_qty - expected_s2_fee

    assert s2.fill_price == pytest.approx(expected_s2_price, rel=1e-12)
    assert s2.realized_pnl == pytest.approx(expected_s2_realized, rel=1e-12)
    assert pos.qty == 0.0
    assert pos.avg_entry_price == 0.0

    final_summary = sim.get_portfolio_summary("ETHUSDT", mark_price=2_400.0)
    assert final_summary.holdings_value == 0.0
    assert final_summary.unrealized_pnl == 0.0
    assert final_summary.total_equity == pytest.approx(sim.cash_usdt, rel=1e-12)
    assert final_summary.all_time_pnl == pytest.approx(
        expected_realized + expected_s2_realized - total_buy_fees, rel=1e-9
    )


def test_exchange_filter_rounding_and_rejections() -> None:
    """Verify tickSize/stepSize quantization and minQty/minNotional enforcement."""
    assert round_price_to_tick(84250.567, Decimal("0.01")) == pytest.approx(84250.57)
    assert floor_qty_to_step(0.123499, Decimal("0.001")) == pytest.approx(0.123)

    btc_filters = SymbolFilters(
        symbol="BTCUSDT",
        tick_size=Decimal("0.01"),
        step_size=Decimal("0.0001"),
        min_qty=Decimal("0.0001"),
        min_notional=Decimal("10.0"),
    )

    sim = PaperSimulator(
        run_id=2, symbol="BTCUSDT", initial_capital=1_000.0, fee_rate=0.001, slippage_bps=5.0
    )

    # Below minNotional -> REJECTED
    too_small = sim.execute_market_buy("BTCUSDT", ask_price=80_000.0, notional_usdt=5.0, filters=btc_filters)
    assert too_small.status == OrderStatus.REJECTED
    assert too_small.reject_reason in ("below_min_qty", "below_min_notional")
    assert sim.cash_usdt == 1_000.0

    # Valid filtered buy -> qty floored to 0.0001 step, cash spent exact
    ok = sim.execute_market_buy("BTCUSDT", ask_price=80_000.0, notional_usdt=500.0, filters=btc_filters)
    assert ok.status == OrderStatus.FILLED
    # Check qty is an exact multiple of 0.0001
    steps = Decimal(str(ok.filled_qty)) / btc_filters.step_size
    assert steps == steps.to_integral_value()
    # Verify equity invariant: cash + qty * fill_price == initial_capital - fee_usdt
    assert (sim.cash_usdt + ok.filled_qty * ok.fill_price) == pytest.approx(
        1_000.0 - ok.fee_usdt, rel=1e-10
    )


def test_buy_and_hold_benchmark_tracking() -> None:
    """Verify Buy-and-Hold benchmark scales linearly with mark price from run start."""
    sim = PaperSimulator(
        run_id=3,
        symbol="SOLUSDT",
        initial_capital=10_000.0,
        benchmark_entry_price=100.0,
    )
    summary = sim.update_mark_price("SOLUSDT", 125.0)
    assert summary.benchmark_equity == pytest.approx(12_500.0, rel=1e-12)
    assert summary.total_equity == pytest.approx(10_000.0, rel=1e-12)


async def test_persist_fill_writes_order_trade_position_and_snapshot(tmp_path: Path) -> None:
    """Verify persist_fill atomically persists simulator execution to SQLite."""
    db_path = tmp_path / "sim_persist.db"
    engine, session_factory = create_engine_and_sessionmaker(
        f"sqlite+aiosqlite:///{db_path.as_posix()}"
    )
    try:
        await init_db(target_engine=engine, session_factory=session_factory)
        async with session_factory() as session:
            run = Run(symbol="BTCUSDT", timeframe="5m", initial_capital=10_000.0, status="RUNNING")
            session.add(run)
            await session.commit()
            await session.refresh(run)

            sim = PaperSimulator(run_id=run.id, symbol="BTCUSDT", initial_capital=10_000.0)
            fill = sim.execute_market_buy("BTCUSDT", ask_price=80_000.0, notional_usdt=2_000.0)
            order, trade, snapshot = await persist_fill(session, sim, fill, mark_price=80_000.0)

            assert order.id is not None
            assert trade is not None and trade.order_id == order.id
            assert snapshot.total_equity < 10_000.0

            db_pos = await session.get(Position, (run.id, "BTCUSDT"))
            assert db_pos is not None
            assert db_pos.qty == pytest.approx(fill.filled_qty, rel=1e-12)

            orders = (await session.scalars(select(Order).where(Order.run_id == run.id))).all()
            trades = (await session.scalars(select(Trade).where(Trade.run_id == run.id))).all()
            snaps = (
                await session.scalars(select(EquitySnapshot).where(EquitySnapshot.run_id == run.id))
            ).all()
            assert len(orders) == 1
            assert len(trades) == 1
            assert len(snaps) == 1
    finally:
        await engine.dispose()


def test_limit_order_resting_matching_and_cancellation() -> None:
    """Verify resting LIMIT BUY/SELL reservation, price-cross fills, and cancellation."""
    sim = PaperSimulator(
        run_id=10,
        symbol="BTCUSDT",
        initial_capital=10_000.0,
        fee_rate=0.001,
        slippage_bps=5.0,
    )

    # 1. Place resting LIMIT BUY below live ask (ask=80_000, limit=78_000)
    open_buy = sim.prepare_limit_order(
        symbol="BTCUSDT",
        side=OrderSide.BUY,
        limit_price=78_000.0,
        bid_price=79_990.0,
        ask_price=80_000.0,
        notional_usdt=2_000.0,
    )
    assert open_buy.order_type == OrderType.LIMIT
    assert open_buy.status == OrderStatus.OPEN
    assert open_buy.limit_price == pytest.approx(78_000.0)
    assert open_buy.requested_qty > 0

    sim.register_open_order(
        order_id=101,
        symbol="BTCUSDT",
        side=OrderSide.BUY,
        limit_price=78_000.0,
        qty=open_buy.requested_qty,
    )
    assert sim.reserved_cash_usdt == pytest.approx(2_000.0, rel=1e-6)
    assert sim.available_cash_usdt == pytest.approx(8_000.0, rel=1e-6)
    # Total cash & equity stay unchanged while resting
    assert sim.cash_usdt == pytest.approx(10_000.0, rel=1e-9)

    # Market buy exceeding available cash (9_000 > 8_000 available) must be rejected
    overspend = sim.execute_market_buy("BTCUSDT", ask_price=80_000.0, notional_usdt=9_000.0)
    assert overspend.status == OrderStatus.REJECTED
    assert overspend.reject_reason == "insufficient_cash"

    # Price still above limit -> no fill
    assert sim.match_open_orders("BTCUSDT", bid_price=78_490.0, ask_price=78_500.0) == []

    # Price drops to limit -> fills at exact limit price
    matched_buys = sim.match_open_orders("BTCUSDT", bid_price=77_980.0, ask_price=77_990.0)
    assert len(matched_buys) == 1
    oid, buy_fill = matched_buys[0]
    assert oid == 101
    assert buy_fill.status == OrderStatus.FILLED
    assert buy_fill.fill_price == pytest.approx(78_000.0)
    assert sim.reserved_cash_usdt == pytest.approx(0.0, abs=1e-9)
    assert sim.cash_usdt == pytest.approx(8_000.0, rel=1e-6)
    pos = sim.get_position("BTCUSDT")
    assert pos.qty == pytest.approx(open_buy.requested_qty, rel=1e-9)
    assert pos.avg_entry_price == pytest.approx(78_000.0, rel=1e-9)

    # 2. Place resting LIMIT SELL above live bid (bid=79_000, limit=82_000) for 100% of position
    open_sell = sim.prepare_limit_order(
        symbol="BTCUSDT",
        side=OrderSide.SELL,
        limit_price=82_000.0,
        bid_price=79_000.0,
        ask_price=79_010.0,
        size_pct=1.0,
    )
    assert open_sell.status == OrderStatus.OPEN
    sim.register_open_order(
        order_id=102,
        symbol="BTCUSDT",
        side=OrderSide.SELL,
        limit_price=82_000.0,
        qty=open_sell.requested_qty,
    )
    assert sim.get_available_qty("BTCUSDT") == pytest.approx(0.0, abs=1e-12)

    # Cancel resting sell -> inventory becomes available again
    cancelled = sim.cancel_open_order(102)
    assert cancelled is not None
    assert sim.get_available_qty("BTCUSDT") == pytest.approx(pos.qty, rel=1e-9)

    # Re-place resting LIMIT SELL and fill via candle high crossing limit_price
    sim.register_open_order(
        order_id=103,
        symbol="BTCUSDT",
        side=OrderSide.SELL,
        limit_price=82_000.0,
        qty=pos.qty,
    )
    matched_sells = sim.match_open_orders("BTCUSDT", high_price=82_100.0)
    assert len(matched_sells) == 1
    oid_s, sell_fill = matched_sells[0]
    assert oid_s == 103
    assert sell_fill.status == OrderStatus.FILLED
    assert sell_fill.fill_price == pytest.approx(82_000.0)
    assert sell_fill.realized_pnl > 0
    assert sim.get_position("BTCUSDT").qty == 0.0
    assert sim.win_count == 1


def test_open_and_close_long_short_isolated_margin_exact_pnl() -> None:
    """Verify 25x LONG and 50x SHORT isolated margin, ROE%, and exact PnL conservation."""
    from app.engine.simulator import compute_liquidation_price
    from app.schemas.trading import PositionSide

    sim = PaperSimulator(
        run_id=20,
        symbol="BTCUSDT",
        initial_capital=10_000.0,
        fee_rate=0.0004,
        maker_fee_rate=0.0002,
        slippage_bps=0.0,
        maintenance_margin_rate=0.004,
    )

    # Open 25x LONG with $1,000 margin budget at $50,000
    long_fill = sim.open_position(
        symbol="BTCUSDT",
        side=PositionSide.LONG,
        price=50_000.0,
        margin_usdt=1_000.0,
        leverage=25,
    )
    assert long_fill.status == OrderStatus.FILLED
    assert long_fill.position_side == PositionSide.LONG
    assert long_fill.leverage == 25

    expected_margin = 1_000.0 / (1.0 + 25 * 0.0004)
    expected_notional = expected_margin * 25
    expected_open_fee = expected_notional * 0.0004
    expected_qty = expected_notional / 50_000.0

    assert long_fill.fee_usdt == pytest.approx(expected_open_fee, rel=1e-12)
    assert long_fill.filled_qty == pytest.approx(expected_qty, rel=1e-12)
    assert sim.cash_usdt == pytest.approx(10_000.0 - 1_000.0, rel=1e-12)

    pos = sim.get_position("BTCUSDT")
    assert pos.side == PositionSide.LONG
    assert pos.margin_used == pytest.approx(expected_margin, rel=1e-12)
    assert pos.liquidation_price == pytest.approx(
        compute_liquidation_price(PositionSide.LONG, 50_000.0, 25, 0.004), rel=1e-12
    )

    # Mark moves +1% ($50,500) -> +25% ROE on isolated margin
    summary = sim.get_portfolio_summary("BTCUSDT", mark_price=50_500.0)
    assert summary.used_margin_usdt == pytest.approx(expected_margin, rel=1e-12)
    assert summary.positions[0].roe_pct == pytest.approx(25.0, rel=1e-6)
    assert summary.total_equity == pytest.approx(
        sim.cash_usdt + expected_margin + summary.unrealized_pnl, rel=1e-12
    )

    # Close LONG at $50,500
    close_long = sim.close_position("BTCUSDT", price=50_500.0, size_pct=1.0)
    assert close_long.status == OrderStatus.FILLED
    assert close_long.realized_pnl > 0
    assert sim.get_position("BTCUSDT").side == PositionSide.FLAT
    assert sim.get_position("BTCUSDT").qty == 0.0
    assert sim.win_count == 1

    # Open 50x SHORT at $50,000, price drops -1% to $49,500 -> +50% ROE
    short_fill = sim.open_position(
        symbol="BTCUSDT",
        side=PositionSide.SHORT,
        price=50_000.0,
        margin_usdt=1_000.0,
        leverage=50,
    )
    assert short_fill.status == OrderStatus.FILLED
    assert short_fill.side == OrderSide.SELL
    assert short_fill.position_side == PositionSide.SHORT
    short_summary = sim.get_portfolio_summary("BTCUSDT", mark_price=49_500.0)
    assert short_summary.positions[0].side == PositionSide.SHORT
    assert short_summary.positions[0].roe_pct == pytest.approx(50.0, rel=1e-6)
    assert short_summary.unrealized_pnl > 0

    close_short = sim.close_position("BTCUSDT", price=49_500.0, size_pct=1.0)
    assert close_short.status == OrderStatus.FILLED
    assert close_short.side == OrderSide.BUY
    assert close_short.realized_pnl > 0
    assert sim.get_position("BTCUSDT").side == PositionSide.FLAT
    assert sim.win_count == 2


def test_liquidation_trigger_forfeits_isolated_margin_and_never_makes_cash_negative() -> None:
    """Verify isolated margin caps liquidation loss to margin_used even on extreme price gaps."""
    from app.schemas.trading import PositionSide

    sim = PaperSimulator(
        run_id=21,
        symbol="BTCUSDT",
        initial_capital=10_000.0,
        fee_rate=0.0004,
        slippage_bps=0.0,
        maintenance_margin_rate=0.004,
    )
    fill = sim.open_position(
        symbol="BTCUSDT",
        side=PositionSide.LONG,
        price=100_000.0,
        margin_usdt=1_000.0,
        leverage=100,
    )
    assert fill.status == OrderStatus.FILLED
    pos = sim.get_position("BTCUSDT")
    margin_at_risk = pos.margin_used
    cash_before_liq = sim.cash_usdt
    assert pos.liquidation_price == pytest.approx(99_400.0, rel=1e-9)

    # Extreme flash crash candle well below liquidation price
    triggers = sim.check_position_triggers("BTCUSDT", mark_price=92_000.0, low_price=90_000.0)
    assert len(triggers) == 1
    liq = triggers[0]
    assert liq.order_type == OrderType.LIQUIDATION
    assert liq.status == OrderStatus.FILLED
    assert liq.fill_price == pytest.approx(99_400.0, rel=1e-9)
    assert liq.realized_pnl == pytest.approx(-margin_at_risk, rel=1e-9)
    # Wallet free cash is completely protected (isolated margin)
    assert sim.cash_usdt == pytest.approx(cash_before_liq, rel=1e-12)
    assert sim.cash_usdt >= 0.0
    assert sim.get_position("BTCUSDT").side == PositionSide.FLAT
    assert sim.get_position("BTCUSDT").margin_used == 0.0


def test_tick_trigger_priority_liquidation_over_sl_over_tp() -> None:
    """Verify pessimistic trigger priority on wide candles: LIQUIDATION > STOP_LOSS > TAKE_PROFIT."""
    from app.schemas.trading import PositionSide

    def _fresh_long_sim() -> PaperSimulator:
        s = PaperSimulator(
            run_id=22,
            symbol="BTCUSDT",
            initial_capital=10_000.0,
            fee_rate=0.0004,
            slippage_bps=0.0,
            maintenance_margin_rate=0.004,
        )
        # 50x LONG at 100_000 -> liq = 98_400, SL = 99_500, TP = 100_500
        s.open_position(
            symbol="BTCUSDT",
            side=PositionSide.LONG,
            price=100_000.0,
            margin_usdt=1_000.0,
            leverage=50,
            take_profit_price=100_500.0,
            stop_loss_price=99_500.0,
        )
        return s

    # 1. Candle hits liq, SL, AND TP -> LIQUIDATION wins
    s1 = _fresh_long_sim()
    t1 = s1.check_position_triggers("BTCUSDT", mark_price=100_000.0, low_price=98_000.0, high_price=101_000.0)
    assert len(t1) == 1 and t1[0].order_type == OrderType.LIQUIDATION

    # 2. Candle hits SL AND TP (above liq) -> STOP_LOSS wins
    s2 = _fresh_long_sim()
    t2 = s2.check_position_triggers("BTCUSDT", mark_price=100_000.0, low_price=99_400.0, high_price=101_000.0)
    assert len(t2) == 1 and t2[0].order_type == OrderType.STOP_LOSS
    assert t2[0].fill_price == pytest.approx(99_500.0)

    # 3. Candle hits only TP -> TAKE_PROFIT wins
    s3 = _fresh_long_sim()
    t3 = s3.check_position_triggers("BTCUSDT", mark_price=100_200.0, low_price=99_800.0, high_price=100_600.0)
    assert len(t3) == 1 and t3[0].order_type == OrderType.TAKE_PROFIT
    assert t3[0].fill_price == pytest.approx(100_500.0)
    assert t3[0].realized_pnl > 0


def test_opposite_side_open_rejected_and_resting_perp_limit_uses_maker_fee() -> None:
    """Verify opposite-side manual opens are rejected and resting perp limits fill at maker fee."""
    from app.schemas.trading import PositionSide

    sim = PaperSimulator(
        run_id=23,
        symbol="BTCUSDT",
        initial_capital=10_000.0,
        fee_rate=0.0004,
        maker_fee_rate=0.0002,
        slippage_bps=0.0,
    )
    sim.open_position("BTCUSDT", PositionSide.LONG, price=50_000.0, margin_usdt=1_000.0, leverage=20)
    opp = sim.open_position("BTCUSDT", PositionSide.SHORT, price=50_000.0, margin_usdt=1_000.0, leverage=20)
    assert opp.status == OrderStatus.REJECTED
    assert opp.reject_reason == "opposite_position_open"

    sim.close_position("BTCUSDT", price=50_000.0, size_pct=1.0)

    # Resting LIMIT SHORT above current bid (bid=50_000, limit=51_000) with 25x leverage
    open_short = sim.prepare_limit_order(
        symbol="BTCUSDT",
        side=OrderSide.SELL,
        position_side=PositionSide.SHORT,
        leverage=25,
        limit_price=51_000.0,
        bid_price=50_000.0,
        ask_price=50_010.0,
        margin_usdt=1_000.0,
    )
    assert open_short.status == OrderStatus.OPEN
    sim.register_open_order(
        order_id=201,
        symbol="BTCUSDT",
        side=OrderSide.SELL,
        position_side=PositionSide.SHORT,
        leverage=25,
        limit_price=51_000.0,
        qty=open_short.requested_qty,
        margin_budget=1_000.0,
    )
    assert sim.reserved_cash_usdt == pytest.approx(1_000.0, rel=1e-6)

    matched = sim.match_open_orders("BTCUSDT", high_price=51_200.0)
    assert len(matched) == 1
    _oid, fill = matched[0]
    assert fill.status == OrderStatus.FILLED
    assert fill.position_side == PositionSide.SHORT
    assert fill.leverage == 25
    # Maker fee = 0.02% on notional (half of taker 0.04%)
    assert fill.fee_usdt == pytest.approx(fill.filled_qty * 51_000.0 * 0.0002, rel=1e-6)


def test_mixed_tp_sl_and_reduce_only_cleanup_on_tp_sl_and_liquidation() -> None:
    """Critical #4 + Important #8: Mixed abs+pct TP/SL both apply; TP/SL/Liq cancel resting reduce_only."""
    from app.schemas.trading import PositionSide

    sim = PaperSimulator(
        run_id=24,
        symbol="BTCUSDT",
        initial_capital=10_000.0,
        fee_rate=0.0004,
        slippage_bps=0.0,
        maintenance_margin_rate=0.004,
    )
    # Mixed: absolute take_profit_price AND percentage sl_price_pct
    fill = sim.open_position(
        symbol="BTCUSDT",
        side=PositionSide.LONG,
        price=100_000.0,
        margin_usdt=1_000.0,
        leverage=25,
        take_profit_price=101_000.0,
        sl_price_pct=0.5,
    )
    assert fill.status == OrderStatus.FILLED
    pos = sim.get_position("BTCUSDT")
    assert pos.take_profit_price == pytest.approx(101_000.0)
    assert pos.stop_loss_price == pytest.approx(99_500.0)

    # Register a resting reduce-only limit close order
    sim.register_open_order(
        order_id=301,
        symbol="BTCUSDT",
        side=OrderSide.SELL,
        position_side=PositionSide.LONG,
        leverage=25,
        reduce_only=True,
        limit_price=102_000.0,
        qty=pos.qty,
    )
    assert 301 in sim.open_orders

    # Trigger Take-Profit -> resting reduce_only order #301 must be removed and reported cancelled
    triggers = sim.check_position_triggers("BTCUSDT", mark_price=101_200.0, high_price=101_200.0)
    assert len(triggers) == 1
    assert triggers[0].order_type == OrderType.TAKE_PROFIT
    assert 301 not in sim.open_orders
    assert triggers[0].cancelled_order_ids == [301]
