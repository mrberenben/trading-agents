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
from app.schemas.trading import OrderStatus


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
