"""Deterministic spot-only paper trading simulator and PnL accounting engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import EquitySnapshot, Order, Position, Trade
from app.schemas.market import SymbolFilters
from app.schemas.trading import (
    Action,
    OrderSide,
    OrderStatus,
    OrderType,
    PortfolioSummary,
    PositionOut,
)


def round_price_to_tick(
    price: float,
    tick_size: Decimal,
    rounding: str = ROUND_HALF_UP,
) -> float:
    """Quantize a price to an exchange PRICE_FILTER tickSize."""
    if tick_size <= 0:
        return price
    d_price = Decimal(str(price))
    steps = (d_price / tick_size).to_integral_value(rounding=rounding)
    return float(steps * tick_size)


def floor_qty_to_step(qty: float, step_size: Decimal) -> float:
    """Floor an order quantity to an exchange LOT_SIZE stepSize (never rounds up)."""
    if step_size <= 0:
        return qty
    if qty <= 0:
        return 0.0
    d_qty = Decimal(str(qty))
    steps = (d_qty / step_size).to_integral_value(rounding=ROUND_DOWN)
    return float(steps * step_size)


@dataclass
class PositionState:
    """In-memory spot position state for a single symbol."""

    symbol: str
    qty: float = 0.0
    avg_entry_price: float = 0.0


@dataclass
class FillResult:
    """Outcome of a simulated order execution attempt."""

    symbol: str
    side: OrderSide
    order_type: OrderType
    status: OrderStatus
    requested_qty: float
    filled_qty: float
    fill_price: float | None
    fee_usdt: float
    realized_pnl: float
    reject_reason: str | None
    executed_at: datetime


class PaperSimulator:
    """Deterministic long-only spot paper-trading engine with exact PnL accounting."""

    def __init__(
        self,
        run_id: int,
        symbol: str,
        initial_capital: float = 10_000.0,
        fee_rate: float = 0.001,
        slippage_bps: float = 5.0,
        benchmark_entry_price: float | None = None,
    ) -> None:
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if not (0.0 <= fee_rate < 1.0):
            raise ValueError("fee_rate must be in [0, 1)")
        if slippage_bps < 0:
            raise ValueError("slippage_bps must be non-negative")

        self.run_id = run_id
        self.symbol = symbol.upper()
        self.initial_capital = float(initial_capital)
        self.cash_usdt = float(initial_capital)
        self.fee_rate = float(fee_rate)
        self.slippage_bps = float(slippage_bps)
        self.realized_pnl = 0.0
        self.benchmark_entry_price: float | None = benchmark_entry_price
        self.positions: dict[str, PositionState] = {}
        self.last_mark_prices: dict[str, float] = {}
        self.trade_count = 0
        self.closed_trade_count = 0
        self.win_count = 0

    def get_position(self, symbol: str | None = None) -> PositionState:
        """Return the PositionState for a symbol (initializing a zero position if absent)."""
        sym = (symbol or self.symbol).upper()
        if sym not in self.positions:
            self.positions[sym] = PositionState(symbol=sym)
        return self.positions[sym]

    def update_mark_price(self, symbol: str, mark_price: float) -> PortfolioSummary:
        """Update latest mark price for live unrealized PnL and benchmark calculation."""
        sym = symbol.upper()
        if mark_price > 0:
            self.last_mark_prices[sym] = float(mark_price)
            if sym == self.symbol and self.benchmark_entry_price is None:
                self.benchmark_entry_price = float(mark_price)
        return self.get_portfolio_summary(symbol=self.symbol)

    def get_portfolio_summary(
        self,
        symbol: str | None = None,
        mark_price: float | None = None,
    ) -> PortfolioSummary:
        """Compute exact unrealized PnL, realized PnL, total equity, and benchmark."""
        sym = (symbol or self.symbol).upper()
        if mark_price is not None and mark_price > 0:
            self.last_mark_prices[sym] = float(mark_price)
            if sym == self.symbol and self.benchmark_entry_price is None:
                self.benchmark_entry_price = float(mark_price)

        pos = self.get_position(sym)
        sym_mark = self.last_mark_prices.get(sym, pos.avg_entry_price)

        holdings_value = 0.0
        unrealized_pnl = 0.0
        open_positions: list[PositionOut] = []
        for p_sym, p_state in self.positions.items():
            if p_state.qty <= 0:
                continue
            p_mark = self.last_mark_prices.get(p_sym, p_state.avg_entry_price)
            p_val = p_state.qty * p_mark
            p_cost = p_state.qty * p_state.avg_entry_price
            p_unrealized = (p_mark - p_state.avg_entry_price) * p_state.qty
            p_unrealized_pct = (p_unrealized / p_cost * 100.0) if p_cost > 0 else 0.0
            holdings_value += p_val
            unrealized_pnl += p_unrealized
            open_positions.append(
                PositionOut(
                    symbol=p_sym,
                    qty=p_state.qty,
                    avg_entry_price=p_state.avg_entry_price,
                    mark_price=p_mark,
                    market_value=p_val,
                    unrealized_pnl=p_unrealized,
                    unrealized_pnl_pct=p_unrealized_pct,
                )
            )

        total_equity = self.cash_usdt + holdings_value
        all_time_pnl = total_equity - self.initial_capital
        all_time_pnl_pct = (
            (all_time_pnl / self.initial_capital) * 100.0 if self.initial_capital > 0 else 0.0
        )

        total_cost_basis = sum(
            p.qty * p.avg_entry_price for p in self.positions.values() if p.qty > 0
        )
        unrealized_pnl_pct = (
            (unrealized_pnl / total_cost_basis) * 100.0 if total_cost_basis > 0 else 0.0
        )

        if self.benchmark_entry_price and self.benchmark_entry_price > 0 and sym_mark > 0:
            benchmark_equity = self.initial_capital * (sym_mark / self.benchmark_entry_price)
        else:
            benchmark_equity = self.initial_capital

        cash_pct = (self.cash_usdt / total_equity) if total_equity > 0 else 0.0
        position_pct = (holdings_value / total_equity) if total_equity > 0 else 0.0
        win_rate = (
            (self.win_count / self.closed_trade_count) * 100.0
            if self.closed_trade_count > 0
            else 0.0
        )

        return PortfolioSummary(
            run_id=self.run_id,
            symbol=sym,
            cash_usdt=self.cash_usdt,
            position_qty=pos.qty,
            avg_entry_price=pos.avg_entry_price,
            mark_price=sym_mark,
            holdings_value=holdings_value,
            unrealized_pnl=unrealized_pnl,
            unrealized_pnl_pct=unrealized_pnl_pct,
            realized_pnl=self.realized_pnl,
            all_time_pnl=all_time_pnl,
            all_time_pnl_pct=all_time_pnl_pct,
            total_equity=total_equity,
            initial_capital=self.initial_capital,
            benchmark_equity=benchmark_equity,
            cash_pct=cash_pct,
            position_pct=position_pct,
            trade_count=self.trade_count,
            closed_trade_count=self.closed_trade_count,
            win_count=self.win_count,
            win_rate=win_rate,
            positions=open_positions,
        )

    def execute_market_buy(
        self,
        symbol: str,
        ask_price: float,
        notional_usdt: float,
        filters: SymbolFilters | None = None,
        timestamp: datetime | None = None,
    ) -> FillResult:
        """Simulate a spot market BUY filled against live ask + slippage with fee deduction."""
        sym = symbol.upper()
        now = timestamp or datetime.now(UTC)

        if ask_price <= 0:
            return self._rejected(sym, OrderSide.BUY, 0.0, "invalid_ask_price", now)
        if notional_usdt <= 0:
            return self._rejected(sym, OrderSide.BUY, 0.0, "invalid_notional", now)
        if notional_usdt > self.cash_usdt + 1e-9:
            return self._rejected(sym, OrderSide.BUY, 0.0, "insufficient_cash", now)

        spend_budget = min(float(notional_usdt), self.cash_usdt)
        raw_fill_price = float(ask_price) * (1.0 + self.slippage_bps / 10_000.0)
        fill_price = (
            round_price_to_tick(raw_fill_price, filters.tick_size)
            if filters and filters.tick_size > 0
            else raw_fill_price
        )

        fee_usdt = spend_budget * self.fee_rate
        raw_qty = (spend_budget - fee_usdt) / fill_price
        requested_qty = raw_qty

        if filters is not None:
            qty = floor_qty_to_step(raw_qty, filters.step_size)
            if qty <= 0 or qty < float(filters.min_qty):
                return self._rejected(sym, OrderSide.BUY, requested_qty, "below_min_qty", now)
            net_notional = qty * fill_price
            if net_notional < float(filters.min_notional):
                return self._rejected(sym, OrderSide.BUY, requested_qty, "below_min_notional", now)
            actual_gross = min(net_notional / (1.0 - self.fee_rate), self.cash_usdt)
            fee_usdt = actual_gross * self.fee_rate
            cash_spent = actual_gross
        else:
            qty = raw_qty
            cash_spent = spend_budget

        self.cash_usdt = max(0.0, self.cash_usdt - cash_spent)

        pos = self.get_position(sym)
        old_qty = pos.qty
        old_avg = pos.avg_entry_price
        new_qty = old_qty + qty
        pos.avg_entry_price = ((old_qty * old_avg) + (qty * fill_price)) / new_qty
        pos.qty = new_qty

        if sym not in self.last_mark_prices:
            self.last_mark_prices[sym] = fill_price
        if sym == self.symbol and self.benchmark_entry_price is None:
            self.benchmark_entry_price = float(ask_price)

        self.trade_count += 1
        return FillResult(
            symbol=sym,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            status=OrderStatus.FILLED,
            requested_qty=requested_qty,
            filled_qty=qty,
            fill_price=fill_price,
            fee_usdt=fee_usdt,
            realized_pnl=0.0,
            reject_reason=None,
            executed_at=now,
        )

    def execute_market_sell(
        self,
        symbol: str,
        bid_price: float,
        qty: float | None = None,
        size_pct: float | None = None,
        filters: SymbolFilters | None = None,
        timestamp: datetime | None = None,
    ) -> FillResult:
        """Simulate a spot market SELL filled against live bid - slippage with realized PnL."""
        sym = symbol.upper()
        now = timestamp or datetime.now(UTC)
        pos = self.get_position(sym)

        if bid_price <= 0:
            return self._rejected(sym, OrderSide.SELL, 0.0, "invalid_bid_price", now)
        if pos.qty <= 0:
            return self._rejected(sym, OrderSide.SELL, 0.0, "no_position_to_sell", now)

        if qty is not None:
            requested_qty = float(qty)
        elif size_pct is not None:
            requested_qty = pos.qty * float(size_pct)
        else:
            return self._rejected(sym, OrderSide.SELL, 0.0, "missing_sell_amount", now)

        if requested_qty <= 0:
            return self._rejected(sym, OrderSide.SELL, requested_qty, "invalid_qty", now)
        if requested_qty > pos.qty + 1e-12:
            return self._rejected(sym, OrderSide.SELL, requested_qty, "insufficient_position", now)

        sell_qty = min(requested_qty, pos.qty)
        raw_fill_price = float(bid_price) * (1.0 - self.slippage_bps / 10_000.0)
        fill_price = (
            round_price_to_tick(raw_fill_price, filters.tick_size)
            if filters and filters.tick_size > 0
            else raw_fill_price
        )

        if filters is not None:
            sell_qty = floor_qty_to_step(sell_qty, filters.step_size)
            if sell_qty <= 0 or sell_qty < float(filters.min_qty):
                return self._rejected(sym, OrderSide.SELL, requested_qty, "below_min_qty", now)
            if sell_qty * fill_price < float(filters.min_notional):
                return self._rejected(sym, OrderSide.SELL, requested_qty, "below_min_notional", now)

        gross_usdt = sell_qty * fill_price
        fee_usdt = gross_usdt * self.fee_rate
        realized_pnl = (fill_price - pos.avg_entry_price) * sell_qty - fee_usdt

        self.cash_usdt += gross_usdt - fee_usdt
        self.realized_pnl += realized_pnl

        remaining_qty = pos.qty - sell_qty
        if remaining_qty <= 1e-12:
            pos.qty = 0.0
            pos.avg_entry_price = 0.0
        else:
            pos.qty = remaining_qty

        if sym not in self.last_mark_prices:
            self.last_mark_prices[sym] = fill_price
        if sym == self.symbol and self.benchmark_entry_price is None:
            self.benchmark_entry_price = float(bid_price)

        self.trade_count += 1
        self.closed_trade_count += 1
        if realized_pnl > 0:
            self.win_count += 1

        return FillResult(
            symbol=sym,
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            status=OrderStatus.FILLED,
            requested_qty=requested_qty,
            filled_qty=sell_qty,
            fill_price=fill_price,
            fee_usdt=fee_usdt,
            realized_pnl=realized_pnl,
            reject_reason=None,
            executed_at=now,
        )

    def execute_action(
        self,
        action: Action,
        size_pct: float,
        bid_price: float,
        ask_price: float,
        symbol: str | None = None,
        filters: SymbolFilters | None = None,
        timestamp: datetime | None = None,
    ) -> FillResult | None:
        """Execute a BUY or SELL action sized by percentage of cash or position."""
        sym = (symbol or self.symbol).upper()
        if action == Action.HOLD:
            return None
        if action == Action.BUY:
            return self.execute_market_buy(
                symbol=sym,
                ask_price=ask_price,
                notional_usdt=self.cash_usdt * size_pct,
                filters=filters,
                timestamp=timestamp,
            )
        if action == Action.SELL:
            return self.execute_market_sell(
                symbol=sym,
                bid_price=bid_price,
                size_pct=size_pct,
                filters=filters,
                timestamp=timestamp,
            )
        return None

    def build_equity_snapshot(
        self,
        mark_price: float | None = None,
        timestamp: datetime | None = None,
    ) -> EquitySnapshot:
        """Construct an EquitySnapshot ORM row from current simulator state."""
        summary = self.get_portfolio_summary(symbol=self.symbol, mark_price=mark_price)
        return EquitySnapshot(
            run_id=self.run_id,
            timestamp=timestamp or datetime.now(UTC),
            cash_usdt=summary.cash_usdt,
            holdings_value=summary.holdings_value,
            unrealized_pnl=summary.unrealized_pnl,
            realized_pnl=summary.realized_pnl,
            total_equity=summary.total_equity,
            benchmark_equity=summary.benchmark_equity,
        )

    @staticmethod
    def _rejected(
        symbol: str,
        side: OrderSide,
        requested_qty: float,
        reason: str,
        timestamp: datetime,
    ) -> FillResult:
        return FillResult(
            symbol=symbol,
            side=side,
            order_type=OrderType.MARKET,
            status=OrderStatus.REJECTED,
            requested_qty=requested_qty,
            filled_qty=0.0,
            fill_price=None,
            fee_usdt=0.0,
            realized_pnl=0.0,
            reject_reason=reason,
            executed_at=timestamp,
        )


async def persist_fill(
    session: AsyncSession,
    simulator: PaperSimulator,
    result: FillResult,
    mark_price: float | None = None,
) -> tuple[Order, Trade | None, EquitySnapshot]:
    """Persist an order fill (or rejection), resulting trade, position, and equity snapshot."""
    order = Order(
        run_id=simulator.run_id,
        symbol=result.symbol,
        side=result.side.value,
        order_type=result.order_type.value,
        status=result.status.value,
        requested_qty=result.requested_qty,
        filled_qty=result.filled_qty,
        limit_price=None,
        avg_fill_price=result.fill_price,
        fee_usdt=result.fee_usdt,
        reject_reason=result.reject_reason,
        created_at=result.executed_at,
        filled_at=result.executed_at if result.status == OrderStatus.FILLED else None,
    )
    session.add(order)
    await session.flush()

    trade: Trade | None = None
    if result.status == OrderStatus.FILLED and result.fill_price is not None:
        trade = Trade(
            run_id=simulator.run_id,
            order_id=order.id,
            symbol=result.symbol,
            side=result.side.value,
            qty=result.filled_qty,
            price=result.fill_price,
            fee_usdt=result.fee_usdt,
            realized_pnl=result.realized_pnl,
            executed_at=result.executed_at,
        )
        session.add(trade)

        pos_state = simulator.get_position(result.symbol)
        db_pos = await session.get(Position, (simulator.run_id, result.symbol))
        if db_pos is None:
            db_pos = Position(
                run_id=simulator.run_id,
                symbol=result.symbol,
                qty=pos_state.qty,
                avg_entry_price=pos_state.avg_entry_price,
                updated_at=result.executed_at,
            )
            session.add(db_pos)
        else:
            db_pos.qty = pos_state.qty
            db_pos.avg_entry_price = pos_state.avg_entry_price
            db_pos.updated_at = result.executed_at

    snapshot = simulator.build_equity_snapshot(
        mark_price=mark_price or result.fill_price,
        timestamp=result.executed_at,
    )
    session.add(snapshot)
    await session.commit()
    await session.refresh(order)
    if trade is not None:
        await session.refresh(trade)
    await session.refresh(snapshot)
    return order, trade, snapshot
