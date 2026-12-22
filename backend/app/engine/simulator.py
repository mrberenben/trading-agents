"""Deterministic isolated-margin Long+Short perpetual paper-trading simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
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
    PositionSide,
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


def compute_liquidation_price(
    side: PositionSide,
    entry_price: float,
    leverage: int,
    mmr: float = 0.004,
) -> float | None:
    """Compute simplified isolated-margin liquidation price for a leveraged position."""
    if entry_price <= 0 or leverage <= 1 or side == PositionSide.FLAT:
        return None
    inv_lev = 1.0 / float(leverage)
    if side == PositionSide.LONG:
        liq = entry_price * (1.0 - inv_lev + mmr)
        return max(0.0, liq)
    return entry_price * (1.0 + inv_lev - mmr)


def compute_tp_sl_prices(
    side: PositionSide,
    entry_price: float,
    tp_price_pct: float | None = None,
    sl_price_pct: float | None = None,
    tick_size: Decimal | None = None,
) -> tuple[float | None, float | None]:
    """Derive directional Take-Profit and Stop-Loss trigger prices from price percentages."""
    if entry_price <= 0 or side == PositionSide.FLAT:
        return None, None

    tp_price: float | None = None
    sl_price: float | None = None
    if tp_price_pct is not None and tp_price_pct > 0:
        mult = 1.0 + (tp_price_pct / 100.0) if side == PositionSide.LONG else 1.0 - (tp_price_pct / 100.0)
        raw_tp = entry_price * mult
        if raw_tp > 0:
            tp_price = (
                round_price_to_tick(raw_tp, tick_size)
                if tick_size and tick_size > 0
                else raw_tp
            )

    if sl_price_pct is not None and sl_price_pct > 0:
        mult = 1.0 - (sl_price_pct / 100.0) if side == PositionSide.LONG else 1.0 + (sl_price_pct / 100.0)
        raw_sl = entry_price * mult
        if raw_sl > 0:
            sl_price = (
                round_price_to_tick(raw_sl, tick_size)
                if tick_size and tick_size > 0
                else raw_sl
            )

    return tp_price, sl_price


def _direction_sign(side: PositionSide) -> float:
    if side == PositionSide.LONG:
        return 1.0
    if side == PositionSide.SHORT:
        return -1.0
    return 0.0


@dataclass
class PositionState:
    """In-memory isolated-margin position state for a single symbol."""

    symbol: str
    side: PositionSide = PositionSide.FLAT
    qty: float = 0.0
    avg_entry_price: float = 0.0
    leverage: int = 1
    margin_used: float = 0.0
    liquidation_price: float | None = None
    take_profit_price: float | None = None
    stop_loss_price: float | None = None

    def reset(self) -> None:
        self.side = PositionSide.FLAT
        self.qty = 0.0
        self.avg_entry_price = 0.0
        self.leverage = 1
        self.margin_used = 0.0
        self.liquidation_price = None
        self.take_profit_price = None
        self.stop_loss_price = None


@dataclass
class OpenOrderState:
    """In-memory resting simulated LIMIT order waiting for live price cross."""

    order_id: int
    symbol: str
    side: OrderSide
    limit_price: float
    qty: float
    reserved_cash: float = 0.0
    reserved_qty: float = 0.0
    position_side: PositionSide | None = None
    leverage: int = 1
    reduce_only: bool = False
    take_profit_price: float | None = None
    stop_loss_price: float | None = None
    created_at: datetime | None = None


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
    limit_price: float | None = None
    position_side: PositionSide | None = None
    leverage: int = 1
    reduce_only: bool = False
    margin_released: float = 0.0
    reserved_margin_budget: float = 0.0
    take_profit_price: float | None = None
    stop_loss_price: float | None = None
    cancelled_order_ids: list[int] = field(default_factory=list)


class PaperSimulator:
    """Deterministic isolated-margin Long+Short perpetual paper-trading engine."""

    def __init__(
        self,
        run_id: int,
        symbol: str,
        initial_capital: float = 10_000.0,
        fee_rate: float = 0.0004,
        maker_fee_rate: float | None = None,
        slippage_bps: float = 2.0,
        maintenance_margin_rate: float = 0.004,
        benchmark_entry_price: float | None = None,
        feed_mode: str = "live",
    ) -> None:
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if not (0.0 <= fee_rate < 1.0):
            raise ValueError("fee_rate must be in [0, 1)")
        if slippage_bps < 0:
            raise ValueError("slippage_bps must be non-negative")
        if not (0.0 <= maintenance_margin_rate < 0.5):
            raise ValueError("maintenance_margin_rate must be in [0, 0.5)")

        self.run_id = run_id
        self.symbol = symbol.upper()
        self.initial_capital = float(initial_capital)
        self.cash_usdt = float(initial_capital)
        self.fee_rate = float(fee_rate)
        self.maker_fee_rate = float(fee_rate if maker_fee_rate is None else maker_fee_rate)
        self.slippage_bps = float(slippage_bps)
        self.maintenance_margin_rate = float(maintenance_margin_rate)
        self.feed_mode = feed_mode
        self.realized_pnl = 0.0
        self.benchmark_entry_price: float | None = benchmark_entry_price
        self.positions: dict[str, PositionState] = {}
        self.open_orders: dict[int, OpenOrderState] = {}
        self.last_mark_prices: dict[str, float] = {}
        self.trade_count = 0
        self.closed_trade_count = 0
        self.win_count = 0

    @property
    def reserved_cash_usdt(self) -> float:
        """Total USDT reserved by resting OPEN opening LIMIT orders."""
        return sum(o.reserved_cash for o in self.open_orders.values() if not o.reduce_only)

    @property
    def available_cash_usdt(self) -> float:
        """Unencumbered USDT available for new margin allocations."""
        return max(0.0, self.cash_usdt - self.reserved_cash_usdt)

    def get_reserved_qty(self, symbol: str | None = None) -> float:
        """Base quantity reserved by resting OPEN reduce-only LIMIT close orders."""
        sym = (symbol or self.symbol).upper()
        return sum(
            o.reserved_qty
            for o in self.open_orders.values()
            if o.reduce_only and o.symbol == sym
        )

    def get_available_qty(self, symbol: str | None = None) -> float:
        """Unencumbered base quantity available to close for a symbol."""
        sym = (symbol or self.symbol).upper()
        pos = self.get_position(sym)
        return max(0.0, pos.qty - self.get_reserved_qty(sym))

    def get_position(self, symbol: str | None = None) -> PositionState:
        """Return the PositionState for a symbol (initializing a FLAT position if absent)."""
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
        """Compute exact isolated-margin unrealized PnL, ROE%, equity, and benchmark."""
        sym = (symbol or self.symbol).upper()
        if mark_price is not None and mark_price > 0:
            self.last_mark_prices[sym] = float(mark_price)
            if sym == self.symbol and self.benchmark_entry_price is None:
                self.benchmark_entry_price = float(mark_price)

        pos = self.get_position(sym)
        sym_mark = self.last_mark_prices.get(sym, pos.avg_entry_price)

        holdings_value = 0.0
        unrealized_pnl = 0.0
        used_margin_usdt = 0.0
        total_notional_usdt = 0.0
        open_positions: list[PositionOut] = []

        for p_sym, p_state in self.positions.items():
            if p_state.qty <= 0 or p_state.side == PositionSide.FLAT:
                continue
            p_mark = self.last_mark_prices.get(p_sym, p_state.avg_entry_price)
            p_notional = p_state.qty * p_mark
            p_margin = (
                p_state.margin_used
                if p_state.margin_used > 0
                else (p_state.qty * p_state.avg_entry_price) / max(1, p_state.leverage)
            )
            direction = _direction_sign(p_state.side)
            p_unrealized = direction * (p_mark - p_state.avg_entry_price) * p_state.qty
            p_roe_pct = (p_unrealized / p_margin * 100.0) if p_margin > 0 else 0.0
            p_equity = max(0.0, p_margin + p_unrealized)

            holdings_value += p_equity
            unrealized_pnl += p_unrealized
            used_margin_usdt += p_margin
            total_notional_usdt += p_notional

            open_positions.append(
                PositionOut(
                    symbol=p_sym,
                    side=p_state.side,
                    qty=p_state.qty,
                    avg_entry_price=p_state.avg_entry_price,
                    mark_price=p_mark,
                    leverage=p_state.leverage,
                    margin_used=p_margin,
                    notional_value=p_notional,
                    liquidation_price=p_state.liquidation_price,
                    take_profit_price=p_state.take_profit_price,
                    stop_loss_price=p_state.stop_loss_price,
                    market_value=p_notional,
                    unrealized_pnl=p_unrealized,
                    unrealized_pnl_pct=p_roe_pct,
                    roe_pct=p_roe_pct,
                )
            )

        total_equity = self.cash_usdt + holdings_value
        all_time_pnl = total_equity - self.initial_capital
        all_time_pnl_pct = (
            (all_time_pnl / self.initial_capital) * 100.0 if self.initial_capital > 0 else 0.0
        )
        unrealized_pnl_pct = (
            (unrealized_pnl / used_margin_usdt) * 100.0 if used_margin_usdt > 0 else 0.0
        )

        if self.benchmark_entry_price and self.benchmark_entry_price > 0 and sym_mark > 0:
            benchmark_equity = self.initial_capital * (sym_mark / self.benchmark_entry_price)
        else:
            benchmark_equity = self.initial_capital

        cash_pct = (self.cash_usdt / total_equity) if total_equity > 0 else 0.0
        position_pct = (used_margin_usdt / total_equity) if total_equity > 0 else 0.0
        win_rate = (
            (self.win_count / self.closed_trade_count) * 100.0
            if self.closed_trade_count > 0
            else 0.0
        )

        return PortfolioSummary(
            run_id=self.run_id,
            symbol=sym,
            cash_usdt=self.cash_usdt,
            reserved_cash_usdt=self.reserved_cash_usdt,
            available_cash_usdt=self.available_cash_usdt,
            used_margin_usdt=used_margin_usdt,
            total_notional_usdt=total_notional_usdt,
            position_side=pos.side if pos.qty > 0 else PositionSide.FLAT,
            position_leverage=pos.leverage if pos.qty > 0 else 1,
            liquidation_price=pos.liquidation_price if pos.qty > 0 else None,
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

    def open_position(
        self,
        symbol: str,
        side: PositionSide,
        price: float,
        margin_usdt: float,
        leverage: int = 25,
        filters: SymbolFilters | None = None,
        take_profit_price: float | None = None,
        stop_loss_price: float | None = None,
        tp_price_pct: float | None = None,
        sl_price_pct: float | None = None,
        order_type: OrderType = OrderType.MARKET,
        apply_slippage: bool = True,
        fee_rate_override: float | None = None,
        limit_price: float | None = None,
        timestamp: datetime | None = None,
    ) -> FillResult:
        """Open or add to an isolated-margin LONG or SHORT position."""
        sym = symbol.upper()
        now = timestamp or datetime.now(UTC)
        order_side = OrderSide.BUY if side == PositionSide.LONG else OrderSide.SELL
        lev = max(1, min(100, int(leverage)))

        if side == PositionSide.FLAT:
            return self._rejected(
                sym, order_side, 0.0, "invalid_position_side", now,
                order_type=order_type, position_side=side, leverage=lev, limit_price=limit_price,
            )
        if price <= 0:
            return self._rejected(
                sym, order_side, 0.0, "invalid_price", now,
                order_type=order_type, position_side=side, leverage=lev, limit_price=limit_price,
            )
        if margin_usdt <= 0:
            return self._rejected(
                sym, order_side, 0.0, "invalid_margin", now,
                order_type=order_type, position_side=side, leverage=lev, limit_price=limit_price,
            )

        pos = self.get_position(sym)
        if pos.qty > 0 and pos.side != PositionSide.FLAT and pos.side != side:
            return self._rejected(
                sym, order_side, 0.0, "opposite_position_open", now,
                order_type=order_type, position_side=side, leverage=lev, limit_price=limit_price,
            )

        avail_cash = self.available_cash_usdt
        if margin_usdt > avail_cash + 1e-9:
            return self._rejected(
                sym, order_side, 0.0, "insufficient_cash", now,
                order_type=order_type, position_side=side, leverage=lev, limit_price=limit_price,
            )

        active_fee_rate = self.fee_rate if fee_rate_override is None else float(fee_rate_override)
        if apply_slippage and self.slippage_bps > 0:
            slip = self.slippage_bps / 10_000.0
            raw_fill = float(price) * (1.0 + slip if side == PositionSide.LONG else 1.0 - slip)
        else:
            raw_fill = float(price)

        fill_price = (
            round_price_to_tick(raw_fill, filters.tick_size)
            if filters and filters.tick_size > 0
            else raw_fill
        )
        if fill_price <= 0:
            return self._rejected(
                sym, order_side, 0.0, "invalid_price", now,
                order_type=order_type, position_side=side, leverage=lev, limit_price=limit_price,
            )

        margin_budget = min(float(margin_usdt), avail_cash)
        target_margin = margin_budget / (1.0 + float(lev) * active_fee_rate)
        raw_qty = (target_margin * float(lev)) / fill_price
        requested_qty = raw_qty

        if filters is not None:
            qty = floor_qty_to_step(raw_qty, filters.step_size)
            if qty <= 0 or qty < float(filters.min_qty):
                return self._rejected(
                    sym, order_side, requested_qty, "below_min_qty", now,
                    order_type=order_type, position_side=side, leverage=lev, limit_price=limit_price,
                )
            notional = qty * fill_price
            if notional < float(filters.min_notional):
                return self._rejected(
                    sym, order_side, requested_qty, "below_min_notional", now,
                    order_type=order_type, position_side=side, leverage=lev, limit_price=limit_price,
                )
        else:
            qty = raw_qty
            notional = qty * fill_price

        margin_allocated = notional / float(lev)
        fee_usdt = notional * active_fee_rate
        total_cash_spent = margin_allocated + fee_usdt
        if total_cash_spent > avail_cash + 1e-6:
            return self._rejected(
                sym, order_side, requested_qty, "insufficient_cash", now,
                order_type=order_type, position_side=side, leverage=lev, limit_price=limit_price,
            )

        self.cash_usdt = max(0.0, self.cash_usdt - total_cash_spent)

        old_qty = pos.qty
        old_entry = pos.avg_entry_price
        old_margin = pos.margin_used
        new_qty = old_qty + qty
        pos.side = side
        pos.avg_entry_price = ((old_qty * old_entry) + (qty * fill_price)) / new_qty
        pos.qty = new_qty
        pos.margin_used = old_margin + margin_allocated
        if old_qty > 0 and pos.margin_used > 0:
            eff_lev = round((pos.qty * pos.avg_entry_price) / pos.margin_used)
            pos.leverage = max(1, min(100, int(eff_lev)))
        else:
            pos.leverage = lev

        pos.liquidation_price = compute_liquidation_price(
            pos.side, pos.avg_entry_price, pos.leverage, self.maintenance_margin_rate
        )
        tick_size = filters.tick_size if filters else None
        calc_tp, calc_sl = compute_tp_sl_prices(
            pos.side, pos.avg_entry_price, tp_price_pct, sl_price_pct, tick_size
        )
        if take_profit_price is not None and take_profit_price > 0:
            pos.take_profit_price = (
                round_price_to_tick(take_profit_price, tick_size)
                if tick_size and tick_size > 0
                else float(take_profit_price)
            )
        elif calc_tp is not None:
            pos.take_profit_price = calc_tp

        if stop_loss_price is not None and stop_loss_price > 0:
            pos.stop_loss_price = (
                round_price_to_tick(stop_loss_price, tick_size)
                if tick_size and tick_size > 0
                else float(stop_loss_price)
            )
        elif calc_sl is not None:
            pos.stop_loss_price = calc_sl

        if sym not in self.last_mark_prices:
            self.last_mark_prices[sym] = fill_price
        if sym == self.symbol and self.benchmark_entry_price is None:
            self.benchmark_entry_price = float(price)

        self.trade_count += 1
        return FillResult(
            symbol=sym,
            side=order_side,
            order_type=order_type,
            status=OrderStatus.FILLED,
            requested_qty=requested_qty,
            filled_qty=qty,
            fill_price=fill_price,
            fee_usdt=fee_usdt,
            realized_pnl=0.0,
            reject_reason=None,
            executed_at=now,
            limit_price=limit_price,
            position_side=pos.side,
            leverage=pos.leverage,
            reduce_only=False,
            margin_released=0.0,
            take_profit_price=pos.take_profit_price,
            stop_loss_price=pos.stop_loss_price,
        )

    def close_position(
        self,
        symbol: str,
        price: float,
        qty: float | None = None,
        size_pct: float | None = None,
        filters: SymbolFilters | None = None,
        order_type: OrderType = OrderType.MARKET,
        apply_slippage: bool = True,
        fee_rate_override: float | None = None,
        limit_price: float | None = None,
        ignore_reserved_qty: bool = False,
        timestamp: datetime | None = None,
    ) -> FillResult:
        """Close all or part of an open LONG or SHORT position and release isolated margin."""
        sym = symbol.upper()
        now = timestamp or datetime.now(UTC)
        pos = self.get_position(sym)

        closing_side = OrderSide.SELL if pos.side != PositionSide.SHORT else OrderSide.BUY
        if price <= 0:
            return self._rejected(
                sym, closing_side, 0.0, "invalid_price", now,
                order_type=order_type, position_side=pos.side, leverage=pos.leverage,
                reduce_only=True, limit_price=limit_price,
            )

        avail_qty = pos.qty if ignore_reserved_qty else self.get_available_qty(sym)
        if pos.qty <= 0 or pos.side == PositionSide.FLAT or avail_qty <= 0:
            return self._rejected(
                sym, closing_side, 0.0, "no_position_to_close", now,
                order_type=order_type, position_side=PositionSide.FLAT, leverage=1,
                reduce_only=True, limit_price=limit_price,
            )

        if qty is not None:
            requested_qty = float(qty)
        elif size_pct is not None:
            requested_qty = avail_qty * float(size_pct)
        else:
            requested_qty = avail_qty

        if requested_qty <= 0:
            return self._rejected(
                sym, closing_side, requested_qty, "invalid_qty", now,
                order_type=order_type, position_side=pos.side, leverage=pos.leverage,
                reduce_only=True, limit_price=limit_price,
            )
        if requested_qty > avail_qty + 1e-12:
            return self._rejected(
                sym, closing_side, requested_qty, "insufficient_position", now,
                order_type=order_type, position_side=pos.side, leverage=pos.leverage,
                reduce_only=True, limit_price=limit_price,
            )

        close_qty = min(requested_qty, avail_qty)
        is_full_close = (
            abs(close_qty - pos.qty) <= 1e-12
            and (size_pct is not None and size_pct >= 1.0 - 1e-9 or qty is None)
        )
        if apply_slippage and self.slippage_bps > 0:
            slip = self.slippage_bps / 10_000.0
            raw_fill = float(price) * (1.0 - slip if pos.side == PositionSide.LONG else 1.0 + slip)
        else:
            raw_fill = float(price)

        fill_price = (
            round_price_to_tick(raw_fill, filters.tick_size)
            if filters and filters.tick_size > 0
            else raw_fill
        )

        if filters is not None and not is_full_close:
            close_qty = floor_qty_to_step(close_qty, filters.step_size)
            if close_qty <= 0 or close_qty < float(filters.min_qty):
                return self._rejected(
                    sym, closing_side, requested_qty, "below_min_qty", now,
                    order_type=order_type, position_side=pos.side, leverage=pos.leverage,
                    reduce_only=True, limit_price=limit_price,
                )
            if close_qty * fill_price < float(filters.min_notional):
                return self._rejected(
                    sym, closing_side, requested_qty, "below_min_notional", now,
                    order_type=order_type, position_side=pos.side, leverage=pos.leverage,
                    reduce_only=True, limit_price=limit_price,
                )

        pos_side = pos.side
        pos_leverage = pos.leverage
        direction = _direction_sign(pos_side)
        effective_margin = (
            pos.margin_used
            if pos.margin_used > 0
            else (pos.qty * pos.avg_entry_price) / max(1, pos_leverage)
        )
        close_ratio = min(1.0, close_qty / pos.qty) if pos.qty > 0 else 1.0
        released_margin = effective_margin * close_ratio

        active_fee_rate = self.fee_rate if fee_rate_override is None else float(fee_rate_override)
        gross_notional = close_qty * fill_price
        fee_usdt = gross_notional * active_fee_rate
        gross_pnl = direction * (fill_price - pos.avg_entry_price) * close_qty

        # Isolated margin floor: a single position can never reduce wallet free cash below 0
        raw_net_return = released_margin + gross_pnl - fee_usdt
        net_return = max(0.0, raw_net_return)
        realized_pnl = net_return - released_margin

        self.cash_usdt += net_return
        self.realized_pnl += realized_pnl

        cancelled_ids: list[int] = []
        remaining_qty = pos.qty - close_qty
        if remaining_qty <= 1e-12:
            pos.reset()
            for oid in [
                oid
                for oid, o in self.open_orders.items()
                if o.symbol == sym and o.reduce_only
            ]:
                self.open_orders.pop(oid, None)
                cancelled_ids.append(oid)
        else:
            pos.qty = remaining_qty
            pos.margin_used = max(0.0, effective_margin - released_margin)

        if sym not in self.last_mark_prices:
            self.last_mark_prices[sym] = fill_price
        if sym == self.symbol and self.benchmark_entry_price is None:
            self.benchmark_entry_price = float(price)

        self.trade_count += 1
        self.closed_trade_count += 1
        if realized_pnl > 0:
            self.win_count += 1

        return FillResult(
            symbol=sym,
            side=closing_side,
            order_type=order_type,
            status=OrderStatus.FILLED,
            requested_qty=requested_qty,
            filled_qty=close_qty,
            fill_price=fill_price,
            fee_usdt=fee_usdt,
            realized_pnl=realized_pnl,
            reject_reason=None,
            executed_at=now,
            limit_price=limit_price,
            position_side=pos_side,
            leverage=pos_leverage,
            reduce_only=True,
            margin_released=released_margin,
            cancelled_order_ids=cancelled_ids,
        )

    def _force_liquidate(
        self,
        symbol: str,
        liq_price: float,
        timestamp: datetime,
    ) -> FillResult:
        """Force-close a liquidated isolated-margin position forfeiting only margin_used."""
        sym = symbol.upper()
        pos = self.get_position(sym)
        pos_side = pos.side
        pos_leverage = pos.leverage
        pos_qty = pos.qty
        margin_lost = (
            pos.margin_used
            if pos.margin_used > 0
            else (pos.qty * pos.avg_entry_price) / max(1, pos_leverage)
        )
        closing_side = OrderSide.SELL if pos_side == PositionSide.LONG else OrderSide.BUY

        # Cancel any resting reduce-only close orders on this symbol
        cancelled_ids: list[int] = []
        for oid in [
            oid
            for oid, o in self.open_orders.items()
            if o.symbol == sym and o.reduce_only
        ]:
            self.open_orders.pop(oid, None)
            cancelled_ids.append(oid)

        realized_pnl = -margin_lost
        self.realized_pnl += realized_pnl
        pos.reset()

        self.trade_count += 1
        self.closed_trade_count += 1

        return FillResult(
            symbol=sym,
            side=closing_side,
            order_type=OrderType.LIQUIDATION,
            status=OrderStatus.FILLED,
            requested_qty=pos_qty,
            filled_qty=pos_qty,
            fill_price=liq_price,
            fee_usdt=0.0,
            realized_pnl=realized_pnl,
            reject_reason=None,
            executed_at=timestamp,
            position_side=pos_side,
            leverage=pos_leverage,
            reduce_only=True,
            margin_released=margin_lost,
            cancelled_order_ids=cancelled_ids,
        )

    def check_position_triggers(
        self,
        symbol: str,
        mark_price: float,
        low_price: float | None = None,
        high_price: float | None = None,
        timestamp: datetime | None = None,
    ) -> list[FillResult]:
        """Evaluate tick/candle triggers in conservative priority: LIQUIDATION > STOP_LOSS > TAKE_PROFIT."""
        sym = symbol.upper()
        pos = self.get_position(sym)
        if pos.qty <= 0 or pos.side == PositionSide.FLAT or mark_price <= 0:
            return []

        now = timestamp or datetime.now(UTC)
        low = min(mark_price, low_price) if (low_price is not None and low_price > 0) else mark_price
        high = max(mark_price, high_price) if (high_price is not None and high_price > 0) else mark_price

        # 1. Liquidation (strictly highest priority)
        if pos.liquidation_price is not None and pos.liquidation_price > 0:
            liq_hit = (
                low <= pos.liquidation_price
                if pos.side == PositionSide.LONG
                else high >= pos.liquidation_price
            )
            if liq_hit:
                return [self._force_liquidate(sym, pos.liquidation_price, now)]

        # 2. Stop-Loss (checked before Take-Profit on wide candles)
        if pos.stop_loss_price is not None and pos.stop_loss_price > 0:
            sl_hit = (
                low <= pos.stop_loss_price
                if pos.side == PositionSide.LONG
                else high >= pos.stop_loss_price
            )
            if sl_hit:
                fill = self.close_position(
                    symbol=sym,
                    price=pos.stop_loss_price,
                    size_pct=1.0,
                    order_type=OrderType.STOP_LOSS,
                    apply_slippage=False,
                    ignore_reserved_qty=True,
                    timestamp=now,
                )
                return [fill] if fill.status == OrderStatus.FILLED else []

        # 3. Take-Profit
        if pos.take_profit_price is not None and pos.take_profit_price > 0:
            tp_hit = (
                high >= pos.take_profit_price
                if pos.side == PositionSide.LONG
                else low <= pos.take_profit_price
            )
            if tp_hit:
                fill = self.close_position(
                    symbol=sym,
                    price=pos.take_profit_price,
                    size_pct=1.0,
                    order_type=OrderType.TAKE_PROFIT,
                    apply_slippage=False,
                    ignore_reserved_qty=True,
                    timestamp=now,
                )
                return [fill] if fill.status == OrderStatus.FILLED else []

        return []

    def execute_market_buy(
        self,
        symbol: str,
        ask_price: float,
        notional_usdt: float,
        filters: SymbolFilters | None = None,
        timestamp: datetime | None = None,
    ) -> FillResult:
        """Legacy 1x spot-compatible market BUY wrapper preserving exact 1x fee math."""
        sym = symbol.upper()
        now = timestamp or datetime.now(UTC)

        if ask_price <= 0:
            return self._rejected(sym, OrderSide.BUY, 0.0, "invalid_ask_price", now)
        if notional_usdt <= 0:
            return self._rejected(sym, OrderSide.BUY, 0.0, "invalid_notional", now)
        avail_cash = self.available_cash_usdt
        if notional_usdt > avail_cash + 1e-9:
            return self._rejected(sym, OrderSide.BUY, 0.0, "insufficient_cash", now)

        spend_budget = min(float(notional_usdt), avail_cash)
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
            actual_gross = min(net_notional / (1.0 - self.fee_rate), avail_cash)
            fee_usdt = actual_gross * self.fee_rate
            cash_spent = actual_gross
            margin_alloc = net_notional
        else:
            qty = raw_qty
            cash_spent = spend_budget
            margin_alloc = spend_budget - fee_usdt

        self.cash_usdt = max(0.0, self.cash_usdt - cash_spent)

        pos = self.get_position(sym)
        old_qty = pos.qty
        old_avg = pos.avg_entry_price
        new_qty = old_qty + qty
        pos.side = PositionSide.LONG
        pos.avg_entry_price = ((old_qty * old_avg) + (qty * fill_price)) / new_qty
        pos.qty = new_qty
        pos.leverage = 1
        pos.margin_used = pos.margin_used + margin_alloc
        pos.liquidation_price = None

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
            position_side=PositionSide.LONG,
            leverage=1,
            reduce_only=False,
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
        """Legacy spot-compatible market SELL closing LONG inventory."""
        sym = symbol.upper()
        now = timestamp or datetime.now(UTC)
        pos = self.get_position(sym)
        if bid_price <= 0:
            return self._rejected(sym, OrderSide.SELL, 0.0, "invalid_bid_price", now)
        if pos.qty <= 0 or self.get_available_qty(sym) <= 0:
            return self._rejected(sym, OrderSide.SELL, 0.0, "no_position_to_sell", now)
        if qty is None and size_pct is None:
            return self._rejected(sym, OrderSide.SELL, 0.0, "missing_sell_amount", now)
        return self.close_position(
            symbol=sym,
            price=bid_price,
            qty=qty,
            size_pct=size_pct,
            filters=filters,
            order_type=OrderType.MARKET,
            apply_slippage=True,
            timestamp=now,
        )

    def prepare_limit_order(
        self,
        symbol: str,
        side: OrderSide,
        limit_price: float,
        bid_price: float,
        ask_price: float,
        notional_usdt: float | None = None,
        margin_usdt: float | None = None,
        qty: float | None = None,
        size_pct: float | None = None,
        position_side: PositionSide | None = None,
        leverage: int = 1,
        reduce_only: bool = False,
        take_profit_price: float | None = None,
        stop_loss_price: float | None = None,
        tp_price_pct: float | None = None,
        sl_price_pct: float | None = None,
        filters: SymbolFilters | None = None,
        timestamp: datetime | None = None,
    ) -> FillResult:
        """Validate and place a simulated LIMIT order (fills immediately if marketable, else OPEN)."""
        sym = symbol.upper()
        now = timestamp or datetime.now(UTC)
        lev = max(1, min(100, int(leverage)))

        if limit_price <= 0:
            return self._rejected(
                sym, side, 0.0, "invalid_limit_price", now,
                order_type=OrderType.LIMIT, leverage=lev, reduce_only=reduce_only,
            )

        clean_limit = (
            round_price_to_tick(float(limit_price), filters.tick_size)
            if filters and filters.tick_size > 0
            else float(limit_price)
        )
        if clean_limit <= 0:
            return self._rejected(
                sym, side, 0.0, "invalid_limit_price", now,
                order_type=OrderType.LIMIT, leverage=lev, reduce_only=reduce_only,
            )

        # Infer legacy spot limit sell (reduce_only) when position_side is omitted and side==SELL & lev==1
        is_reduce = reduce_only or (position_side is None and side == OrderSide.SELL and lev == 1)
        pos = self.get_position(sym)

        if is_reduce:
            avail_qty = self.get_available_qty(sym)
            if avail_qty <= 0 or pos.side == PositionSide.FLAT:
                return self._rejected(
                    sym, side, 0.0, "no_position_to_sell", now,
                    order_type=OrderType.LIMIT, limit_price=clean_limit,
                    position_side=pos.side, leverage=pos.leverage, reduce_only=True,
                )
            if qty is not None:
                raw_qty = float(qty)
            elif size_pct is not None:
                raw_qty = avail_qty * float(size_pct)
            elif notional_usdt is not None:
                raw_qty = float(notional_usdt) / clean_limit
            else:
                return self._rejected(
                    sym, side, 0.0, "missing_sell_amount", now,
                    order_type=OrderType.LIMIT, limit_price=clean_limit,
                    position_side=pos.side, leverage=pos.leverage, reduce_only=True,
                )
            if raw_qty <= 0:
                return self._rejected(
                    sym, side, raw_qty, "invalid_qty", now,
                    order_type=OrderType.LIMIT, limit_price=clean_limit,
                    position_side=pos.side, leverage=pos.leverage, reduce_only=True,
                )
            if raw_qty > avail_qty + 1e-12:
                return self._rejected(
                    sym, side, raw_qty, "insufficient_position", now,
                    order_type=OrderType.LIMIT, limit_price=clean_limit,
                    position_side=pos.side, leverage=pos.leverage, reduce_only=True,
                )
            close_qty = min(raw_qty, avail_qty)
            if filters is not None:
                close_qty = floor_qty_to_step(close_qty, filters.step_size)
                if close_qty <= 0 or close_qty < float(filters.min_qty):
                    return self._rejected(
                        sym, side, raw_qty, "below_min_qty", now,
                        order_type=OrderType.LIMIT, limit_price=clean_limit,
                        position_side=pos.side, leverage=pos.leverage, reduce_only=True,
                    )
                if close_qty * clean_limit < float(filters.min_notional):
                    return self._rejected(
                        sym, side, raw_qty, "below_min_notional", now,
                        order_type=OrderType.LIMIT, limit_price=clean_limit,
                        position_side=pos.side, leverage=pos.leverage, reduce_only=True,
                    )

            marketable = (
                (side == OrderSide.SELL and bid_price > 0 and bid_price >= clean_limit)
                or (side == OrderSide.BUY and ask_price > 0 and ask_price <= clean_limit)
            )
            if marketable:
                ref_px = max(float(bid_price), clean_limit) if side == OrderSide.SELL else min(float(ask_price), clean_limit)
                return self.close_position(
                    symbol=sym,
                    price=ref_px,
                    qty=close_qty,
                    filters=filters,
                    order_type=OrderType.LIMIT,
                    apply_slippage=False,
                    fee_rate_override=self.fee_rate,
                    limit_price=clean_limit,
                    timestamp=now,
                )

            return FillResult(
                symbol=sym,
                side=side,
                order_type=OrderType.LIMIT,
                status=OrderStatus.OPEN,
                requested_qty=close_qty,
                filled_qty=0.0,
                fill_price=None,
                fee_usdt=0.0,
                realized_pnl=0.0,
                reject_reason=None,
                executed_at=now,
                limit_price=clean_limit,
                position_side=pos.side,
                leverage=pos.leverage,
                reduce_only=True,
            )

        # Opening LIMIT order (LONG or SHORT)
        target_side = position_side or (PositionSide.LONG if side == OrderSide.BUY else PositionSide.SHORT)
        order_side = OrderSide.BUY if target_side == PositionSide.LONG else OrderSide.SELL

        if pos.qty > 0 and pos.side != PositionSide.FLAT and pos.side != target_side:
            return self._rejected(
                sym, order_side, 0.0, "opposite_position_open", now,
                order_type=OrderType.LIMIT, limit_price=clean_limit,
                position_side=target_side, leverage=lev,
            )

        avail_cash = self.available_cash_usdt
        if margin_usdt is not None:
            budget = float(margin_usdt)
        elif size_pct is not None:
            budget = avail_cash * float(size_pct)
        elif notional_usdt is not None:
            budget = float(notional_usdt) / float(lev) if lev > 1 else float(notional_usdt)
        elif qty is not None:
            req_notional = float(qty) * clean_limit
            budget = (req_notional / float(lev)) + (req_notional * self.maker_fee_rate)
        else:
            return self._rejected(
                sym, order_side, 0.0, "invalid_notional", now,
                order_type=OrderType.LIMIT, limit_price=clean_limit,
                position_side=target_side, leverage=lev,
            )

        if budget <= 0:
            return self._rejected(
                sym, order_side, 0.0, "invalid_notional", now,
                order_type=OrderType.LIMIT, limit_price=clean_limit,
                position_side=target_side, leverage=lev,
            )
        if budget > avail_cash + 1e-9:
            return self._rejected(
                sym, order_side, 0.0, "insufficient_cash", now,
                order_type=OrderType.LIMIT, limit_price=clean_limit,
                position_side=target_side, leverage=lev,
            )

        effective_budget = min(budget, avail_cash)
        if lev == 1 and target_side == PositionSide.LONG:
            raw_qty = (effective_budget * (1.0 - self.maker_fee_rate)) / clean_limit
        else:
            target_margin = effective_budget / (1.0 + float(lev) * self.maker_fee_rate)
            raw_qty = (target_margin * float(lev)) / clean_limit

        order_qty = (
            floor_qty_to_step(raw_qty, filters.step_size) if filters is not None else raw_qty
        )
        if order_qty <= 0 or (filters is not None and order_qty < float(filters.min_qty)):
            return self._rejected(
                sym, order_side, raw_qty, "below_min_qty", now,
                order_type=OrderType.LIMIT, limit_price=clean_limit,
                position_side=target_side, leverage=lev,
            )
        if filters is not None and (order_qty * clean_limit) < float(filters.min_notional):
            return self._rejected(
                sym, order_side, raw_qty, "below_min_notional", now,
                order_type=OrderType.LIMIT, limit_price=clean_limit,
                position_side=target_side, leverage=lev,
            )

        tick_size = filters.tick_size if filters else None
        calc_tp, calc_sl = compute_tp_sl_prices(
            target_side, clean_limit, tp_price_pct, sl_price_pct, tick_size
        )
        resolved_tp = take_profit_price if (take_profit_price is not None and take_profit_price > 0) else calc_tp
        resolved_sl = stop_loss_price if (stop_loss_price is not None and stop_loss_price > 0) else calc_sl

        marketable = (
            (target_side == PositionSide.LONG and ask_price > 0 and ask_price <= clean_limit)
            or (target_side == PositionSide.SHORT and bid_price > 0 and bid_price >= clean_limit)
        )
        if marketable:
            ref_px = (
                min(float(ask_price), clean_limit)
                if target_side == PositionSide.LONG
                else max(float(bid_price), clean_limit)
            )
            if lev == 1 and target_side == PositionSide.LONG:
                return self._apply_spot_limit_buy_fill(
                    sym=sym,
                    qty=order_qty,
                    fill_price=round_price_to_tick(ref_px, tick_size) if tick_size else ref_px,
                    limit_price=clean_limit,
                    timestamp=now,
                )
            return self.open_position(
                symbol=sym,
                side=target_side,
                price=ref_px,
                margin_usdt=effective_budget,
                leverage=lev,
                filters=filters,
                take_profit_price=resolved_tp,
                stop_loss_price=resolved_sl,
                order_type=OrderType.LIMIT,
                apply_slippage=False,
                fee_rate_override=self.fee_rate,
                limit_price=clean_limit,
                timestamp=now,
            )

        return FillResult(
            symbol=sym,
            side=order_side,
            order_type=OrderType.LIMIT,
            status=OrderStatus.OPEN,
            requested_qty=order_qty,
            filled_qty=0.0,
            fill_price=None,
            fee_usdt=0.0,
            realized_pnl=0.0,
            reject_reason=None,
            executed_at=now,
            limit_price=clean_limit,
            position_side=target_side,
            leverage=lev,
            reduce_only=False,
            reserved_margin_budget=effective_budget,
            take_profit_price=resolved_tp,
            stop_loss_price=resolved_sl,
        )

    def _apply_spot_limit_buy_fill(
        self,
        sym: str,
        qty: float,
        fill_price: float,
        limit_price: float,
        timestamp: datetime,
    ) -> FillResult:
        """Exact 1x legacy spot limit buy fill helper."""
        net_notional = qty * fill_price
        gross_cash = min(net_notional / (1.0 - self.maker_fee_rate), self.cash_usdt)
        fee_usdt = gross_cash * self.maker_fee_rate
        self.cash_usdt = max(0.0, self.cash_usdt - gross_cash)

        pos = self.get_position(sym)
        old_qty = pos.qty
        old_avg = pos.avg_entry_price
        new_qty = old_qty + qty
        pos.side = PositionSide.LONG
        pos.avg_entry_price = ((old_qty * old_avg) + (qty * fill_price)) / new_qty
        pos.qty = new_qty
        pos.leverage = 1
        pos.margin_used = pos.margin_used + net_notional
        pos.liquidation_price = None

        if sym not in self.last_mark_prices:
            self.last_mark_prices[sym] = fill_price
        if sym == self.symbol and self.benchmark_entry_price is None:
            self.benchmark_entry_price = fill_price

        self.trade_count += 1
        return FillResult(
            symbol=sym,
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            status=OrderStatus.FILLED,
            requested_qty=qty,
            filled_qty=qty,
            fill_price=fill_price,
            fee_usdt=fee_usdt,
            realized_pnl=0.0,
            reject_reason=None,
            executed_at=timestamp,
            limit_price=limit_price,
            position_side=PositionSide.LONG,
            leverage=1,
            reduce_only=False,
        )

    def register_open_order(
        self,
        order_id: int,
        symbol: str,
        side: OrderSide,
        limit_price: float,
        qty: float,
        position_side: PositionSide | None = None,
        leverage: int = 1,
        reduce_only: bool | None = None,
        margin_budget: float | None = None,
        take_profit_price: float | None = None,
        stop_loss_price: float | None = None,
        created_at: datetime | None = None,
    ) -> OpenOrderState:
        """Track a persisted OPEN LIMIT order in memory and reserve its margin or qty."""
        sym = symbol.upper()
        lev = max(1, min(100, int(leverage)))
        is_reduce = (
            bool(reduce_only)
            if reduce_only is not None
            else (position_side is None and side == OrderSide.SELL and lev == 1)
        )
        p_side = position_side or (PositionSide.LONG if side == OrderSide.BUY else PositionSide.SHORT)

        if is_reduce:
            reserved_cash = 0.0
            reserved_qty = float(qty)
        elif margin_budget is not None and margin_budget > 0:
            reserved_cash = float(margin_budget)
            reserved_qty = 0.0
        elif lev == 1:
            reserved_cash = (qty * limit_price) / (1.0 - self.maker_fee_rate)
            reserved_qty = 0.0
        else:
            notional = qty * limit_price
            reserved_cash = (notional / float(lev)) + (notional * self.maker_fee_rate)
            reserved_qty = 0.0

        state = OpenOrderState(
            order_id=order_id,
            symbol=sym,
            side=side,
            limit_price=float(limit_price),
            qty=float(qty),
            reserved_cash=reserved_cash,
            reserved_qty=reserved_qty,
            position_side=p_side,
            leverage=lev,
            reduce_only=is_reduce,
            take_profit_price=take_profit_price,
            stop_loss_price=stop_loss_price,
            created_at=created_at or datetime.now(UTC),
        )
        self.open_orders[order_id] = state
        return state

    def cancel_open_order(self, order_id: int) -> OpenOrderState | None:
        """Remove a resting OPEN LIMIT order and release its reserved cash/qty."""
        return self.open_orders.pop(order_id, None)

    def match_open_orders(
        self,
        symbol: str,
        bid_price: float | None = None,
        ask_price: float | None = None,
        low_price: float | None = None,
        high_price: float | None = None,
        timestamp: datetime | None = None,
    ) -> list[tuple[int, FillResult]]:
        """Check resting OPEN LIMIT orders for ``symbol`` and fill any crossed by live price."""
        sym = symbol.upper()
        if not self.open_orders:
            return []

        now = timestamp or datetime.now(UTC)
        filled: list[tuple[int, FillResult]] = []

        for order_id in sorted(self.open_orders.keys()):
            order = self.open_orders.get(order_id)
            if order is None or order.symbol != sym:
                continue

            if order.side == OrderSide.BUY:
                crossed = (
                    (ask_price is not None and ask_price > 0 and ask_price <= order.limit_price)
                    or (low_price is not None and low_price > 0 and low_price <= order.limit_price)
                )
            else:
                crossed = (
                    (bid_price is not None and bid_price > 0 and bid_price >= order.limit_price)
                    or (
                        high_price is not None
                        and high_price > 0
                        and high_price >= order.limit_price
                    )
                )
            if not crossed:
                continue

            self.open_orders.pop(order_id, None)
            if order.reduce_only:
                result = self.close_position(
                    symbol=sym,
                    price=order.limit_price,
                    qty=order.qty,
                    order_type=OrderType.LIMIT,
                    apply_slippage=False,
                    fee_rate_override=self.maker_fee_rate,
                    limit_price=order.limit_price,
                    timestamp=now,
                )
            elif order.leverage == 1 and order.position_side == PositionSide.LONG:
                result = self._apply_spot_limit_buy_fill(
                    sym=sym,
                    qty=order.qty,
                    fill_price=order.limit_price,
                    limit_price=order.limit_price,
                    timestamp=now,
                )
            else:
                target_side = order.position_side or (
                    PositionSide.LONG if order.side == OrderSide.BUY else PositionSide.SHORT
                )
                result = self.open_position(
                    symbol=sym,
                    side=target_side,
                    price=order.limit_price,
                    margin_usdt=order.reserved_cash,
                    leverage=order.leverage,
                    take_profit_price=order.take_profit_price,
                    stop_loss_price=order.stop_loss_price,
                    order_type=OrderType.LIMIT,
                    apply_slippage=False,
                    fee_rate_override=self.maker_fee_rate,
                    limit_price=order.limit_price,
                    timestamp=now,
                )
            filled.append((order_id, result))

        return filled

    def execute_action(
        self,
        action: Action,
        size_pct: float,
        bid_price: float,
        ask_price: float,
        symbol: str | None = None,
        leverage: int = 25,
        tp_price_pct: float | None = None,
        sl_price_pct: float | None = None,
        filters: SymbolFilters | None = None,
        timestamp: datetime | None = None,
    ) -> FillResult | None:
        """Execute an AI guardrail-validated action (OPEN_LONG, OPEN_SHORT, CLOSE, HOLD)."""
        sym = (symbol or self.symbol).upper()
        if action == Action.HOLD:
            return None

        if action in (Action.OPEN_LONG, Action.BUY):
            return self.open_position(
                symbol=sym,
                side=PositionSide.LONG,
                price=ask_price,
                margin_usdt=self.available_cash_usdt * size_pct,
                leverage=leverage,
                filters=filters,
                tp_price_pct=tp_price_pct,
                sl_price_pct=sl_price_pct,
                timestamp=timestamp,
            )

        if action == Action.OPEN_SHORT:
            return self.open_position(
                symbol=sym,
                side=PositionSide.SHORT,
                price=bid_price,
                margin_usdt=self.available_cash_usdt * size_pct,
                leverage=leverage,
                filters=filters,
                tp_price_pct=tp_price_pct,
                sl_price_pct=sl_price_pct,
                timestamp=timestamp,
            )

        if action in (Action.CLOSE, Action.SELL):
            pos = self.get_position(sym)
            exit_price = bid_price if pos.side != PositionSide.SHORT else ask_price
            return self.close_position(
                symbol=sym,
                price=exit_price,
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
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        position_side: PositionSide | None = None,
        leverage: int = 1,
        reduce_only: bool = False,
    ) -> FillResult:
        return FillResult(
            symbol=symbol,
            side=side,
            order_type=order_type,
            status=OrderStatus.REJECTED,
            requested_qty=requested_qty,
            filled_qty=0.0,
            fill_price=None,
            fee_usdt=0.0,
            realized_pnl=0.0,
            reject_reason=reason,
            executed_at=timestamp,
            limit_price=limit_price,
            position_side=position_side,
            leverage=leverage,
            reduce_only=reduce_only,
        )


async def _sync_position_row(
    session: AsyncSession,
    simulator: PaperSimulator,
    symbol: str,
    executed_at: datetime,
) -> None:
    pos_state = simulator.get_position(symbol)
    db_pos = await session.get(Position, (simulator.run_id, symbol))
    if db_pos is None:
        db_pos = Position(
            run_id=simulator.run_id,
            symbol=symbol,
            side=pos_state.side.value,
            qty=pos_state.qty,
            avg_entry_price=pos_state.avg_entry_price,
            leverage=pos_state.leverage,
            margin_used=pos_state.margin_used,
            liquidation_price=pos_state.liquidation_price,
            take_profit_price=pos_state.take_profit_price,
            stop_loss_price=pos_state.stop_loss_price,
            updated_at=executed_at,
        )
        session.add(db_pos)
    else:
        db_pos.side = pos_state.side.value
        db_pos.qty = pos_state.qty
        db_pos.avg_entry_price = pos_state.avg_entry_price
        db_pos.leverage = pos_state.leverage
        db_pos.margin_used = pos_state.margin_used
        db_pos.liquidation_price = pos_state.liquidation_price
        db_pos.take_profit_price = pos_state.take_profit_price
        db_pos.stop_loss_price = pos_state.stop_loss_price
        db_pos.updated_at = executed_at


async def persist_fill(
    session: AsyncSession,
    simulator: PaperSimulator,
    result: FillResult,
    mark_price: float | None = None,
) -> tuple[Order, Trade | None, EquitySnapshot]:
    """Persist an order fill, resting OPEN limit order, or rejection + trade/position/snapshot."""
    order = Order(
        run_id=simulator.run_id,
        symbol=result.symbol,
        side=result.side.value,
        position_side=result.position_side.value if result.position_side else None,
        leverage=result.leverage,
        reduce_only=result.reduce_only,
        order_type=result.order_type.value,
        status=result.status.value,
        requested_qty=result.requested_qty,
        filled_qty=result.filled_qty,
        limit_price=result.limit_price,
        take_profit_price=result.take_profit_price,
        stop_loss_price=result.stop_loss_price,
        avg_fill_price=result.fill_price,
        fee_usdt=result.fee_usdt,
        reject_reason=result.reject_reason,
        created_at=result.executed_at,
        filled_at=result.executed_at if result.status == OrderStatus.FILLED else None,
    )
    session.add(order)
    await session.flush()

    for cancelled_id in result.cancelled_order_ids:
        c_ord = await session.get(Order, cancelled_id)
        if c_ord is not None and c_ord.status == OrderStatus.OPEN.value:
            c_ord.status = OrderStatus.CANCELLED.value

    if (
        result.status == OrderStatus.OPEN
        and result.order_type == OrderType.LIMIT
        and result.limit_price is not None
    ):
        simulator.register_open_order(
            order_id=order.id,
            symbol=result.symbol,
            side=result.side,
            position_side=result.position_side,
            leverage=result.leverage,
            reduce_only=result.reduce_only,
            limit_price=result.limit_price,
            qty=result.requested_qty,
            margin_budget=result.reserved_margin_budget or None,
            take_profit_price=result.take_profit_price,
            stop_loss_price=result.stop_loss_price,
            created_at=result.executed_at,
        )

    trade: Trade | None = None
    if result.status == OrderStatus.FILLED and result.fill_price is not None:
        trade = Trade(
            run_id=simulator.run_id,
            order_id=order.id,
            symbol=result.symbol,
            side=result.side.value,
            position_side=result.position_side.value if result.position_side else None,
            leverage=result.leverage,
            margin_released=result.margin_released,
            qty=result.filled_qty,
            price=result.fill_price,
            fee_usdt=result.fee_usdt,
            realized_pnl=result.realized_pnl,
            executed_at=result.executed_at,
        )
        session.add(trade)
        await _sync_position_row(session, simulator, result.symbol, result.executed_at)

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


async def persist_limit_fill(
    session: AsyncSession,
    simulator: PaperSimulator,
    order_id: int,
    result: FillResult,
    mark_price: float | None = None,
) -> tuple[Order | None, Trade | None, EquitySnapshot]:
    """Update an existing OPEN limit order to FILLED and persist its trade, position, and equity."""
    order = await session.get(Order, order_id)
    if order is not None:
        order.status = result.status.value
        order.filled_qty = result.filled_qty
        order.avg_fill_price = result.fill_price
        order.fee_usdt = result.fee_usdt
        order.reject_reason = result.reject_reason
        if result.status == OrderStatus.FILLED:
            order.filled_at = result.executed_at

    trade: Trade | None = None
    if order is not None and result.status == OrderStatus.FILLED and result.fill_price is not None:
        for cancelled_id in result.cancelled_order_ids:
            c_ord = await session.get(Order, cancelled_id)
            if c_ord is not None and c_ord.status == OrderStatus.OPEN.value:
                c_ord.status = OrderStatus.CANCELLED.value
        trade = Trade(
            run_id=simulator.run_id,
            order_id=order.id,
            symbol=result.symbol,
            side=result.side.value,
            position_side=result.position_side.value if result.position_side else None,
            leverage=result.leverage,
            margin_released=result.margin_released,
            qty=result.filled_qty,
            price=result.fill_price,
            fee_usdt=result.fee_usdt,
            realized_pnl=result.realized_pnl,
            executed_at=result.executed_at,
        )
        session.add(trade)
        await _sync_position_row(session, simulator, result.symbol, result.executed_at)

    snapshot = simulator.build_equity_snapshot(
        mark_price=mark_price or result.fill_price,
        timestamp=result.executed_at,
    )
    session.add(snapshot)
    await session.commit()
    if order is not None:
        await session.refresh(order)
    if trade is not None:
        await session.refresh(trade)
    await session.refresh(snapshot)
    return order, trade, snapshot
