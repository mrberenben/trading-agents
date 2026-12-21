"""Application runtime container holding active market provider, WS hub, and simulators."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from fastapi import Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import EquitySnapshot, Position, Run, Trade
from app.engine.simulator import PaperSimulator
from app.market.base import MarketDataProvider
from app.market.binance import BinanceMarketDataProvider
from app.market.replay import ParquetReplayProvider

logger = logging.getLogger(__name__)


@dataclass
class AppRuntime:
    """Shared singleton services attached to FastAPI app.state during lifespan."""

    market_provider: MarketDataProvider
    simulators: dict[int, PaperSimulator] = field(default_factory=dict)
    active_run_id: int | None = None
    decision_interval_sec: int = 60

    async def get_or_load_simulator(
        self, session: AsyncSession, run: Run
    ) -> PaperSimulator:
        """Return active in-memory PaperSimulator for a run, or reconstruct it from SQLite."""
        existing = self.simulators.get(run.id)
        if existing is not None:
            return existing

        sim = PaperSimulator(
            run_id=run.id,
            symbol=run.symbol,
            initial_capital=run.initial_capital,
            fee_rate=settings.default_fee_rate,
            slippage_bps=settings.default_slippage_bps,
        )

        # Rehydrate open positions
        pos_rows = (
            await session.scalars(select(Position).where(Position.run_id == run.id))
        ).all()
        for row in pos_rows:
            pos = sim.get_position(row.symbol)
            pos.qty = row.qty
            pos.avg_entry_price = row.avg_entry_price
            p_ticker = self.market_provider.get_latest_ticker(row.symbol)
            if p_ticker is not None and p_ticker.price > 0:
                sim.last_mark_prices[row.symbol.upper()] = p_ticker.price

        # Rehydrate realized PnL and trade stats
        trade_rows = (
            await session.scalars(select(Trade).where(Trade.run_id == run.id))
        ).all()
        sim.realized_pnl = sum(t.realized_pnl for t in trade_rows)
        sim.trade_count = len(trade_rows)
        sim.closed_trade_count = sum(1 for t in trade_rows if t.side == "SELL")
        sim.win_count = sum(1 for t in trade_rows if t.side == "SELL" and t.realized_pnl > 0)

        # Rehydrate latest cash & benchmark if equity snapshots exist
        latest_snap = await session.scalar(
            select(EquitySnapshot)
            .where(EquitySnapshot.run_id == run.id)
            .order_by(EquitySnapshot.id.desc())
            .limit(1)
        )
        if latest_snap is not None:
            sim.cash_usdt = latest_snap.cash_usdt

        ticker = self.market_provider.get_latest_ticker(run.symbol)
        if ticker is not None:
            sim.update_mark_price(run.symbol, ticker.price)

        self.simulators[run.id] = sim
        return sim


def build_default_market_provider() -> MarketDataProvider:
    """Instantiate the configured MarketDataProvider (Binance public or Parquet replay)."""
    historical_dir = settings.data_dir / "historical"
    if settings.market_provider == "replay":
        return ParquetReplayProvider(
            historical_dir=historical_dir,
            symbols=settings.watched_symbols,
            interval=settings.default_kline_interval,
            speed_multiplier=settings.replay_speed_multiplier,
        )

    return BinanceMarketDataProvider(
        symbols=settings.watched_symbols,
        rest_base_url=settings.binance_rest_base_url,
        ws_base_url=settings.binance_ws_base_url,
        default_kline_interval=settings.default_kline_interval,
        orderbook_broadcast_interval_ms=settings.orderbook_broadcast_interval_ms,
    )


def get_runtime(request: Request) -> AppRuntime:
    """FastAPI dependency to access the initialized AppRuntime."""
    return request.app.state.runtime
