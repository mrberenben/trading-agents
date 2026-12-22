"""Application runtime container holding active market provider, WS hub, and simulators."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import EquitySnapshot, Order, Position, Run, Trade
from app.engine.simulator import PaperSimulator
from app.market.base import MarketDataProvider, MarketEventCallback
from app.market.binance import BinanceMarketDataProvider
from app.market.replay import ParquetReplayProvider, discover_replay_intervals
from app.schemas.market import MarketModeStatus
from app.schemas.trading import OrderSide, PositionSide

logger = logging.getLogger(__name__)


@dataclass
class AppRuntime:
    """Shared singleton services attached to FastAPI app.state during lifespan."""

    market_provider: MarketDataProvider
    simulators: dict[int, PaperSimulator] = field(default_factory=dict)
    run_statuses: dict[int, str] = field(default_factory=dict)
    skip_triggers_for_ts: dict[int, int | None] = field(default_factory=dict)
    sim_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    active_run_id: int | None = None
    decision_interval_sec: int = 60
    historical_dir: Path = field(default_factory=lambda: settings.data_dir / "historical")
    futures_context: Any | None = None
    alpha_predictor: Any | None = None
    _alpha_load_attempted: bool = False
    _market_switch_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _market_event_callback: MarketEventCallback | None = None
    _unsubscribe_market: Callable[[], None] | None = None
    _manage_stream_lifecycle: bool = True

    @property
    def market_mode(self) -> Literal["live", "replay"]:
        return "replay" if isinstance(self.market_provider, ParquetReplayProvider) else "live"

    def get_alpha_predictor(self) -> Any | None:
        """Lazily load LightGBM AlphaSignalPredictor once from settings.alpha_model_dir if present."""
        if self.alpha_predictor is not None:
            return self.alpha_predictor if getattr(self.alpha_predictor, "is_loaded", False) else None
        if self._alpha_load_attempted:
            return None
        self._alpha_load_attempted = True
        try:
            from ml.alpha.lgbm_signal import AlphaSignalPredictor

            predictor = AlphaSignalPredictor(settings.alpha_model_dir)
            if predictor.load():
                self.alpha_predictor = predictor
                logger.info("Loaded LightGBM alpha model from %s", settings.alpha_model_dir)
                return predictor
        except Exception as exc:  # noqa: BLE001
            logger.debug("LightGBM alpha predictor unavailable: %s", exc)
        return None

    def attach_market_listener(
        self,
        callback: MarketEventCallback,
        manage_stream: bool = True,
    ) -> None:
        """Subscribe a persistent callback that follows provider hot-swaps."""
        self._market_event_callback = callback
        self._manage_stream_lifecycle = manage_stream
        if self._unsubscribe_market is not None:
            self._unsubscribe_market()
        self._unsubscribe_market = self.market_provider.subscribe(callback)

    def detach_market_listener(self) -> None:
        if self._unsubscribe_market is not None:
            self._unsubscribe_market()
            self._unsubscribe_market = None

    def get_market_mode_status(self, focus_symbol: str = "BTCUSDT") -> MarketModeStatus:
        """Return live vs historical replay telemetry and available replay intervals."""
        if isinstance(self.market_provider, ParquetReplayProvider):
            return self.market_provider.get_status(focus_symbol=focus_symbol)
        return MarketModeStatus(
            mode="live",
            interval=settings.default_kline_interval,
            speed_multiplier=1.0,
            is_paused=False,
            preset="volatile",
            focus_symbol=focus_symbol.upper(),
            available_replay_intervals=discover_replay_intervals(self.historical_dir),
            presets=[],
        )

    async def switch_market_mode(
        self,
        mode: Literal["live", "replay"],
        interval: str = "5m",
        speed_multiplier: float = 20.0,
        preset: str = "volatile",
        focus_symbol: str = "BTCUSDT",
        paused: bool = False,
    ) -> MarketModeStatus:
        """Hot-swap the active MarketDataProvider between Live Binance and Historical Replay."""
        async with self._market_switch_lock:
            if mode == "replay":
                available = discover_replay_intervals(self.historical_dir)
                if not available:
                    raise ValueError(
                        f"No historical Parquet files found under {self.historical_dir}."
                    )
                chosen_interval = interval if interval in available else available[0]
                new_provider: MarketDataProvider = ParquetReplayProvider(
                    historical_dir=self.historical_dir,
                    symbols=settings.watched_symbols,
                    interval=chosen_interval,
                    speed_multiplier=speed_multiplier,
                    base_step_interval_sec=5.0,
                    preset=preset,
                    focus_symbol=focus_symbol,
                    paused=paused,
                )
            else:
                new_provider = BinanceMarketDataProvider(
                    symbols=settings.watched_symbols,
                    rest_base_url=settings.binance_rest_base_url,
                    ws_base_url=settings.binance_ws_base_url,
                    default_kline_interval=settings.default_kline_interval,
                    orderbook_broadcast_interval_ms=settings.orderbook_broadcast_interval_ms,
                )

            old_provider = self.market_provider
            if self._unsubscribe_market is not None:
                self._unsubscribe_market()
                self._unsubscribe_market = None

            if self._manage_stream_lifecycle:
                await old_provider.stop()

            self.market_provider = new_provider
            if mode == "replay":
                for rid, sim in self.simulators.items():
                    if sim.feed_mode == "replay":
                        self.skip_triggers_for_ts[rid] = None
            if self._market_event_callback is not None:
                self._unsubscribe_market = new_provider.subscribe(self._market_event_callback)

            if self._manage_stream_lifecycle:
                await new_provider.start()

            logger.info(
                "Switched market provider to %s (interval=%s speed=%.1fx preset=%s)",
                mode,
                interval,
                speed_multiplier,
                preset,
            )
            return self.get_market_mode_status(focus_symbol=focus_symbol)

    async def control_replay(
        self,
        action: Literal["pause", "resume", "set_speed", "seek"],
        speed_multiplier: float | None = None,
        preset: str | None = None,
        focus_symbol: str | None = None,
    ) -> MarketModeStatus:
        """Apply in-place playback controls while Historical Replay Mode is active."""
        async with self._market_switch_lock:
            if not isinstance(self.market_provider, ParquetReplayProvider):
                msg = "Replay controls are only available while Replay Mode is active."
                raise TypeError(msg)
            if action == "pause":
                self.market_provider.pause()
            elif action == "resume":
                self.market_provider.resume()
            elif action == "set_speed":
                if speed_multiplier is None:
                    raise ValueError("speed_multiplier is required for set_speed.")
                self.market_provider.set_speed(speed_multiplier)
            elif action == "seek":
                if not preset:
                    raise ValueError("preset is required for seek.")
                for rid, sim in self.simulators.items():
                    if sim.feed_mode == "replay":
                        self.skip_triggers_for_ts[rid] = None
                self.market_provider.seek_preset(preset, focus_symbol=focus_symbol)
            return self.market_provider.get_status(focus_symbol=focus_symbol)

    async def get_or_load_simulator(
        self, session: AsyncSession, run: Run
    ) -> PaperSimulator:
        """Return active in-memory PaperSimulator for a run, or reconstruct it from SQLite."""
        self.run_statuses[run.id] = run.status
        if run.status not in ("RUNNING", "PAUSED"):
            self.simulators.pop(run.id, None)
        else:
            existing = self.simulators.get(run.id)
            if existing is not None:
                return existing

        sim = PaperSimulator(
            run_id=run.id,
            symbol=run.symbol,
            initial_capital=run.initial_capital,
            fee_rate=settings.default_taker_fee_rate,
            maker_fee_rate=settings.default_maker_fee_rate,
            slippage_bps=settings.default_slippage_bps,
            maintenance_margin_rate=settings.default_maintenance_margin_rate,
            feed_mode=getattr(run, "feed_mode", None) or "live",
        )

        # Rehydrate open positions
        pos_rows = (
            await session.scalars(select(Position).where(Position.run_id == run.id))
        ).all()
        for row in pos_rows:
            pos = sim.get_position(row.symbol)
            pos.qty = row.qty
            pos.avg_entry_price = row.avg_entry_price
            pos.leverage = max(1, int(getattr(row, "leverage", 1) or 1))
            pos.margin_used = float(getattr(row, "margin_used", 0.0) or 0.0)
            pos.liquidation_price = getattr(row, "liquidation_price", None)
            pos.take_profit_price = getattr(row, "take_profit_price", None)
            pos.stop_loss_price = getattr(row, "stop_loss_price", None)
            if row.qty > 0:
                raw_side = str(getattr(row, "side", "LONG") or "LONG").upper()
                pos.side = (
                    PositionSide(raw_side)
                    if raw_side in ("LONG", "SHORT")
                    else PositionSide.LONG
                )
                if pos.margin_used <= 0 and pos.avg_entry_price > 0:
                    pos.margin_used = (pos.qty * pos.avg_entry_price) / float(pos.leverage)
            else:
                pos.side = PositionSide.FLAT
            p_ticker = self.market_provider.get_latest_ticker(row.symbol)
            if p_ticker is not None and p_ticker.price > 0:
                sim.last_mark_prices[row.symbol.upper()] = p_ticker.price

        # Rehydrate realized PnL and trade stats
        trade_rows = (
            await session.scalars(select(Trade).where(Trade.run_id == run.id))
        ).all()
        sim.realized_pnl = sum(t.realized_pnl for t in trade_rows)
        sim.trade_count = len(trade_rows)
        closed_trades = [
            t
            for t in trade_rows
            if (float(getattr(t, "margin_released", 0.0) or 0.0) > 0.0)
            or (getattr(t, "position_side", None) is None and t.side == "SELL")
        ]
        sim.closed_trade_count = len(closed_trades)
        sim.win_count = sum(1 for t in closed_trades if t.realized_pnl > 0)

        # Rehydrate resting OPEN LIMIT orders so reservations and matching survive restarts
        open_order_rows = (
            await session.scalars(
                select(Order)
                .where(Order.run_id == run.id, Order.status == "OPEN")
                .order_by(Order.id.asc())
            )
        ).all()
        for o_row in open_order_rows:
            if o_row.limit_price is not None and o_row.limit_price > 0:
                raw_ps = getattr(o_row, "position_side", None)
                p_side = PositionSide(raw_ps) if raw_ps in ("LONG", "SHORT") else None
                sim.register_open_order(
                    order_id=o_row.id,
                    symbol=o_row.symbol,
                    side=OrderSide(o_row.side),
                    position_side=p_side,
                    leverage=max(1, int(getattr(o_row, "leverage", 1) or 1)),
                    reduce_only=bool(getattr(o_row, "reduce_only", False)),
                    limit_price=o_row.limit_price,
                    qty=o_row.requested_qty,
                    take_profit_price=getattr(o_row, "take_profit_price", None),
                    stop_loss_price=getattr(o_row, "stop_loss_price", None),
                    created_at=o_row.created_at,
                )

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

        if run.status in ("RUNNING", "PAUSED"):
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
