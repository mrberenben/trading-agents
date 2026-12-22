"""WebSocket broadcast hub and /ws/stream endpoint for live market & sim updates."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from app.market.base import SUPPORTED_INTERVALS, MarketEvent
from app.schemas.ws import WSEnvelope

logger = logging.getLogger(__name__)

router = APIRouter(tags=["websocket"])


@dataclass(eq=False)
class ClientSubscription:
    """Active client WebSocket connection and its current market focus."""

    websocket: WebSocket
    symbol: str
    interval: str


class WebSocketHub:
    """Manages connected WebSocket clients and fans out typed event envelopes cleanly."""

    def __init__(self) -> None:
        self._clients: set[ClientSubscription] = set()
        self._lock = asyncio.Lock()

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def connect(
        self, websocket: WebSocket, symbol: str, interval: str
    ) -> ClientSubscription:
        await websocket.accept()
        sub = ClientSubscription(
            websocket=websocket,
            symbol=symbol.upper(),
            interval=interval,
        )
        async with self._lock:
            self._clients.add(sub)
        return sub

    async def disconnect(self, sub: ClientSubscription) -> None:
        async with self._lock:
            self._clients.discard(sub)

    async def _send_safe(self, sub: ClientSubscription, payload: str) -> bool:
        try:
            await sub.websocket.send_text(payload)
            return True
        except Exception:  # noqa: BLE001
            await self.disconnect(sub)
            return False

    async def send_envelope(
        self, sub: ClientSubscription, event_type: str, data: dict[str, Any], ts_ms: int | None = None
    ) -> bool:
        envelope = WSEnvelope(
            type=event_type,
            ts=ts_ms or int(time.time() * 1000),
            data=data,
        )
        return await self._send_safe(sub, envelope.model_dump_json())

    async def broadcast_market_event(self, event: MarketEvent) -> None:
        """Fan out live market events to matching subscribed WebSocket clients."""
        async with self._lock:
            clients = list(self._clients)
        if not clients:
            return

        envelope = WSEnvelope(type=event.event_type, ts=event.ts_ms, data=event.data)
        payload = envelope.model_dump_json()

        targets: list[ClientSubscription] = []
        event_sym = event.symbol.upper()
        event_interval = event.data.get("interval")

        for sub in clients:
            if event.event_type == "market.ticker":
                targets.append(sub)
            elif event.event_type == "market.orderbook":
                if sub.symbol == event_sym:
                    targets.append(sub)
            elif event.event_type == "market.kline":
                if sub.symbol == event_sym and (
                    event_interval is None or sub.interval == event_interval
                ):
                    targets.append(sub)
            else:
                targets.append(sub)

        if targets:
            await asyncio.gather(*(self._send_safe(sub, payload) for sub in targets))

    async def broadcast_sim_event(
        self, event_type: str, data: dict[str, Any], ts_ms: int | None = None
    ) -> None:
        """Broadcast simulation & agent events (sim.order_update, sim.portfolio, agent.decision)."""
        async with self._lock:
            clients = list(self._clients)
        if not clients:
            return

        envelope = WSEnvelope(
            type=event_type,
            ts=ts_ms or int(time.time() * 1000),
            data=data,
        )
        payload = envelope.model_dump_json()
        await asyncio.gather(*(self._send_safe(sub, payload) for sub in clients))

    async def close_all(self) -> None:
        """Close all connected client sockets gracefully on server shutdown."""
        async with self._lock:
            clients = list(self._clients)
            self._clients.clear()
        for sub in clients:
            with contextlib.suppress(Exception):
                await sub.websocket.close(code=1001)


@router.websocket("/ws/stream")
async def websocket_stream(
    websocket: WebSocket,
    symbol: str = Query(default="BTCUSDT"),
    interval: str = Query(default="1m"),
) -> None:
    """Live WebSocket stream pushing market.ticker, market.kline, market.orderbook, and sim.*."""
    hub: WebSocketHub = websocket.app.state.ws_hub
    runtime = websocket.app.state.runtime

    clean_symbol = symbol.upper()
    clean_interval = interval if interval in SUPPORTED_INTERVALS else "1m"

    sub = await hub.connect(websocket, symbol=clean_symbol, interval=clean_interval)
    try:
        provider = runtime.market_provider
        with contextlib.suppress(Exception):
            await provider.ensure_kline_stream(clean_symbol, clean_interval)

        # Send immediate cached ticker & orderbook snapshot so clients hydrate without waiting
        ticker = provider.get_latest_ticker(clean_symbol)
        if ticker is not None:
            await hub.send_envelope(
                sub,
                "market.ticker",
                ticker.model_dump(),
                ts_ms=ticker.timestamp_ms,
            )

        with contextlib.suppress(Exception):
            ob = await provider.get_orderbook(clean_symbol, depth=20)
            if ob.bids or ob.asks:
                await hub.send_envelope(
                    sub,
                    "market.orderbook",
                    ob.model_dump(),
                    ts_ms=ob.timestamp_ms,
                )

        while True:
            raw_text = await websocket.receive_text()
            try:
                msg = json.loads(raw_text)
            except json.JSONDecodeError:
                continue

            msg_type = msg.get("type")
            if msg_type == "ping":
                await hub.send_envelope(sub, "pong", {})
            elif msg_type == "subscribe":
                cur_provider = runtime.market_provider
                new_sym = str(msg.get("symbol") or sub.symbol).upper()
                new_iv = str(msg.get("interval") or sub.interval)
                if new_iv not in SUPPORTED_INTERVALS:
                    new_iv = sub.interval
                sub.symbol = new_sym
                sub.interval = new_iv
                with contextlib.suppress(Exception):
                    await cur_provider.ensure_kline_stream(new_sym, new_iv)
                new_ticker = cur_provider.get_latest_ticker(new_sym)
                if new_ticker is not None:
                    await hub.send_envelope(
                        sub,
                        "market.ticker",
                        new_ticker.model_dump(),
                        ts_ms=new_ticker.timestamp_ms,
                    )
                with contextlib.suppress(Exception):
                    new_ob = await cur_provider.get_orderbook(new_sym, depth=20)
                    if new_ob.bids or new_ob.asks:
                        await hub.send_envelope(
                            sub,
                            "market.orderbook",
                            new_ob.model_dump(),
                            ts_ms=new_ob.timestamp_ms,
                        )
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        logger.debug("WebSocket client closed with error: %s", exc)
    finally:
        await hub.disconnect(sub)
