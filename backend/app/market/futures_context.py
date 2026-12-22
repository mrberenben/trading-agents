"""Public read-only Binance USDT-M Futures context provider & !forceOrder@arr recorder.

Strictly uses unauthenticated public market-data endpoints only (zero API keys, zero trading APIs):
  - REST: https://fapi.binance.com/fapi/v1/premiumIndex
  - REST: https://fapi.binance.com/fapi/v1/depth?limit=100
  - REST: https://fapi.binance.com/futures/data/openInterestHist (rolling 125 x 5m)
  - REST: https://fapi.binance.com/futures/data/topLongShortPositionRatio
  - REST: https://fapi.binance.com/futures/data/topLongShortAccountRatio
  - REST: https://fapi.binance.com/futures/data/globalLongShortAccountRatio
  - REST: https://fapi.binance.com/futures/data/takerlongshortRatio
  - WS (recording only): wss://fstream.binance.com/ws/!forceOrder@arr -> data/futures/liquidations_live.parquet
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import websockets

logger = logging.getLogger(__name__)


def _compute_depth_imbalances(
    bids: list[list[Any]],
    asks: list[list[Any]],
) -> tuple[float, float]:
    """Compute cumulative +-1% and +-2% bid vs ask notional imbalance in [-1, +1]."""
    if not bids or not asks:
        return 0.0, 0.0
    try:
        best_bid = float(bids[0][0])
        best_ask = float(asks[0][0])
    except (TypeError, ValueError, IndexError):
        return 0.0, 0.0
    mid = 0.5 * (best_bid + best_ask)
    if mid <= 0.0:
        return 0.0, 0.0

    bid_1, bid_2 = 0.0, 0.0
    for lvl in bids:
        try:
            px, qty = float(lvl[0]), float(lvl[1])
        except (TypeError, ValueError, IndexError):
            continue
        dist = (mid - px) / mid
        notional = px * qty
        if dist <= 0.01:
            bid_1 += notional
        if dist <= 0.02:
            bid_2 += notional

    ask_1, ask_2 = 0.0, 0.0
    for lvl in asks:
        try:
            px, qty = float(lvl[0]), float(lvl[1])
        except (TypeError, ValueError, IndexError):
            continue
        dist = (px - mid) / mid
        notional = px * qty
        if dist <= 0.01:
            ask_1 += notional
        if dist <= 0.02:
            ask_2 += notional

    imb_1 = (bid_1 - ask_1) / (bid_1 + ask_1) if (bid_1 + ask_1) > 0.0 else 0.0
    imb_2 = (bid_2 - ask_2) / (bid_2 + ask_2) if (bid_2 + ask_2) > 0.0 else 0.0
    return max(-1.0, min(1.0, imb_1)), max(-1.0, min(1.0, imb_2))


class FuturesContextProvider:
    """Async public Futures market-data poller + local realized-liquidation Parquet recorder."""

    def __init__(
        self,
        symbols: list[str],
        rest_base_url: str = "https://fapi.binance.com",
        ws_base_url: str = "wss://fstream.binance.com",
        poll_interval_sec: float = 30.0,
        liq_output_path: Path | None = None,
        enable_liq_recorder: bool = True,
        rest_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._symbols = [s.upper() for s in symbols]
        self._symbol_set = set(self._symbols)
        self._rest_base_url = rest_base_url.rstrip("/")
        self._ws_base_url = ws_base_url.rstrip("/")
        self._poll_interval_sec = max(10.0, float(poll_interval_sec))
        self._liq_output_path = liq_output_path or Path("data/futures/liquidations_live.parquet")
        self._enable_liq_recorder = enable_liq_recorder

        self._external_client = rest_client is not None
        self._client: httpx.AsyncClient | None = rest_client
        self._snapshots: dict[str, dict[str, float]] = {}
        self._oi_history: dict[str, list[tuple[int, float]]] = {}
        self._liq_buffer: list[dict[str, Any]] = []

        self._stop_event = asyncio.Event()
        self._poll_task: asyncio.Task[None] | None = None
        self._ws_task: asyncio.Task[None] | None = None

    def get_snapshot(self, symbol: str) -> dict[str, float]:
        """Return latest cached Futures scalar snapshot for ``symbol`` (empty if unavailable)."""
        return dict(self._snapshots.get(symbol.upper(), {}))

    def get_oi_history(self, symbol: str) -> list[tuple[int, float]]:
        """Return cached rolling 5m OI history as sorted ``(timestamp_ms, open_interest_usdt)``."""
        return list(self._oi_history.get(symbol.upper(), []))

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._rest_base_url,
                timeout=httpx.Timeout(10.0),
            )
        self._stop_event.clear()
        self._poll_task = asyncio.create_task(self._poll_loop(), name="futures-context-poll")
        if self._enable_liq_recorder:
            self._ws_task = asyncio.create_task(
                self._liquidation_ws_loop(), name="futures-forceorder-recorder"
            )

    async def stop(self) -> None:
        self._stop_event.set()
        for task in (self._poll_task, self._ws_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._poll_task = None
        self._ws_task = None
        await self._flush_liquidations_async()
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    async def _safe_get_json(self, path: str, params: dict[str, Any]) -> Any | None:
        if self._client is None:
            return None
        try:
            resp = await self._client.get(path, params=params)
            if resp.status_code != 200:
                return None
            return resp.json()
        except (httpx.HTTPError, ValueError):
            return None

    async def poll_symbol_once(self, symbol: str, include_slow: bool = True) -> None:
        """Fetch latest public Futures metrics & orderbook depth for one symbol."""
        sym = symbol.upper()
        snap = dict(self._snapshots.get(sym, {}))

        # 1. Fast feeds: premiumIndex (funding + perp-spot basis) & depth (limit=1000 for +-1%/2%)
        prem, depth = await asyncio.gather(
            self._safe_get_json("/fapi/v1/premiumIndex", {"symbol": sym}),
            self._safe_get_json("/fapi/v1/depth", {"symbol": sym, "limit": 1000}),
        )
        if isinstance(prem, dict):
            try:
                mark = float(prem.get("markPrice") or 0.0)
                idx = float(prem.get("indexPrice") or 0.0)
                fr = float(prem.get("lastFundingRate") or 0.0)
                snap["funding_rate"] = fr
                if idx > 0.0 and mark > 0.0:
                    snap["premium_close"] = (mark - idx) / idx
            except (TypeError, ValueError):
                pass

        if isinstance(depth, dict):
            imb1, imb2 = _compute_depth_imbalances(
                depth.get("bids") or [], depth.get("asks") or []
            )
            snap["depth_imb_1pct"] = imb1
            snap["depth_imb_2pct"] = imb2

        # 2. 5m positioning feeds: rolling 125-bar OI history, funding history, all 3 L/S ratios & taker L/S
        if include_slow:
            oi_raw, fund_hist, top_pos, top_acc, glob_ls, taker_ls = await asyncio.gather(
                self._safe_get_json(
                    "/futures/data/openInterestHist",
                    {"symbol": sym, "period": "5m", "limit": 125},
                ),
                self._safe_get_json(
                    "/fapi/v1/fundingRate",
                    {"symbol": sym, "limit": 2},
                ),
                self._safe_get_json(
                    "/futures/data/topLongShortPositionRatio",
                    {"symbol": sym, "period": "5m", "limit": 2},
                ),
                self._safe_get_json(
                    "/futures/data/topLongShortAccountRatio",
                    {"symbol": sym, "period": "5m", "limit": 2},
                ),
                self._safe_get_json(
                    "/futures/data/globalLongShortAccountRatio",
                    {"symbol": sym, "period": "5m", "limit": 2},
                ),
                self._safe_get_json(
                    "/futures/data/takerlongshortRatio",
                    {"symbol": sym, "period": "5m", "limit": 2},
                ),
            )
            if isinstance(fund_hist, list) and len(fund_hist) >= 2:
                try:
                    prev_fr = float(fund_hist[-2]["fundingRate"])
                    curr_fr = float(fund_hist[-1]["fundingRate"])
                    snap["funding_chg_bps"] = max(-50.0, min(50.0, (curr_fr - prev_fr) * 10_000.0))
                except (KeyError, TypeError, ValueError):
                    pass
            if isinstance(oi_raw, list) and oi_raw:
                parsed_oi: list[tuple[int, float]] = []
                for item in oi_raw:
                    try:
                        ts = int(item["timestamp"])
                        val = float(item["sumOpenInterestValue"])
                        if ts > 0 and val > 0.0:
                            parsed_oi.append((ts, val))
                    except (KeyError, TypeError, ValueError):
                        continue
                if parsed_oi:
                    parsed_oi.sort(key=lambda x: x[0])
                    self._oi_history[sym] = parsed_oi

            for raw_list, field_key, target_key in (
                (top_pos, "longShortRatio", "top_pos_ls_ratio"),
                (top_acc, "longShortRatio", "top_acc_ls_ratio"),
                (glob_ls, "longShortRatio", "global_ls_ratio"),
                (taker_ls, "buySellRatio", "taker_ls_ratio"),
            ):
                if isinstance(raw_list, list) and raw_list:
                    try:
                        snap[target_key] = float(raw_list[-1][field_key])
                    except (KeyError, TypeError, ValueError):
                        pass

        if snap:
            self._snapshots[sym] = snap

    async def _poll_loop(self) -> None:
        tick = 0
        while not self._stop_event.is_set():
            include_slow = (tick % 2) == 0  # slow 5m ratios/OI every 60s, fast basis/depth every 30s
            for sym in self._symbols:
                if self._stop_event.is_set():
                    break
                try:
                    await self.poll_symbol_once(sym, include_slow=include_slow)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("FuturesContext poll failed for %s: %s", sym, exc)
                await asyncio.sleep(0.25)
            tick += 1
            if len(self._liq_buffer) >= 20:
                await self._flush_liquidations_async()
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._poll_interval_sec)
            except TimeoutError:
                pass

    async def _liquidation_ws_loop(self) -> None:
        """Record public realized liquidations (!forceOrder@arr) locally for future retrains."""
        ws_url = f"{self._ws_base_url}/ws/!forceOrder@arr"
        backoff = 2.0
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20) as ws:
                    backoff = 2.0
                    async for raw in ws:
                        if self._stop_event.is_set():
                            break
                        try:
                            msg = json.loads(raw)
                            o = msg.get("o") if isinstance(msg, dict) else None
                            if not isinstance(o, dict):
                                continue
                            sym = str(o.get("s") or "").upper()
                            if sym not in self._symbol_set:
                                continue
                            side = str(o.get("S") or "").upper()  # SELL = long liquidated, BUY = short liquidated
                            px = float(o.get("ap") or o.get("p") or 0.0)
                            qty = float(o.get("q") or 0.0)
                            ts_ms = int(o.get("T") or msg.get("E") or 0)
                            usd = px * qty
                            if ts_ms > 0 and usd > 0.0:
                                self._liq_buffer.append(
                                    {
                                        "timestamp_ms": ts_ms,
                                        "symbol": sym,
                                        "side": "LONG_LIQ" if side == "SELL" else "SHORT_LIQ",
                                        "price": px,
                                        "notional_usd": usd,
                                    }
                                )
                                if len(self._liq_buffer) >= 50:
                                    await self._flush_liquidations_async()
                        except (ValueError, TypeError):
                            continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.debug("Public !forceOrder@arr stream reconnect in %.1fs: %s", backoff, exc)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                except TimeoutError:
                    pass
                backoff = min(30.0, backoff * 2.0)

    async def _flush_liquidations_async(self) -> None:
        """Offload atomic Parquet append to a worker thread so the event loop never stalls."""
        if not self._liq_buffer:
            return
        batch = list(self._liq_buffer)
        self._liq_buffer.clear()
        await asyncio.to_thread(self._flush_liquidations_sync, batch)

    def _flush_liquidations_sync(self, batch: list[dict[str, Any]]) -> None:
        if not batch:
            return
        try:
            self._liq_output_path.parent.mkdir(parents=True, exist_ok=True)
            new_df = pd.DataFrame(batch)
            if self._liq_output_path.exists():
                existing = pd.read_parquet(self._liq_output_path)
                merged = pd.concat([existing, new_df], ignore_index=True)
            else:
                merged = new_df
            tmp_path = self._liq_output_path.with_suffix(".parquet.tmp")
            merged.to_parquet(tmp_path, index=False)
            os.replace(tmp_path, self._liq_output_path)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed flushing live liquidations parquet: %s", exc)
