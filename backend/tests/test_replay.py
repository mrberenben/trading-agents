"""Unit tests for the Parquet historical replay fallback provider."""

from pathlib import Path

import pandas as pd

from app.market.base import MarketDataProvider, MarketEvent
from app.market.replay import ParquetReplayProvider


async def test_parquet_replay_loads_file_and_emits_events(tmp_path: Path) -> None:
    """Verify ParquetReplayProvider satisfies MarketDataProvider and streams bars."""
    df = pd.DataFrame(
        [
            {
                "open_time_ms": 1730000000000,
                "close_time_ms": 1730000299999,
                "open": 80000.0,
                "high": 80200.0,
                "low": 79900.0,
                "close": 80100.0,
                "volume": 120.5,
                "quote_volume": 9640000.0,
                "taker_buy_base_vol": 65.0,
            },
            {
                "open_time_ms": 1730000300000,
                "close_time_ms": 1730000599999,
                "open": 80100.0,
                "high": 80500.0,
                "low": 80050.0,
                "close": 80450.0,
                "volume": 140.0,
                "quote_volume": 11240000.0,
                "taker_buy_base_vol": 80.0,
            },
        ]
    )
    df.to_parquet(tmp_path / "BTCUSDT_5m.parquet", index=False)

    provider = ParquetReplayProvider(
        historical_dir=tmp_path,
        symbols=["BTCUSDT"],
        interval="5m",
        speed_multiplier=50.0,
    )
    assert isinstance(provider, MarketDataProvider)

    events: list[MarketEvent] = []

    async def listener(ev: MarketEvent) -> None:
        events.append(ev)

    unsub = provider.subscribe(listener)
    emitted = await provider.step()
    assert len(emitted) == 3
    assert {e.event_type for e in events} == {
        "market.ticker",
        "market.kline",
        "market.orderbook",
    }

    markets = await provider.get_markets()
    assert len(markets) == 1
    assert markets[0].price == 80100.0

    candles = await provider.get_candles("BTCUSDT", interval="5m", limit=10)
    assert len(candles) == 1
    assert candles[0].close == 80100.0

    ob = await provider.get_orderbook("BTCUSDT", depth=5)
    assert len(ob.bids) == 5
    assert len(ob.asks) == 5
    assert ob.spread > 0

    unsub()
    await provider.stop()
