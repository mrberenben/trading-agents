"""Integration tests for REST (/markets, /runs) and WebSocket (/ws/stream) endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.db.database import create_engine_and_sessionmaker, init_db
from app.main import create_app
from app.market.replay import ParquetReplayProvider
from app.schemas.market import Candle


def _build_test_app(tmp_path: Path, monkeypatch):
    from app import config, main
    from app.db import database

    db_path = tmp_path / "api_integration.db"
    db_url = f"sqlite+aiosqlite:///{db_path.as_posix()}"
    test_engine, test_sessions = create_engine_and_sessionmaker(db_url)

    monkeypatch.setattr(config.settings, "database_url", db_url)
    monkeypatch.setattr(database, "engine", test_engine)
    monkeypatch.setattr(database, "async_session_factory", test_sessions)
    monkeypatch.setattr(main, "init_db", lambda: init_db(test_engine, test_sessions))

    async def override_get_db():
        async with test_sessions() as session:
            yield session

    candles = {
        "BTCUSDT": [
            Candle(
                symbol="BTCUSDT",
                interval="1m",
                open_time_ms=1730000000000 + i * 60_000,
                close_time_ms=1730000059999 + i * 60_000,
                open=80_000.0 + i * 100.0,
                high=80_150.0 + i * 100.0,
                low=79_950.0 + i * 100.0,
                close=80_100.0 + i * 100.0,
                volume=10.0 + i,
                quote_volume=800_000.0,
                taker_buy_base_vol=5.0,
                is_closed=True,
            )
            for i in range(5)
        ],
        "ETHUSDT": [
            Candle(
                symbol="ETHUSDT",
                interval="1m",
                open_time_ms=1730000000000,
                close_time_ms=1730000059999,
                open=3_000.0,
                high=3_050.0,
                low=2_990.0,
                close=3_020.0,
                volume=50.0,
                quote_volume=150_000.0,
                taker_buy_base_vol=25.0,
                is_closed=True,
            )
        ],
    }

    replay = ParquetReplayProvider(
        historical_dir=tmp_path,
        symbols=["BTCUSDT", "ETHUSDT"],
        interval="1m",
        speed_multiplier=20.0,
        base_step_interval_sec=0.5,
        preloaded_candles=candles,
    )
    app = create_app(
        market_provider=replay,
        start_market_stream=True,
        enable_agent_runner=False,
    )
    app.dependency_overrides[database.get_db] = override_get_db
    return app


def test_markets_and_runs_rest_lifecycle(tmp_path: Path, monkeypatch) -> None:
    """Verify /markets and /runs REST endpoints including simulated order fills."""
    app = _build_test_app(tmp_path, monkeypatch)

    with TestClient(app) as client:
        # 1. Markets endpoints
        m_resp = client.get("/api/v1/markets")
        assert m_resp.status_code == 200
        markets = m_resp.json()
        assert {m["symbol"] for m in markets} == {"BTCUSDT", "ETHUSDT"}

        c_resp = client.get("/api/v1/markets/BTCUSDT/candles?interval=1m&limit=10")
        assert c_resp.status_code == 200
        assert len(c_resp.json()) >= 1

        bad_iv = client.get("/api/v1/markets/BTCUSDT/candles?interval=99m")
        assert bad_iv.status_code == 400

        ob_resp = client.get("/api/v1/markets/BTCUSDT/orderbook?depth=10")
        assert ob_resp.status_code == 200
        assert len(ob_resp.json()["bids"]) == 10

        flt_resp = client.get("/api/v1/markets/BTCUSDT/filters")
        assert flt_resp.status_code == 200
        assert flt_resp.json()["symbol"] == "BTCUSDT"

        # 2. Runs endpoints & simulated BUY / partial SELL
        create_resp = client.post(
            "/api/v1/runs",
            json={"symbol": "BTCUSDT", "timeframe": "1m", "initial_capital": 10000.0},
        )
        assert create_resp.status_code == 201
        run_id = create_resp.json()["run"]["id"]

        buy_resp = client.post(
            f"/api/v1/runs/{run_id}/orders",
            json={"side": "BUY", "notional_usdt": 2000.0},
        )
        assert buy_resp.status_code == 201
        assert buy_resp.json()["status"] == "FILLED"

        sell_resp = client.post(
            f"/api/v1/runs/{run_id}/orders",
            json={"side": "SELL", "size_pct": 0.5},
        )
        assert sell_resp.status_code == 201
        assert sell_resp.json()["status"] == "FILLED"

        orders_resp = client.get(f"/api/v1/runs/{run_id}/orders")
        assert orders_resp.status_code == 200
        assert orders_resp.json()["total"] == 2

        trades_resp = client.get(f"/api/v1/runs/{run_id}/trades")
        assert trades_resp.status_code == 200
        assert trades_resp.json()["total"] == 2

        decisions_resp = client.get(f"/api/v1/runs/{run_id}/decisions")
        assert decisions_resp.status_code == 200
        assert decisions_resp.json()["total"] == 0

        equity_resp = client.get(f"/api/v1/runs/{run_id}/equity")
        assert equity_resp.status_code == 200
        assert equity_resp.json()["total"] >= 3


def test_websocket_streams_ticker_kline_orderbook_and_handles_ping(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify /ws/stream pushes ticker, kline, and orderbook events without disconnects."""
    app = _build_test_app(tmp_path, monkeypatch)

    with (
        TestClient(app) as client,
        client.websocket_connect("/ws/stream?symbol=BTCUSDT&interval=1m") as ws,
    ):
        seen_types: set[str] = set()
        for _ in range(12):
            msg = ws.receive_json()
            assert "type" in msg and "ts" in msg and "data" in msg
            seen_types.add(msg["type"])
            if {"market.ticker", "market.kline", "market.orderbook"}.issubset(seen_types):
                break

        assert {"market.ticker", "market.kline", "market.orderbook"}.issubset(seen_types)

        ws.send_json({"type": "ping"})
        got_pong = False
        for _ in range(10):
            msg = ws.receive_json()
            if msg["type"] == "pong":
                got_pong = True
                break
        assert got_pong is True


def test_models_and_agent_lifecycle_endpoints(tmp_path: Path, monkeypatch) -> None:
    """Verify /models and /agent start/pause/stop/reset/status endpoints."""
    app = _build_test_app(tmp_path, monkeypatch)

    with TestClient(app) as client:
        models_resp = client.get("/api/v1/models")
        assert models_resp.status_code == 200
        models = models_resp.json()
        assert len(models) >= 1
        base_id = models[0]["id"]

        act_resp = client.post("/api/v1/models/activate", json={"model_version_id": base_id})
        assert act_resp.status_code == 200
        assert act_resp.json()["is_active"] is True

        idle_resp = client.get("/api/v1/agent/status")
        assert idle_resp.status_code == 200
        assert idle_resp.json()["status"] == "IDLE"

        start_resp = client.post(
            "/api/v1/agent/start",
            json={
                "symbol": "BTCUSDT",
                "timeframe": "1m",
                "decision_interval_sec": 30,
                "model_version_id": base_id,
                "thinking_enabled": True,
                "initial_capital": 10000.0,
            },
        )
        assert start_resp.status_code == 200
        body = start_resp.json()
        assert body["status"] == "RUNNING"
        assert body["run"]["thinking_enabled"] is True
        run_id = body["run"]["id"]

        pause_resp = client.post("/api/v1/agent/pause")
        assert pause_resp.status_code == 200
        assert pause_resp.json()["status"] == "PAUSED"

        resume_resp = client.post(
            "/api/v1/agent/start",
            json={"symbol": "BTCUSDT", "timeframe": "1m", "resume_if_paused": True},
        )
        assert resume_resp.status_code == 200
        assert resume_resp.json()["status"] == "RUNNING"
        assert resume_resp.json()["run"]["id"] == run_id

        stop_resp = client.post("/api/v1/agent/stop")
        assert stop_resp.status_code == 200
        assert stop_resp.json()["status"] == "STOPPED"

        reset_resp = client.post(
            "/api/v1/agent/reset",
            json={"symbol": "ETHUSDT", "timeframe": "1m", "initial_capital": 5000.0},
        )
        assert reset_resp.status_code == 200
        assert reset_resp.json()["status"] == "RUNNING"
        assert reset_resp.json()["run"]["id"] != run_id
        assert reset_resp.json()["portfolio"]["initial_capital"] == 5000.0


def test_limit_order_cancel_export_and_replay_controls(tmp_path: Path, monkeypatch) -> None:
    """Verify M6 limit order placement/cancel, CSV/JSONL exports, and replay controls."""
    import pandas as pd

    # Write a minimal historical Parquet file so replay mode switching works in tmp_path
    df = pd.DataFrame(
        [
            {
                "open_time_ms": 1730000000000 + i * 300_000,
                "close_time_ms": 1730000299999 + i * 300_000,
                "open": 80_000.0 + i * 25.0,
                "high": 80_200.0 + i * 25.0,
                "low": 79_800.0 + i * 25.0,
                "close": 80_050.0 + i * 25.0,
                "volume": 12.0,
                "quote_volume": 960_000.0,
                "taker_buy_base_vol": 6.0,
            }
            for i in range(40)
        ]
    )
    df.to_parquet(tmp_path / "BTCUSDT_5m.parquet", index=False)

    app = _build_test_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        app.state.runtime.historical_dir = tmp_path

        # 1. Market mode status & replay controls
        mode_resp = client.get("/api/v1/markets/mode?symbol=BTCUSDT")
        assert mode_resp.status_code == 200
        assert mode_resp.json()["mode"] == "replay"
        assert "5m" in mode_resp.json()["available_replay_intervals"]

        ctrl_resp = client.post(
            "/api/v1/markets/replay/control",
            json={"action": "set_speed", "speed_multiplier": 60.0},
        )
        assert ctrl_resp.status_code == 200
        assert ctrl_resp.json()["speed_multiplier"] == 60.0

        pause_resp = client.post(
            "/api/v1/markets/replay/control",
            json={"action": "pause"},
        )
        assert pause_resp.status_code == 200
        assert pause_resp.json()["is_paused"] is True

        # Switch replay interval/preset cleanly
        sw_resp = client.post(
            "/api/v1/markets/mode",
            json={
                "mode": "replay",
                "interval": "5m",
                "speed_multiplier": 30.0,
                "preset": "volatile",
                "focus_symbol": "BTCUSDT",
                "paused": True,
            },
        )
        assert sw_resp.status_code == 200
        assert sw_resp.json()["interval"] == "5m"
        assert sw_resp.json()["speed_multiplier"] == 30.0

        # 2. Limit order resting + cancel
        run_resp = client.post(
            "/api/v1/runs",
            json={"symbol": "BTCUSDT", "timeframe": "5m", "initial_capital": 10000.0},
        )
        assert run_resp.status_code == 201
        run_id = run_resp.json()["run"]["id"]

        lim_resp = client.post(
            f"/api/v1/runs/{run_id}/orders",
            json={
                "side": "BUY",
                "order_type": "LIMIT",
                "limit_price": 50_000.0,
                "notional_usdt": 1_000.0,
            },
        )
        assert lim_resp.status_code == 201
        lim_order = lim_resp.json()
        assert lim_order["status"] == "OPEN"
        assert lim_order["order_type"] == "LIMIT"
        assert lim_order["limit_price"] == 50_000.0

        cancel_resp = client.delete(f"/api/v1/runs/{run_id}/orders/{lim_order['id']}")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "CANCELLED"

        # 3. Execute a market buy & export trades + decisions in CSV and JSONL
        buy_resp = client.post(
            f"/api/v1/runs/{run_id}/orders",
            json={"side": "BUY", "notional_usdt": 1_000.0},
        )
        assert buy_resp.status_code == 201
        assert buy_resp.json()["status"] == "FILLED"

        csv_trades = client.get(f"/api/v1/runs/{run_id}/export?kind=trades&format=csv")
        assert csv_trades.status_code == 200
        assert "text/csv" in csv_trades.headers["content-type"]
        assert f"run_{run_id}_trades.csv" in csv_trades.headers["content-disposition"]
        assert "BTCUSDT" in csv_trades.text

        jsonl_trades = client.get(f"/api/v1/runs/{run_id}/export?kind=trades&format=jsonl")
        assert jsonl_trades.status_code == 200
        assert "application/x-ndjson" in jsonl_trades.headers["content-type"]
        assert '"symbol": "BTCUSDT"' in jsonl_trades.text

        csv_dec = client.get(f"/api/v1/runs/{run_id}/export?kind=decisions&format=csv")
        assert csv_dec.status_code == 200
        assert "action" in csv_dec.text


def test_manual_leveraged_long_short_close_and_feed_isolation(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify leveraged manual orders, /positions/{symbol}/close, and feed-mode/seek isolation."""
    from app.market.base import MarketEvent
    from app.schemas.trading import PositionSide

    app = _build_test_app(tmp_path, monkeypatch)

    with TestClient(app) as client:
        # 1. Create a run (starts in replay feed_mode because test provider is ParquetReplayProvider)
        create_resp = client.post(
            "/api/v1/runs",
            json={
                "symbol": "BTCUSDT",
                "timeframe": "1m",
                "initial_capital": 10000.0,
                "risk_control_enabled": True,
                "risk_profile": "BALANCED",
                "leverage": 25,
            },
        )
        assert create_resp.status_code == 201
        run_id = create_resp.json()["run"]["id"]
        assert create_resp.json()["run"]["leverage"] == 25
        assert create_resp.json()["run"]["feed_mode"] == "replay"

        # 2. Open 25x LONG with TP/SL
        open_long = client.post(
            f"/api/v1/runs/{run_id}/orders",
            json={
                "side": "BUY",
                "position_side": "LONG",
                "leverage": 25,
                "size_pct": 0.20,
                "tp_price_pct": 0.50,
                "sl_price_pct": 0.30,
            },
        )
        assert open_long.status_code == 201
        ord_data = open_long.json()
        assert ord_data["status"] == "FILLED"
        assert ord_data["leverage"] == 25
        assert ord_data["position_side"] == "LONG"

        detail = client.get(f"/api/v1/runs/{run_id}").json()
        pos = detail["portfolio"]["positions"][0]
        assert pos["side"] == "LONG"
        assert pos["leverage"] == 25
        assert pos["liquidation_price"] > 0
        assert pos["take_profit_price"] > pos["avg_entry_price"]
        assert pos["stop_loss_price"] < pos["avg_entry_price"]

        # 3. Close via dedicated POST /runs/{run_id}/positions/{symbol}/close
        close_resp = client.post(
            f"/api/v1/runs/{run_id}/positions/BTCUSDT/close",
            json={"size_pct": 1.0},
        )
        assert close_resp.status_code == 200
        assert close_resp.json()["status"] == "FILLED"
        assert close_resp.json()["reduce_only"] is True
        after_close = client.get(f"/api/v1/runs/{run_id}").json()
        assert after_close["portfolio"]["positions"] == []

        # 4. Open 50x SHORT and verify feed_mode isolation (Review Focus #3)
        open_short = client.post(
            f"/api/v1/runs/{run_id}/orders",
            json={
                "side": "SELL",
                "position_side": "SHORT",
                "leverage": 50,
                "size_pct": 0.15,
            },
        )
        assert open_short.status_code == 201
        assert open_short.json()["position_side"] == "SHORT"
        assert open_short.json()["leverage"] == 50

        sim = app.state.runtime.simulators[run_id]
        # Pretend this run originated in "live" mode while provider is "replay":
        # an extreme replay price spike must NOT liquidate a live-mode simulator
        sim.feed_mode = "live"
        cb = app.state.runtime._market_event_callback
        assert cb is not None
        import asyncio

        asyncio.run(
            cb(
                MarketEvent(
                    event_type="market.ticker",
                    symbol="BTCUSDT",
                    ts_ms=1730000999000,
                    data={"price": 150_000.0, "bid": 150_000.0, "ask": 150_000.0},
                )
            )
        )
        assert sim.get_position("BTCUSDT").side == PositionSide.SHORT

        # Switch sim back to "replay" and mark skip_triggers_for_ts (as replay seek does):
        # the first synthetic jump bar must NOT liquidate
        sim.feed_mode = "replay"
        app.state.runtime.skip_triggers_for_ts[run_id] = None
        asyncio.run(
            cb(
                MarketEvent(
                    event_type="market.ticker",
                    symbol="BTCUSDT",
                    ts_ms=1730001000000,
                    data={"price": 150_000.0, "bid": 150_000.0, "ask": 150_000.0},
                )
            )
        )
        assert sim.get_position("BTCUSDT").side == PositionSide.SHORT
        assert app.state.runtime.skip_triggers_for_ts.get(run_id) == 1730001000000


def test_stopped_run_not_ticked_and_seek_skips_full_bar_and_live_ignores_kline_wicks(
    tmp_path: Path, monkeypatch
) -> None:
    """Critical #1, #2, #3 + Important #5: Stopped runs stay frozen, seek skips ticker+kline, live ignores kline wicks."""
    import asyncio

    from app.market.base import MarketEvent
    from app.schemas.trading import PositionSide

    app = _build_test_app(tmp_path, monkeypatch)

    with TestClient(app) as client:
        # 1. Start run, open 50x SHORT, then STOP the run
        start_resp = client.post(
            "/api/v1/agent/start",
            json={
                "symbol": "BTCUSDT",
                "timeframe": "1m",
                "risk_control_enabled": True,
                "risk_profile": "HIGH_RISK",
                "leverage": 50,
                "tp_price_pct": 0.4,
                "sl_price_pct": 0.2,
            },
        )
        assert start_resp.status_code == 200
        run_id = start_resp.json()["run"]["id"]

        # Important #5: PATCH explicit null clears custom tp_price_pct back to None
        clr_resp = client.patch("/api/v1/agent/config", json={"tp_price_pct": None})
        assert clr_resp.status_code == 200
        assert clr_resp.json()["run"]["tp_price_pct"] is None

        open_resp = client.post(
            f"/api/v1/runs/{run_id}/orders",
            json={"side": "SELL", "position_side": "SHORT", "leverage": 50, "size_pct": 0.15},
        )
        assert open_resp.status_code == 201

        # Critical #2: Replay seek must skip BOTH market.ticker AND market.kline for the seeked bar ts
        app.state.runtime.skip_triggers_for_ts[run_id] = None
        cb = app.state.runtime._market_event_callback
        assert cb is not None
        sim = app.state.runtime.simulators[run_id]
        asyncio.run(
            cb(
                MarketEvent(
                    event_type="market.ticker",
                    symbol="BTCUSDT",
                    ts_ms=1730005000000,
                    data={"price": 150_000.0, "bid": 150_000.0, "ask": 150_000.0},
                )
            )
        )
        asyncio.run(
            cb(
                MarketEvent(
                    event_type="market.kline",
                    symbol="BTCUSDT",
                    ts_ms=1730005000000,
                    data={"open": 140_000.0, "high": 160_000.0, "low": 135_000.0, "close": 150_000.0},
                )
            )
        )
        assert sim.get_position("BTCUSDT").side == PositionSide.SHORT

        # Critical #1: Stop run -> get_agent_status / get_run_detail must NOT re-enable ticking
        stop_resp = client.post("/api/v1/agent/stop")
        assert stop_resp.status_code == 200
        assert run_id not in app.state.runtime.simulators
        _ = client.get(f"/api/v1/runs/{run_id}")
        assert run_id not in app.state.runtime.simulators

        # Critical #3: In live mode, an in-progress kline high wick must NOT liquidate a SHORT when close is safe
        create_live = client.post(
            "/api/v1/runs",
            json={"symbol": "BTCUSDT", "timeframe": "1m", "leverage": 50},
        )
        assert create_live.status_code == 201
        live_id = create_live.json()["run"]["id"]
        o2 = client.post(
            f"/api/v1/runs/{live_id}/orders",
            json={"side": "SELL", "position_side": "SHORT", "leverage": 50, "size_pct": 0.15},
        )
        assert o2.status_code == 201
        live_sim = app.state.runtime.simulators[live_id]
        entry_px = live_sim.get_position("BTCUSDT").avg_entry_price
        # Force runtime.market_mode property to look like "live" by setting feed_mode and monkeypatching
        live_sim.feed_mode = "live"
        monkeypatch.setattr(type(app.state.runtime), "market_mode", property(lambda _self: "live"))
        asyncio.run(
            cb(
                MarketEvent(
                    event_type="market.kline",
                    symbol="BTCUSDT",
                    ts_ms=1730006000000,
                    data={
                        "open": entry_px,
                        "high": entry_px * 1.10,  # historical wick before entry
                        "low": entry_px * 0.999,
                        "close": entry_px,  # current price is safe
                    },
                )
            )
        )
        assert live_sim.get_position("BTCUSDT").side == PositionSide.SHORT
