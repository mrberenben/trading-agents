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
