"""Database initialization, WAL mode, and ORM schema smoke tests."""

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import inspect, select, text

from app.db.database import create_engine_and_sessionmaker, init_db
from app.db.models import Decision, EquitySnapshot, ModelVersion, Order, Position, Run, Trade
from app.main import create_app
from app.market.replay import ParquetReplayProvider

EXPECTED_TABLES = {
    "model_versions",
    "runs",
    "orders",
    "decisions",
    "trades",
    "positions",
    "equity_snapshots",
}


async def test_sqlite_wal_and_tables(tmp_path: Path) -> None:
    """Verify SQLite uses WAL mode, creates all 7 ORM tables, and seeds base model."""
    db_path = tmp_path / "test_trading.db"
    engine, session_factory = create_engine_and_sessionmaker(
        f"sqlite+aiosqlite:///{db_path.as_posix()}"
    )

    try:
        await init_db(target_engine=engine, session_factory=session_factory)

        async with engine.connect() as conn:
            journal_mode = (await conn.execute(text("PRAGMA journal_mode;"))).scalar_one()
            foreign_keys = (await conn.execute(text("PRAGMA foreign_keys;"))).scalar_one()
            table_names = await conn.run_sync(
                lambda sync_conn: set(inspect(sync_conn).get_table_names())
            )

        assert journal_mode.lower() == "wal"
        assert foreign_keys == 1
        assert EXPECTED_TABLES.issubset(table_names)

        async with session_factory() as session:
            base_model = await session.scalar(
                select(ModelVersion).where(ModelVersion.name == "qwen3-0.6b-base")
            )
            assert base_model is not None
            assert base_model.base_model == "Qwen/Qwen3-0.6B"
            assert base_model.is_active is True

            run = Run(
                symbol="BTCUSDT",
                timeframe="5m",
                model_version_id=base_model.id,
                thinking_enabled=False,
                initial_capital=10_000.0,
                status="RUNNING",
            )
            session.add(run)
            await session.flush()

            order = Order(
                run_id=run.id,
                symbol="BTCUSDT",
                side="BUY",
                order_type="MARKET",
                status="FILLED",
                requested_qty=0.01,
                filled_qty=0.01,
                avg_fill_price=80_000.0,
                fee_usdt=0.8,
            )
            session.add(order)
            await session.flush()

            decision = Decision(
                run_id=run.id,
                symbol="BTCUSDT",
                state_json='{"price": 80000}',
                prompt_text="State prompt",
                raw_output='{"action": "BUY", "size_pct": 0.1, "confidence": 0.8, "reason": "Test"}',
                action="BUY",
                size_pct=0.1,
                confidence=0.8,
                valid_json=True,
                latency_ms=42.0,
                executed_order_id=order.id,
            )
            trade = Trade(
                run_id=run.id,
                order_id=order.id,
                symbol="BTCUSDT",
                side="BUY",
                qty=0.01,
                price=80_000.0,
                fee_usdt=0.8,
                realized_pnl=0.0,
            )
            position = Position(
                run_id=run.id,
                symbol="BTCUSDT",
                qty=0.01,
                avg_entry_price=80_000.0,
            )
            snapshot = EquitySnapshot(
                run_id=run.id,
                cash_usdt=9_199.2,
                holdings_value=800.0,
                unrealized_pnl=0.0,
                realized_pnl=0.0,
                total_equity=9_999.2,
                benchmark_equity=10_000.0,
            )
            session.add_all([decision, trade, position, snapshot])
            await session.commit()

            fetched_run = await session.get(Run, run.id)
            assert fetched_run is not None
            assert fetched_run.symbol == "BTCUSDT"
    finally:
        await engine.dispose()


def test_health_endpoint(tmp_path: Path, monkeypatch) -> None:
    """Verify FastAPI app starts cleanly offline and exposes /health."""
    from app import config, main
    from app.db import database

    db_path = tmp_path / "app_health.db"
    test_engine, test_sessions = create_engine_and_sessionmaker(
        f"sqlite+aiosqlite:///{db_path.as_posix()}"
    )
    monkeypatch.setattr(
        config.settings, "database_url", f"sqlite+aiosqlite:///{db_path.as_posix()}"
    )
    monkeypatch.setattr(database, "engine", test_engine)
    monkeypatch.setattr(database, "async_session_factory", test_sessions)
    monkeypatch.setattr(main, "init_db", lambda: init_db(test_engine, test_sessions))

    replay = ParquetReplayProvider(historical_dir=tmp_path, symbols=["BTCUSDT"])
    test_app = create_app(market_provider=replay, start_market_stream=False)

    with TestClient(test_app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

        resp_v1 = client.get("/api/v1/health")
        assert resp_v1.status_code == 200
        assert resp_v1.json() == {"status": "ok"}


async def test_init_db_migrates_legacy_spot_schema_without_losing_rows(tmp_path: Path) -> None:
    """Verify init_db safely upgrades a pre-existing v1 spot SQLite DB via ALTER TABLE."""
    import sqlite3

    db_file = tmp_path / "legacy_spot.db"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE model_versions (
            id INTEGER PRIMARY KEY, name TEXT UNIQUE, base_model TEXT,
            adapter_path TEXT, training_type TEXT, metrics_json TEXT,
            is_active BOOLEAN, created_at DATETIME
        );
        CREATE TABLE runs (
            id INTEGER PRIMARY KEY, symbol TEXT, timeframe TEXT,
            model_version_id INTEGER, thinking_enabled BOOLEAN,
            initial_capital FLOAT, status TEXT, started_at DATETIME, ended_at DATETIME
        );
        CREATE TABLE positions (
            run_id INTEGER, symbol TEXT, qty FLOAT, avg_entry_price FLOAT,
            updated_at DATETIME, PRIMARY KEY (run_id, symbol)
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY, run_id INTEGER, symbol TEXT, side TEXT,
            order_type TEXT, status TEXT, requested_qty FLOAT, filled_qty FLOAT,
            limit_price FLOAT, avg_fill_price FLOAT, fee_usdt FLOAT,
            reject_reason TEXT, created_at DATETIME, filled_at DATETIME
        );
        CREATE TABLE trades (
            id INTEGER PRIMARY KEY, run_id INTEGER, order_id INTEGER, symbol TEXT,
            side TEXT, qty FLOAT, price FLOAT, fee_usdt FLOAT, realized_pnl FLOAT,
            executed_at DATETIME
        );
        CREATE TABLE decisions (
            id INTEGER PRIMARY KEY, run_id INTEGER, symbol TEXT, timestamp DATETIME,
            state_json TEXT, prompt_text TEXT, thinking_text TEXT, raw_output TEXT,
            action TEXT, size_pct FLOAT, confidence FLOAT, valid_json BOOLEAN,
            latency_ms FLOAT, executed_order_id INTEGER
        );
        INSERT INTO runs (id, symbol, timeframe, thinking_enabled, initial_capital, status, started_at)
        VALUES (1, 'BTCUSDT', '1m', 0, 10000.0, 'STOPPED', '2026-01-01 00:00:00');
        INSERT INTO positions (run_id, symbol, qty, avg_entry_price, updated_at)
        VALUES (1, 'BTCUSDT', 0.1, 60000.0, '2026-01-01 00:00:00');
        """
    )
    conn.commit()
    conn.close()

    eng, sf = create_engine_and_sessionmaker(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    try:
        # Run init_db twice to verify idempotency
        await init_db(target_engine=eng, session_factory=sf, sync_adapters=False)
        await init_db(target_engine=eng, session_factory=sf, sync_adapters=False)

        async with sf() as session:
            run = await session.get(Run, 1)
            pos = await session.get(Position, (1, "BTCUSDT"))
            assert run is not None
            assert run.feed_mode == "live"
            assert run.risk_control_enabled is True
            assert run.risk_profile == "BALANCED"
            assert run.leverage == 25
            assert pos is not None
            assert pos.side == "LONG"
            assert pos.leverage == 1
            assert pos.margin_used == 0.0
    finally:
        await eng.dispose()


def test_risk_profile_presets_respect_liquidation_safety() -> None:
    """Verify all 5 risk slider tiers exist and stop-loss always triggers before liquidation."""
    from app.schemas.trading import RISK_PROFILES, RiskProfile, get_risk_preset

    mmr = 0.004
    assert get_risk_preset(RiskProfile.SAFE).leverage == 5
    assert get_risk_preset(RiskProfile.MODERATE).leverage == 15
    assert get_risk_preset(RiskProfile.BALANCED).leverage == 25
    assert get_risk_preset(RiskProfile.HIGH_RISK).leverage == 50
    assert get_risk_preset(RiskProfile.EXTREME).leverage == 100
    for preset in RISK_PROFILES.values():
        liq_dist_pct = ((1.0 / preset.leverage) - mmr) * 100.0
        assert preset.sl_price_pct < liq_dist_pct
        assert 0.0 < preset.max_margin_pct <= preset.max_total_margin_pct <= 1.0
