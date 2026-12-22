"""Async SQLite (WAL mode) engine, session management, and initialization."""

from collections.abc import AsyncGenerator
from pathlib import Path

from sqlalchemy import event, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def _configure_sqlite_connection(dbapi_conn, _connection_record) -> None:
    """Apply SQLite WAL and reliability PRAGMAs on every new connection."""
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA synchronous=NORMAL;")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.execute("PRAGMA busy_timeout=5000;")
    cursor.close()


def create_engine_and_sessionmaker(
    database_url: str,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Build an async SQLAlchemy engine and session factory with SQLite WAL hooks."""
    url = make_url(database_url)
    if url.get_backend_name() == "sqlite" and url.database and url.database != ":memory:":
        Path(url.database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)

    async_engine = create_async_engine(
        database_url,
        echo=settings.debug,
        future=True,
    )

    if url.get_backend_name() == "sqlite":
        event.listen(async_engine.sync_engine, "connect", _configure_sqlite_connection)

    session_factory = async_sessionmaker(
        bind=async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    return async_engine, session_factory


engine, async_session_factory = create_engine_and_sessionmaker(settings.database_url)


_SQLITE_MIGRATIONS: dict[str, list[tuple[str, str]]] = {
    "runs": [
        ("feed_mode", "VARCHAR(16) NOT NULL DEFAULT 'live'"),
        ("risk_control_enabled", "BOOLEAN NOT NULL DEFAULT 1"),
        ("risk_profile", "VARCHAR(32) NOT NULL DEFAULT 'BALANCED'"),
        ("leverage", "INTEGER NOT NULL DEFAULT 25"),
        ("tp_price_pct", "FLOAT"),
        ("sl_price_pct", "FLOAT"),
    ],
    "positions": [
        ("side", "VARCHAR(16) NOT NULL DEFAULT 'LONG'"),
        ("leverage", "INTEGER NOT NULL DEFAULT 1"),
        ("margin_used", "FLOAT NOT NULL DEFAULT 0.0"),
        ("liquidation_price", "FLOAT"),
        ("take_profit_price", "FLOAT"),
        ("stop_loss_price", "FLOAT"),
    ],
    "orders": [
        ("position_side", "VARCHAR(16)"),
        ("leverage", "INTEGER NOT NULL DEFAULT 1"),
        ("reduce_only", "BOOLEAN NOT NULL DEFAULT 0"),
        ("take_profit_price", "FLOAT"),
        ("stop_loss_price", "FLOAT"),
    ],
    "trades": [
        ("position_side", "VARCHAR(16)"),
        ("leverage", "INTEGER NOT NULL DEFAULT 1"),
        ("margin_released", "FLOAT NOT NULL DEFAULT 0.0"),
    ],
    "decisions": [
        ("leverage", "INTEGER"),
        ("tp_pct", "FLOAT"),
        ("sl_pct", "FLOAT"),
    ],
}


def _migrate_sqlite_schema(sync_conn) -> None:
    """Idempotently add leveraged perpetual columns to pre-existing SQLite tables."""
    if sync_conn.dialect.name != "sqlite":
        return
    for table_name, columns in _SQLITE_MIGRATIONS.items():
        rows = sync_conn.execute(text(f"PRAGMA table_info({table_name})")).fetchall()
        if not rows:
            continue
        existing_cols = {str(row[1]) for row in rows}
        for col_name, col_def in columns:
            if col_name not in existing_cols:
                sync_conn.execute(
                    text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}")
                )


async def init_db(
    target_engine: AsyncEngine | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    sync_adapters: bool | None = None,
) -> None:
    """Create all ORM tables, seed default base model, and sync discovered LoRA adapters."""
    import json

    from ml.models.registry import discover_adapters

    from app.db.models import ModelVersion

    db_engine = target_engine or engine
    db_sessions = session_factory or async_session_factory
    should_sync = (target_engine is None) if sync_adapters is None else sync_adapters

    async with db_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_migrate_sqlite_schema)

    async with db_sessions() as session:
        existing = await session.scalar(
            select(ModelVersion).where(ModelVersion.name == "qwen3-0.6b-base")
        )
        if existing is None:
            session.add(
                ModelVersion(
                    name="qwen3-0.6b-base",
                    base_model=settings.default_base_model,
                    adapter_path=None,
                    training_type="base",
                    metrics_json=None,
                    is_active=True,
                )
            )
            await session.commit()

        if should_sync:
            adapters_dir = settings.artifacts_dir / "adapters"
            eval_dir = settings.artifacts_dir / "eval_reports"
            discovered = discover_adapters(adapters_dir)
            changed = False
            for item in discovered:
                name = str(item["name"])
                adapter_path = Path(item["adapter_path"])
                meta_path = adapter_path / "train_meta.json"
                base_model = settings.default_base_model
                training_type = "sft"
                if meta_path.exists():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        base_model = str(meta.get("base_model") or base_model)
                        training_type = str(meta.get("training_type") or training_type)
                    except (OSError, ValueError):
                        pass

                report_path = eval_dir / f"{name}.json"
                metrics_json: str | None = None
                if report_path.exists():
                    try:
                        metrics_json = report_path.read_text(encoding="utf-8")
                    except OSError:
                        metrics_json = None

                row = await session.scalar(
                    select(ModelVersion).where(ModelVersion.name == name)
                )
                resolved_path = str(adapter_path.resolve())
                if row is None:
                    session.add(
                        ModelVersion(
                            name=name,
                            base_model=base_model,
                            adapter_path=resolved_path,
                            training_type=training_type,
                            metrics_json=metrics_json,
                            is_active=False,
                        )
                    )
                    changed = True
                else:
                    if row.adapter_path != resolved_path:
                        row.adapter_path = resolved_path
                        changed = True
                    if metrics_json is not None and row.metrics_json != metrics_json:
                        row.metrics_json = metrics_json
                        changed = True
            if changed:
                await session.commit()


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session for FastAPI dependency injection."""
    async with async_session_factory() as session:
        yield session
