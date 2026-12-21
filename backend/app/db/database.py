"""Async SQLite (WAL mode) engine, session management, and initialization."""

from collections.abc import AsyncGenerator
from pathlib import Path

from sqlalchemy import event, select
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


async def init_db(
    target_engine: AsyncEngine | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> None:
    """Create all ORM tables and seed the default base model version if missing."""
    from app.db.models import ModelVersion

    db_engine = target_engine or engine
    db_sessions = session_factory or async_session_factory

    async with db_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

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


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session for FastAPI dependency injection."""
    async with async_session_factory() as session:
        yield session
