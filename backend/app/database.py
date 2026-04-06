"""Async SQLAlchemy and TimescaleDB setup."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import settings


logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Base class for declarative SQLAlchemy models."""


def _resolve_database_url() -> str:
    database_url = os.getenv("DATABASE_URL") or settings.async_database_url
    if not database_url:
        raise RuntimeError("DATABASE_URL is not configured.")

    url = make_url(database_url)
    if "+asyncpg" not in url.drivername:
        raise RuntimeError(
            "DATABASE_URL must use the asyncpg SQLAlchemy driver, for example "
            "'postgresql+asyncpg://user:pass@host:5432/dbname'."
        )
    return database_url


DATABASE_URL = _resolve_database_url()

async_engine: AsyncEngine = create_async_engine(
    DATABASE_URL,
    echo=False,
    pool_pre_ping=True,
    future=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session for FastAPI dependencies."""

    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def init_db() -> None:
    """Create tables and initialize TimescaleDB features."""

    try:
        from app import models  # noqa: F401

        async with async_engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS timescaledb"))
            await conn.run_sync(Base.metadata.create_all)
            await conn.execute(
                text(
                    "SELECT create_hypertable("
                    "'vitals_timeseries', 'timestamp', if_not_exists => TRUE)"
                )
            )
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_vitals_timeseries_user_timestamp "
                    "ON vitals_timeseries (user_id, timestamp DESC)"
                )
            )
    except SQLAlchemyError as exc:
        logger.exception("Failed to initialize database schema.")
        raise RuntimeError("Database initialization failed.") from exc
