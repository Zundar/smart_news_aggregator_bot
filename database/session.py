"""
Async SQLAlchemy session management.

Provides:
    - Async engine with connection pooling
    - Session factory for dependency injection
    - Context manager for session lifecycle
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from core.config import config
from core.logger import logger


def create_engine() -> AsyncEngine:
    """
    Create async SQLAlchemy engine.

    Returns:
        Configured AsyncEngine instance
    """
    return create_async_engine(
        config.database.url,
        echo=False,  # Set to True for SQL debugging
        pool_pre_ping=True,  # Verify connections before use
        # SQLite-specific: enable WAL mode for better concurrency
        connect_args={"check_same_thread": False} if "sqlite" in config.database.url else {},
    )


# Global engine instance
engine = create_engine()

# Session factory
async_session_factory = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Async context manager for database sessions.

    Usage:
        async with get_session() as session:
            result = await session.execute(query)

    Yields:
        AsyncSession: Database session

    Raises:
        Exception: Re-raises any exception after rollback
    """
    session = async_session_factory()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


async def init_db() -> None:
    """
    Initialize database connection.

    Note: This does NOT create tables. Use Alembic migrations instead.
    This function only verifies the connection is working.
    """
    try:
        async with engine.begin() as conn:
            # Simple connection test
            await conn.execute(text("SELECT 1"))
        logger.info("Database connection verified")
    except Exception as e:
        logger.error("Database connection failed", error=str(e))
        raise


async def dispose_engine() -> None:
    """
    Dispose of the engine and close all connections.

    Call this during graceful shutdown.
    """
    await engine.dispose()
    logger.info("Database engine disposed")


__all__ = [
    "engine",
    "async_session_factory",
    "get_session",
    "init_db",
    "dispose_engine",
]
