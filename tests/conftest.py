import asyncio
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from database.models import Base

# Use in-memory SQLite for tests
TEST_DB_URL = "sqlite+aiosqlite:///:memory:"


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create an instance of the default event loop for each test case."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
async def test_engine() -> AsyncGenerator[AsyncEngine, None]:
    engine = create_async_engine(TEST_DB_URL, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
async def db_session(test_engine: AsyncEngine) -> AsyncGenerator[AsyncSession, None]:
    """
    Creates a new database session for a test.
    Patches 'database.session.get_session' to yield this session.
    Rolls back transaction after test.
    """
    connection = await test_engine.connect()
    transaction = await connection.begin()

    session_factory = async_sessionmaker(
        bind=connection, class_=AsyncSession, expire_on_commit=False
    )
    session = session_factory()

    # Define a mock context manager that yields our session
    @asynccontextmanager
    async def mock_get_session() -> AsyncGenerator[AsyncSession, None]:
        yield session
        # We do NOT commit here in tests usually, we rollback at end of fixture.
        # But code might call commit(). In standard SQLAlchemy test patterns,
        # legitimate commits by code under test happen on the nested transaction (savepoint) or
        # if using 'begin_nested', but since we are mocking the dependency,
        # the code will call session.commit() on THIS session.
        # To avoid persistence between tests, we rollback the OUTER connection transaction.

    # Patch the get_session in the modules used by services and handlers
    # We must patch where it is IMPORTED
    p1 = patch("services.ingestion.get_session", side_effect=mock_get_session)
    p2 = patch("services.post_delivery.get_session", side_effect=mock_get_session)
    p3 = patch("services.users.get_session", side_effect=mock_get_session)
    p4 = patch("database.session.get_session", side_effect=mock_get_session)

    with p1, p2, p3, p4:
        yield session

    await session.close()
    await transaction.rollback()
    await connection.close()
