"""
Pytest configuration and global async fixtures for SenseML.
Uses an in-memory SQLite database to run backend tests quickly and cleanly.
"""

import os
import pytest
import pytest_asyncio
import pandas as pd
from typing import AsyncGenerator, Generator
from fastapi.testclient import TestClient
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

from api.main import app
from api.dependencies import get_db
from db.database import Base
from services.auth_service import AuthService

# Use an in-memory SQLite database for testing
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"

test_engine = create_async_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False}
)

test_async_session_factory = async_sessionmaker(
    test_engine,
    class_=AsyncSession,
    expire_on_commit=False
)


@pytest_asyncio.fixture(scope="function")
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Creates database tables, yields a session, rolls back, and drops tables.
    """
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with test_async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture(scope="function")
async def client(db_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    """
    Overrides FastAPI get_db dependency and returns an async HTTP test client.
    """
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    from db.database import get_async_session
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_async_session] = override_get_db
    
    # Use ASGITransport for newer httpx versions
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac
        
    app.dependency_overrides.clear()


@pytest.fixture
def mock_csv_data() -> bytes:
    """
    Returns bytes of a small mock CSV file for testing.
    """
    df = pd.DataFrame({
        "CustomerID": [f"C{i:04d}" for i in range(10)],
        "Age": [25, 30, 35, 40, 22, 28, 45, 50, 31, 37],
        "Salary": [50000, 60000, 75000, 90000, 45000, 52000, 110000, 125000, 68000, 79000],
        "City": ["NYC", "LA", "Chicago", "NYC", "LA", "Chicago", "NYC", "LA", "Chicago", "NYC"],
        "Gender": ["M", "F", "M", "F", "M", "F", "M", "F", "M", "F"],
        "Churn": [0, 1, 0, 0, 1, 0, 1, 1, 0, 0]
    })
    return df.to_csv(index=False).encode("utf-8")


@pytest_asyncio.fixture(scope="function")
async def test_user(db_session: AsyncSession) -> dict:
    """
    Creates and returns a test user with login details and authorization headers.
    """
    from db.repositories.user_repo import UserRepository
    user_repo = UserRepository(db_session)
    
    email = "test@senseml.com"
    password = "secretpassword"
    hashed_pw = AuthService.hash_password(password)
    user = await user_repo.create(email=email, hashed_password=hashed_pw, full_name="Test User")
    await db_session.commit()

    token = AuthService.create_access_token(user_id=user.id, email=user.email)
    
    return {
        "user_id": user.id,
        "email": email,
        "password": password,
        "headers": {"Authorization": f"Bearer {token}"}
    }
