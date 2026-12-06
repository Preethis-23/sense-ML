"""
Tests for authentication routers (register, login, me).
"""

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_register_user(client: AsyncClient):
    """
    Test user registration.
    """
    payload = {
        "email": "newuser@senseml.com",
        "password": "strongpassword123",
        "full_name": "New SenseML User"
    }
    response = await client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 201
    
    data = response.json()
    assert "id" in data
    assert data["email"] == payload["email"]
    assert data["full_name"] == payload["full_name"]
    assert "hashed_password" not in data


@pytest.mark.asyncio
async def test_register_duplicate_email(client: AsyncClient, test_user: dict):
    """
    Test registration with an email that is already registered.
    """
    payload = {
        "email": test_user["email"],
        "password": "anotherpassword",
        "full_name": "Duplicate User"
    }
    response = await client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 409
    assert response.json()["error"] == "DuplicateEmailError"


@pytest.mark.asyncio
async def test_login_success(client: AsyncClient, test_user: dict):
    """
    Test login with valid credentials.
    """
    payload = {
        "email": test_user["email"],
        "password": test_user["password"]
    }
    response = await client.post("/api/v1/auth/login", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "access_token" in data
    assert data["user_id"] == test_user["user_id"]
    assert data["email"] == test_user["email"]


@pytest.mark.asyncio
async def test_login_invalid_password(client: AsyncClient, test_user: dict):
    """
    Test login with invalid password.
    """
    payload = {
        "email": test_user["email"],
        "password": "wrongpassword"
    }
    response = await client.post("/api/v1/auth/login", json=payload)
    assert response.status_code == 401
    assert response.json()["error"] == "AuthenticationError"


@pytest.mark.asyncio
async def test_get_me_authorized(client: AsyncClient, test_user: dict):
    """
    Test GET /auth/me with valid bearer token.
    """
    response = await client.get("/api/v1/auth/me", headers=test_user["headers"])
    assert response.status_code == 200
    
    data = response.json()
    assert data["email"] == test_user["email"]
    assert data["id"] == test_user["user_id"]


@pytest.mark.asyncio
async def test_get_me_unauthorized(client: AsyncClient):
    """
    Test GET /auth/me without authorization headers.
    """
    response = await client.get("/api/v1/auth/me")
    assert response.status_code == 401
