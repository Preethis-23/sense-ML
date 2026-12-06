"""
FastAPI dependencies for SenseML.
Provides DB sessions and current-user extraction via dependency injection.
"""

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession

from db.database import get_async_session
from db.models import User
from db.repositories.user_repo import UserRepository
from services.auth_service import AuthService


security_scheme = HTTPBearer()
optional_security_scheme = HTTPBearer(auto_error=False)


async def get_db(session: AsyncSession = Depends(get_async_session)):
    """Yields an async database session."""
    yield session


async def get_workspace_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(optional_security_scheme),
    session: AsyncSession = Depends(get_db),
) -> User:
    """
    Returns the authenticated user if a Bearer token is supplied,
    or falls back to a default anonymous workspace user so the UI works without login.
    """
    if credentials is not None:
        return await get_current_user(credentials=credentials, session=session)

    repo = UserRepository(session)
    workspace_email = "workspace@senseml.local"
    user = await repo.get_by_email(workspace_email)
    if user is None:
        user = await repo.create(
            email=workspace_email,
            hashed_password=AuthService.hash_password("workspace-local-user"),
            full_name="SenseML Workspace",
        )
        await session.commit()
    return user


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security_scheme),
    session: AsyncSession = Depends(get_db),
) -> User:
    """
    Extracts and validates the JWT bearer token.
    Returns the authenticated User or raises 401.
    """
    token = credentials.credentials
    payload = AuthService.decode_token(token)

    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload",
        )

    repo = UserRepository(session)
    user = await repo.get_by_id(user_id)

    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive",
        )

    return user
