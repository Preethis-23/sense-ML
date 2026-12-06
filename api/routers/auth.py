"""
API Router for authentication (register, login, user info).
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.dependencies import get_db, get_current_user
from api.schemas.auth import RegisterRequest, LoginRequest, TokenResponse, UserResponse
from db.models import User
from db.repositories.user_repo import UserRepository
from services.auth_service import AuthService
from api.exceptions import DuplicateEmailError, AuthenticationError

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def register(
    payload: RegisterRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Register a new user.
    """
    user_repo = UserRepository(db)
    existing_user = await user_repo.get_by_email(payload.email)
    if existing_user:
        raise DuplicateEmailError(payload.email)

    hashed_pw = AuthService.hash_password(payload.password)
    user = await user_repo.create(
        email=payload.email,
        hashed_password=hashed_pw,
        full_name=payload.full_name
    )
    return user


@router.post("/login", response_model=TokenResponse)
async def login(
    payload: LoginRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Authenticate a user and return a JWT access token.
    """
    user_repo = UserRepository(db)
    user = await user_repo.get_by_email(payload.email)
    if not user:
        raise AuthenticationError("Invalid email or password")

    if not AuthService.verify_password(payload.password, user.hashed_password):
        raise AuthenticationError("Invalid email or password")

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User account is inactive"
        )

    token = AuthService.create_access_token(user_id=user.id, email=user.email)
    return TokenResponse(
        access_token=token,
        user_id=user.id,
        email=user.email
    )


@router.get("/me", response_model=UserResponse)
async def get_me(current_user: User = Depends(get_current_user)):
    """
    Get current logged-in user details.
    """
    return current_user
