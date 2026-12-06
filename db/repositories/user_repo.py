"""
User repository — data access operations for the users table.
"""

from typing import Optional
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import User


class UserRepository:
    """CRUD operations for User entities."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, email: str, hashed_password: str, full_name: Optional[str] = None) -> User:
        """Creates a new user and returns it."""
        user = User(email=email, hashed_password=hashed_password, full_name=full_name)
        self.session.add(user)
        await self.session.flush()
        return user

    async def get_by_id(self, user_id: str) -> Optional[User]:
        """Fetches a user by primary key."""
        result = await self.session.execute(select(User).where(User.id == user_id))
        return result.scalar_one_or_none()

    async def get_by_email(self, email: str) -> Optional[User]:
        """Fetches a user by email address."""
        result = await self.session.execute(select(User).where(User.email == email))
        return result.scalar_one_or_none()

    async def update(self, user: User, **kwargs) -> User:
        """Updates user fields."""
        for key, value in kwargs.items():
            if hasattr(user, key):
                setattr(user, key, value)
        await self.session.flush()
        return user

    async def delete(self, user: User) -> None:
        """Deletes a user (cascades to datasets)."""
        await self.session.delete(user)
        await self.session.flush()
