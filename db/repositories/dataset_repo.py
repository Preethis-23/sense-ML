"""
Dataset repository — data access operations for the datasets table.
"""

from typing import List, Optional
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import Dataset


class DatasetRepository:
    """CRUD operations for Dataset entities."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, user_id: str, filename: str, file_path: str,
                     file_size_bytes: int) -> Dataset:
        """Creates a new dataset record."""
        dataset = Dataset(
            user_id=user_id,
            filename=filename,
            file_path=file_path,
            file_size_bytes=file_size_bytes,
        )
        self.session.add(dataset)
        await self.session.flush()
        return dataset

    async def get_by_id(self, dataset_id: str) -> Optional[Dataset]:
        """Fetches a dataset by primary key."""
        result = await self.session.execute(
            select(Dataset).where(Dataset.id == dataset_id)
        )
        return result.scalar_one_or_none()

    async def list_by_user(self, user_id: str, limit: int = 50, offset: int = 0) -> List[Dataset]:
        """Lists datasets for a user, ordered by creation date descending."""
        result = await self.session.execute(
            select(Dataset)
            .where(Dataset.user_id == user_id)
            .order_by(Dataset.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())

    async def update(self, dataset: Dataset, **kwargs) -> Dataset:
        """Updates dataset fields."""
        for key, value in kwargs.items():
            if hasattr(dataset, key):
                setattr(dataset, key, value)
        await self.session.flush()
        return dataset

    async def delete(self, dataset: Dataset) -> None:
        """Deletes a dataset (cascades to training jobs)."""
        await self.session.delete(dataset)
        await self.session.flush()
