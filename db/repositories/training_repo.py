"""
Training repository — data access operations for training_jobs and trained_models tables.
"""

from typing import List, Optional
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from db.models import TrainingJob, TrainedModel


class TrainingRepository:
    """CRUD operations for TrainingJob and TrainedModel entities."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # ── Training Jobs ─────────────────────────────────────────

    async def create_job(self, dataset_id: str, task_type: str) -> TrainingJob:
        """Creates a new training job in 'pending' status."""
        job = TrainingJob(dataset_id=dataset_id, task_type=task_type, status="pending")
        self.session.add(job)
        await self.session.flush()
        return job

    async def get_job_by_id(self, job_id: str) -> Optional[TrainingJob]:
        """Fetches a training job with its trained models."""
        result = await self.session.execute(
            select(TrainingJob)
            .options(selectinload(TrainingJob.trained_models))
            .where(TrainingJob.id == job_id)
        )
        return result.scalar_one_or_none()

    async def list_jobs_by_dataset(self, dataset_id: str) -> List[TrainingJob]:
        """Lists training jobs for a dataset."""
        result = await self.session.execute(
            select(TrainingJob)
            .where(TrainingJob.dataset_id == dataset_id)
            .order_by(TrainingJob.created_at.desc())
        )
        return list(result.scalars().all())

    async def update_job(self, job: TrainingJob, **kwargs) -> TrainingJob:
        """Updates training job fields."""
        for key, value in kwargs.items():
            if hasattr(job, key):
                setattr(job, key, value)
        await self.session.flush()
        return job

    # ── Trained Models ────────────────────────────────────────

    async def create_model(self, job_id: str, model_name: str, metrics_json: dict,
                           pipeline_path: Optional[str] = None, is_best: bool = False) -> TrainedModel:
        """Saves a trained model artifact record."""
        model = TrainedModel(
            job_id=job_id,
            model_name=model_name,
            metrics_json=metrics_json,
            pipeline_path=pipeline_path,
            is_best=is_best,
        )
        self.session.add(model)
        await self.session.flush()
        return model

    async def get_model_by_id(self, model_id: str) -> Optional[TrainedModel]:
        """Fetches a trained model by ID."""
        result = await self.session.execute(
            select(TrainedModel).where(TrainedModel.id == model_id)
        )
        return result.scalar_one_or_none()

    async def get_best_model_for_job(self, job_id: str) -> Optional[TrainedModel]:
        """Fetches the best model from a training job."""
        result = await self.session.execute(
            select(TrainedModel)
            .where(TrainedModel.job_id == job_id, TrainedModel.is_best == True)
        )
        return result.scalar_one_or_none()

    async def list_models_by_job(self, job_id: str) -> List[TrainedModel]:
        """Lists all trained models in a job."""
        result = await self.session.execute(
            select(TrainedModel)
            .where(TrainedModel.job_id == job_id)
            .order_by(TrainedModel.is_best.desc())
        )
        return list(result.scalars().all())
