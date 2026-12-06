"""
Training Service for SenseML.
Handles the creation, dispatching, and retrieval of model training jobs.
Integrates with background tasks for async execution.
"""

from fastapi import BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from db.models import TrainingJob
from db.repositories.training_repo import TrainingRepository
from db.repositories.dataset_repo import DatasetRepository
from tasks.training_worker import run_training_job
from api.exceptions import DatasetNotFoundError, TrainingJobNotFoundError, SenseMLError


class TrainingService:
    """Orchestrates model training pipelines and task queue submission."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.training_repo = TrainingRepository(db)
        self.dataset_repo = DatasetRepository(db)

    async def trigger_training(
        self,
        dataset_id: str,
        background_tasks: BackgroundTasks,
        task_type: str | None = None
    ) -> TrainingJob:
        """
        Triggers a new model training job.
        Infers task type if not explicitly provided, registers the job in the database,
        and schedules it to run in the background.
        """
        dataset = await self.dataset_repo.get_by_id(dataset_id)
        if not dataset:
            raise DatasetNotFoundError(dataset_id)

        # Check if intelligence layer results are present
        if not dataset.task_inference_json:
            raise SenseMLError(
                "Dataset intelligence analysis must be run before initiating model training.",
                status_code=400
            )

        # Determine task type
        if not task_type:
            # Fallback to the top inferred task
            tasks = dataset.task_inference_json.get("tasks", [])
            if not tasks:
                raise SenseMLError(
                    "No ML task could be inferred for this dataset. Please specify task_type.",
                    status_code=400
                )
            
            top_task = tasks[0]["task"].lower()
            if "classif" in top_task:
                task_type = "classification"
            elif "regress" in top_task:
                task_type = "regression"
            else:
                task_type = "clustering"

        # Create training job in pending state
        job = await self.training_repo.create_job(dataset_id=dataset.id, task_type=task_type)
        
        # We commit the pending job before scheduling background task to avoid race conditions
        await self.db.commit()

        # Enqueue background task
        background_tasks.add_task(run_training_job, job_id=job.id)
        logger.info(f"Enqueued background training job {job.id} for dataset {dataset_id}")

        return job

    async def get_job_status(self, job_id: str) -> TrainingJob:
        """
        Retrieves details and status of a training job.
        """
        job = await self.training_repo.get_job_by_id(job_id)
        if not job:
            raise TrainingJobNotFoundError(job_id)
        return job

    async def get_leaderboard(self, job_id: str) -> dict:
        """
        Fetches the model training leaderboard for a completed job.
        """
        job = await self.get_job_status(job_id)
        if job.status != "completed":
            raise SenseMLError(
                f"Leaderboard is not available yet. Job status is: {job.status}",
                status_code=400
            )

        models = await self.training_repo.list_models_by_job(job_id)
        return {
            "job_id": job.id,
            "task_type": job.task_type,
            "best_model": job.best_model_name,
            "models": [
                {
                    "id": m.id,
                    "model_name": m.model_name,
                    "metrics": m.metrics_json,
                    "is_best": m.is_best,
                    "pipeline_path": m.pipeline_path,
                }
                for m in models
            ]
        }
