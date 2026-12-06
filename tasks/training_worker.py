"""
Background training task worker for SenseML.
Orchestrates async model training, pipeline generation, evaluation, serialization, and DB logging.
Runs safely within FastAPI's background thread pool.
"""

import os
import time
import pickle
import traceback
from datetime import datetime, timezone
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from db.database import async_session_factory
from db.repositories.training_repo import TrainingRepository
from db.repositories.dataset_repo import DatasetRepository
from services.upload_service import UploadService
from services.pipeline_service import PipelineGenerator
from core.training_engine import TrainingEngine
from sklearn.compose import ColumnTransformer


async def run_training_job(job_id: str) -> None:
    """
    Background worker function that performs async model training.
    """
    logger.info(f"Starting background training job ID: {job_id}")
    
    # Create its own DB session since it runs asynchronously
    async with async_session_factory() as db:
        training_repo = TrainingRepository(db)
        dataset_repo = DatasetRepository(db)

        job = await training_repo.get_job_by_id(job_id)
        if not job:
            logger.error(f"Training job {job_id} not found in database.")
            return

        dataset = await dataset_repo.get_by_id(job.dataset_id)
        if not dataset:
            logger.error(f"Dataset {job.dataset_id} linked to job {job_id} not found.")
            await training_repo.update_job(
                job, status="failed", error_message="Linked dataset not found."
            )
            await db.commit()
            return

        try:
            # Update job to running
            await training_repo.update_job(
                job, status="running", started_at=datetime.now(timezone.utc)
            )
            await db.commit()

            # Ensure upload folder exists for storing pickles
            models_dir = os.path.join("models", job.id)
            os.makedirs(models_dir, exist_ok=True)

            # Load dataset
            with open(dataset.file_path, "rb") as f:
                file_content = f.read()
            df = UploadService.load_dataset(file_content, dataset.filename)

            # Get target column and planning configurations
            target_col = dataset.target_column
            feature_analysis = dataset.feature_analysis_json
            preprocess_plan = dataset.preprocessing_plan_json
            task_type = job.task_type

            # Prepare data
            X, y, drop_cols = PipelineGenerator.prepare_data(df, feature_analysis, preprocess_plan, target_col)

            # Build preprocessor
            transformers_list = PipelineGenerator._build_transformers(preprocess_plan, feature_analysis, drop_cols, target_col)
            preprocessor = ColumnTransformer(transformers=transformers_list, remainder='passthrough')

            # Train all models
            # We don't supply a progress callback here to keep it lightweight, or we can use logger.info
            def log_progress(current, total, name):
                logger.debug(f"Job {job_id} progress: {current}/{total} - {name}")

            results = TrainingEngine.train_all(X, y, preprocessor, task_type, progress_callback=log_progress)

            leaderboard = results.get("leaderboard", [])
            trained_pipelines = results.get("trained_pipelines", {})
            best_model_name = results.get("best_model")

            # Save models to disk and database
            trained_models_count = 0
            for model_entry in leaderboard:
                if model_entry["status"] != "success":
                    continue

                model_name = model_entry["model"]
                metrics = model_entry["metrics"]
                is_best = (model_name == best_model_name)

                # Fetch fitted pipeline and label encoder from results
                pipe_data = trained_pipelines.get(model_name, {})
                pipeline_obj = pipe_data.get("pipeline")
                label_encoder = pipe_data.get("label_encoder")

                # Pickle the trained pipeline dict
                pipeline_data = {
                    "pipeline": pipeline_obj,
                    "label_encoder": label_encoder,
                    "task_type": task_type,
                    "target_column": target_col,
                    "features": list(X.columns),
                }

                safe_model_name = model_name.lower().replace(" ", "_")
                pipeline_filename = f"{safe_model_name}_pipeline.pkl"
                pipeline_path = os.path.join(models_dir, pipeline_filename)

                with open(pipeline_path, "wb") as pf:
                    pickle.dump(pipeline_data, pf)

                # Save trained model record to DB
                await training_repo.create_model(
                    job_id=job.id,
                    model_name=model_name,
                    metrics_json=metrics,
                    pipeline_path=pipeline_path,
                    is_best=is_best
                )
                trained_models_count += 1

            # Update job status
            await training_repo.update_job(
                job,
                status="completed",
                best_model_name=best_model_name,
                leaderboard_json=leaderboard,
                models_trained=trained_models_count,
                completed_at=datetime.now(timezone.utc)
            )
            
            # Also update best model name on the dataset metadata
            await dataset_repo.update(dataset, model_recommendations_json=leaderboard)
            await db.commit()

            logger.info(f"Background training job {job_id} completed successfully. Best model: {best_model_name}")

        except Exception as e:
            error_trace = traceback.format_exc()
            logger.error(f"Error in background training job {job_id}: {e}\n{error_trace}")
            
            # Reset/fail the job status in db
            await training_repo.update_job(
                job,
                status="failed",
                error_message=f"{str(e)}: {error_trace[:500]}",
                completed_at=datetime.now(timezone.utc)
            )
            await db.commit()
