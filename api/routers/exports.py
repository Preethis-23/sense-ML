"""
API Router for model exports (downloading trained pipelines and auto-generating reproducible Python code).
"""

import os
from fastapi import APIRouter, Depends, status
from fastapi.responses import FileResponse, PlainTextResponse
from sqlalchemy.ext.asyncio import AsyncSession

from api.dependencies import get_db, get_workspace_user as get_current_user
from db.models import User
from db.repositories.training_repo import TrainingRepository
from db.repositories.dataset_repo import DatasetRepository
from services.code_exporter import CodeExporter
from api.exceptions import ModelNotFoundError, DatasetNotFoundError

router = APIRouter(prefix="/exports", tags=["Model & Code Exports"])


@router.get("/models/{model_id}/pipeline", response_class=FileResponse)
async def download_pipeline(
    model_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Download the trained scikit-learn Pipeline object (.pkl file) for deployment.
    """
    # 1. Fetch trained model
    training_repo = TrainingRepository(db)
    model = await training_repo.get_model_by_id(model_id)
    if not model:
        raise ModelNotFoundError(model_id)

    # 2. Verify ownership
    job = await training_repo.get_job_by_id(model.job_id)
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(job.dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise ModelNotFoundError(model_id)

    if not model.pipeline_path or not os.path.exists(model.pipeline_path):
        raise ModelNotFoundError("Pickled pipeline file is missing from disk storage.")

    # Return pipeline file download
    safe_filename = f"{model.model_name.lower().replace(' ', '_')}_pipeline.pkl"
    return FileResponse(
        path=model.pipeline_path,
        media_type="application/octet-stream",
        filename=safe_filename
    )


@router.get("/models/{model_id}/code", response_class=PlainTextResponse)
async def export_reproducible_code(
    model_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Auto-generate clean, standalone, production-ready Python script that reproduces the entire ML pipeline.
    """
    # 1. Fetch trained model
    training_repo = TrainingRepository(db)
    model = await training_repo.get_model_by_id(model_id)
    if not model:
        raise ModelNotFoundError(model_id)

    # 2. Verify ownership
    job = await training_repo.get_job_by_id(model.job_id)
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(job.dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise ModelNotFoundError(model_id)

    # 3. Generate reproducible code using the existing CodeExporter
    code = CodeExporter.generate_code(
        preprocess_plan=dataset.preprocessing_plan_json or {},
        feature_analysis=dataset.feature_analysis_json or [],
        best_model_name=model.model_name,
        task_type=job.task_type,
        target_col=dataset.target_column,
        filename=dataset.filename
    )

    return code
