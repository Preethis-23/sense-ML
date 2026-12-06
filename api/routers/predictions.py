"""
API Router for batch prediction (uploading new data and running predictions using a trained model).
"""

import os
import uuid
import pickle
import pandas as pd
from fastapi import APIRouter, Depends, UploadFile, File, status
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from api.dependencies import get_db, get_workspace_user as get_current_user
from api.schemas.prediction import PredictionResponse
from db.models import User, TrainedModel, Prediction
from db.repositories.training_repo import TrainingRepository
from db.repositories.dataset_repo import DatasetRepository
from services.upload_service import UploadService, UploadError
from api.exceptions import ModelNotFoundError, InvalidFileError, SenseMLError
from config import settings

router = APIRouter(prefix="/predictions", tags=["Batch Predictions"])


@router.post("/models/{model_id}/predict", response_model=PredictionResponse, status_code=status.HTTP_201_CREATED)
async def predict_with_model(
    model_id: str,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Upload unseen dataset file (CSV/XLSX) and run batch inference using a trained model pipeline.
    """
    # 1. Fetch trained model
    training_repo = TrainingRepository(db)
    model = await training_repo.get_model_by_id(model_id)
    if not model:
        raise ModelNotFoundError(model_id)

    # 2. Verify ownership (model -> job -> dataset -> user)
    job = await training_repo.get_job_by_id(model.job_id)
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(job.dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise ModelNotFoundError(model_id)

    # 3. Read uploaded prediction data
    try:
        UploadService.validate_file_extension(file.filename)
        content = await file.read()
        new_df = UploadService.load_dataset(content, file.filename)
    except UploadError as e:
        raise InvalidFileError(str(e))
    except Exception as e:
        raise InvalidFileError(f"Failed to read file: {e}")

    # 4. Load trained pipeline from disk
    if not model.pipeline_path or not os.path.exists(model.pipeline_path):
        raise SenseMLError("Trained model pipeline file is missing from disk storage.", status_code=500)

    try:
        with open(model.pipeline_path, "rb") as pf:
            pipeline_data = pickle.load(pf)
    except Exception as e:
        logger.error(f"Failed to load pipeline pickle: {e}")
        raise SenseMLError(f"Failed to load trained pipeline: {e}", status_code=500)

    pipeline = pipeline_data.get("pipeline")
    label_encoder = pipeline_data.get("label_encoder")
    task_type = pipeline_data.get("task_type")
    features = pipeline_data.get("features", [])
    target_column = pipeline_data.get("target_column")

    # 5. Preprocess/align columns to match training features
    # If the new data contains target column, drop it
    if target_column and target_column in new_df.columns:
        new_df = new_df.drop(columns=[target_column])

    # Ensure all required features are present
    missing_features = [col for col in features if col not in new_df.columns]
    if missing_features:
        raise InvalidFileError(
            f"The uploaded dataset is missing features required by the model: {missing_features}"
        )

    # Reorder/select columns to match exact features list used in training
    X_new = new_df[features].copy()

    # 6. Execute inference
    try:
        predictions = pipeline.predict(X_new)

        # Inverse transform labels if it is classification and label encoder exists
        if label_encoder is not None:
            try:
                predictions = label_encoder.inverse_transform(predictions)
            except Exception as le_err:
                logger.warning(f"Failed to inverse transform labels: {le_err}")
    except Exception as pred_err:
        logger.error(f"Inference run failed: {pred_err}")
        raise SenseMLError(f"Prediction failed: {pred_err}", status_code=500)

    # 7. Write predictions back and save to file
    result_df = new_df.copy()
    result_df["prediction"] = predictions

    predictions_dir = os.path.join(settings.UPLOAD_DIR, "predictions")
    os.makedirs(predictions_dir, exist_ok=True)
    unique_output_name = f"pred_{uuid.uuid4()}_{file.filename.split('.')[0]}.csv"
    output_path = os.path.join(predictions_dir, unique_output_name)

    try:
        result_df.to_csv(output_path, index=False)
    except Exception as write_err:
        logger.error(f"Failed to write predictions to disk: {write_err}")
        raise SenseMLError(f"Failed to save prediction output file: {write_err}", status_code=500)

    # 8. Record in database
    prediction_record = Prediction(
        model_id=model.id,
        input_filename=file.filename,
        output_path=output_path,
        row_count=len(result_df)
    )
    db.add(prediction_record)
    await db.commit()

    return PredictionResponse(
        id=prediction_record.id,
        model_id=model.id,
        model_name=model.model_name,
        input_filename=file.filename,
        row_count=len(result_df),
        output_path=output_path,
        created_at=prediction_record.created_at
    )


@router.get("/{prediction_id}/download")
async def download_predictions_csv(
    prediction_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """Download the generated batch prediction CSV file."""
    from fastapi.responses import FileResponse
    from sqlalchemy import select

    res = await db.execute(select(Prediction).where(Prediction.id == prediction_id))
    pred = res.scalar_one_or_none()
    if not pred or not pred.output_path or not os.path.exists(pred.output_path):
        raise SenseMLError("Prediction file not found.", status_code=404)

    return FileResponse(
        path=pred.output_path,
        media_type="text/csv",
        filename=f"predictions_{pred.input_filename}",
    )
