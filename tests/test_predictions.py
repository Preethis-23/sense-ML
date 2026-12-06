"""
Tests for batch predictions and model exports.
Uses unittest.mock to mock pipeline loading and execution to avoid disk I/O and real model training overhead.
"""

import os
import pytest
from httpx import AsyncClient
from unittest.mock import patch, mock_open, MagicMock
from db.models import Dataset, TrainingJob, TrainedModel
from sqlalchemy.ext.asyncio import AsyncSession


@pytest.fixture
async def mock_trained_model(db_session: AsyncSession, test_user: dict) -> TrainedModel:
    """Creates a mock TrainedModel record associated with the test user."""
    # Ensure uploads dir exists for testing pipeline files
    os.makedirs("uploads", exist_ok=True)
    pipeline_path = "uploads/mock_pipeline.pkl"
    with open(pipeline_path, "wb") as f:
        f.write(b"dummy pipeline content")

    # Create dataset
    dataset = Dataset(
        user_id=test_user["user_id"],
        filename="training_data.csv",
        file_path="uploads/training_data.csv",
        file_size_bytes=1000,
        row_count=10,
        column_count=5,
        target_column="Churn"
    )
    db_session.add(dataset)
    await db_session.flush()

    # Create job
    job = TrainingJob(
        dataset_id=dataset.id,
        task_type="classification",
        status="completed",
        best_model_name="Random Forest"
    )
    db_session.add(job)
    await db_session.flush()

    # Create trained model
    model = TrainedModel(
        job_id=job.id,
        model_name="Random Forest",
        metrics_json={"accuracy": 0.9, "f1": 0.88},
        pipeline_path=pipeline_path,
        is_best=True
    )
    db_session.add(model)
    await db_session.commit()
    
    yield model

    # Teardown: delete dummy file safely
    try:
        if os.path.exists(pipeline_path):
            os.remove(pipeline_path)
    except OSError:
        pass


@pytest.mark.asyncio
async def test_batch_prediction_success(
    client: AsyncClient,
    test_user: dict,
    mock_trained_model: TrainedModel,
    mock_csv_data: bytes
):
    """
    Test uploading new data and running prediction using a mocked model pipeline.
    """
    model = mock_trained_model
    files = {"file": ("unseen_data.csv", mock_csv_data, "text/csv")}

    # Mock prediction pipeline behavior
    mock_pipeline_obj = MagicMock()
    mock_pipeline_obj.predict.return_value = [0, 1, 0, 0, 1, 0, 1, 1, 0, 0]
    
    mock_pipeline_data = {
        "pipeline": mock_pipeline_obj,
        "label_encoder": None,
        "task_type": "classification",
        "features": ["Age", "Salary", "City", "Gender"],
        "target_column": "Churn"
    }

    with patch("os.path.exists", return_value=True), \
         patch("builtins.open", mock_open()), \
         patch("pickle.load", return_value=mock_pipeline_data), \
         patch("pandas.DataFrame.to_csv") as mock_to_csv:
         
        response = await client.post(
            f"/api/v1/predictions/models/{model.id}/predict",
            files=files,
            headers=test_user["headers"]
        )
        
        assert response.status_code == 201
        data = response.json()
        assert data["model_id"] == model.id
        assert data["row_count"] == 10
        assert "output_path" in data
        assert mock_to_csv.called


@pytest.mark.asyncio
async def test_download_pipeline_success(
    client: AsyncClient,
    test_user: dict,
    mock_trained_model: TrainedModel
):
    """
    Test downloading the binary pipeline pickle file.
    """
    model = mock_trained_model

    response = await client.get(
        f"/api/v1/exports/models/{model.id}/pipeline",
        headers=test_user["headers"]
    )
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_export_code_success(
    client: AsyncClient,
    test_user: dict,
    mock_trained_model: TrainedModel
):
    """
    Test generating reproducible Python training code.
    """
    model = mock_trained_model

    response = await client.get(
        f"/api/v1/exports/models/{model.id}/code",
        headers=test_user["headers"]
    )
    assert response.status_code == 200
    code_text = response.text
    assert "import pandas as pd" in code_text
    assert "Pipeline" in code_text
    assert model.model_name in code_text

