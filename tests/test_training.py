"""
Tests for model training routers (triggering, polling status, leaderboards).
"""

import pytest
from httpx import AsyncClient
from unittest.mock import patch, MagicMock
from tasks.training_worker import run_training_job


@pytest.fixture
async def prepared_dataset_id(client: AsyncClient, test_user: dict, mock_csv_data: bytes) -> str:
    """Helper fixture to upload a dataset and set target to trigger full intelligence."""
    files = {"file": ("train_mock.csv", mock_csv_data, "text/csv")}
    upload_res = await client.post("/api/v1/datasets/upload", files=files, headers=test_user["headers"])
    dataset_id = upload_res.json()["id"]

    # Set target to populate task_inference_json
    payload = {"target_column": "Churn"}
    await client.patch(f"/api/v1/datasets/{dataset_id}/target", json=payload, headers=test_user["headers"])
    return dataset_id


@pytest.mark.asyncio
async def test_trigger_training_success(client: AsyncClient, test_user: dict, prepared_dataset_id: str):
    """
    Test initiating a training run successfully.
    """
    dataset_id = prepared_dataset_id
    payload = {"task_type": "classification"}

    # Mock background task dispatching to capture the job ID and run it inline
    with patch("fastapi.BackgroundTasks.add_task") as mock_add_task:
        response = await client.post(
            f"/api/v1/training/datasets/{dataset_id}/train",
            json=payload,
            headers=test_user["headers"]
        )
        assert response.status_code == 202
        data = response.json()
        assert data["dataset_id"] == dataset_id
        assert data["status"] == "pending"
        assert data["task_type"] == "classification"
        assert mock_add_task.called

        # Get enqueued arguments
        args = mock_add_task.call_args[0]
        kwargs = mock_add_task.call_args[1]
        called_func = args[0]
        job_id = kwargs.get("job_id")
        
        assert called_func == run_training_job
        assert job_id is not None


@pytest.mark.asyncio
async def test_get_training_job_status(client: AsyncClient, test_user: dict, prepared_dataset_id: str):
    """
    Test polling the status of an existing training job.
    """
    dataset_id = prepared_dataset_id
    payload = {"task_type": "classification"}

    with patch("fastapi.BackgroundTasks.add_task"):
        train_res = await client.post(
            f"/api/v1/training/datasets/{dataset_id}/train",
            json=payload,
            headers=test_user["headers"]
        )
        job_id = train_res.json()["id"]

        # Poll status
        response = await client.get(f"/api/v1/training/jobs/{job_id}", headers=test_user["headers"])
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == job_id
        assert data["status"] == "pending"


@pytest.mark.asyncio
async def test_get_leaderboard_job_not_completed(client: AsyncClient, test_user: dict, prepared_dataset_id: str):
    """
    Test retrieving a leaderboard when the job has not completed.
    Should return a 400 Bad Request.
    """
    dataset_id = prepared_dataset_id
    payload = {"task_type": "classification"}

    with patch("fastapi.BackgroundTasks.add_task"):
        train_res = await client.post(
            f"/api/v1/training/datasets/{dataset_id}/train",
            json=payload,
            headers=test_user["headers"]
        )
        job_id = train_res.json()["id"]

        response = await client.get(f"/api/v1/training/jobs/{job_id}/leaderboard", headers=test_user["headers"])
        assert response.status_code == 400
        assert "Leaderboard is not available yet" in response.json()["message"]
