"""
Tests for dataset router endpoints (upload, list, detail, target, delete).
"""

import io
import pytest
from httpx import AsyncClient
from unittest.mock import patch


@pytest.mark.asyncio
async def test_upload_dataset_success(client: AsyncClient, test_user: dict, mock_csv_data: bytes):
    """
    Test uploading a valid CSV dataset.
    """
    files = {"file": ("test_data.csv", mock_csv_data, "text/csv")}
    
    response = await client.post(
        "/api/v1/datasets/upload",
        files=files,
        headers=test_user["headers"]
    )
    assert response.status_code == 201
    
    data = response.json()
    assert "id" in data
    assert data["filename"] == "test_data.csv"
    assert data["row_count"] == 10
    assert data["column_count"] == 6
    assert "quality_score" in data


@pytest.mark.asyncio
async def test_upload_dataset_invalid_extension(client: AsyncClient, test_user: dict):
    """
    Test uploading an unsupported file type.
    """
    files = {"file": ("test_data.txt", b"some plain text data", "text/plain")}
    response = await client.post(
        "/api/v1/datasets/upload",
        files=files,
        headers=test_user["headers"]
    )
    assert response.status_code == 400
    assert response.json()["error"] == "InvalidFileError"


@pytest.mark.asyncio
async def test_list_datasets(client: AsyncClient, test_user: dict, mock_csv_data: bytes):
    """
    Test retrieving list of uploaded datasets.
    """
    # 1. Upload a dataset first
    files = {"file": ("dataset_1.csv", mock_csv_data, "text/csv")}
    await client.post("/api/v1/datasets/upload", files=files, headers=test_user["headers"])

    # 2. Get list
    response = await client.get("/api/v1/datasets/", headers=test_user["headers"])
    assert response.status_code == 200
    
    data = response.json()
    assert len(data) >= 1
    assert data[0]["filename"] == "dataset_1.csv"


@pytest.mark.asyncio
async def test_get_dataset_detail(client: AsyncClient, test_user: dict, mock_csv_data: bytes):
    """
    Test fetching details of a specific dataset.
    """
    # 1. Upload
    files = {"file": ("dataset_detail.csv", mock_csv_data, "text/csv")}
    upload_res = await client.post("/api/v1/datasets/upload", files=files, headers=test_user["headers"])
    dataset_id = upload_res.json()["id"]

    # 2. Fetch
    response = await client.get(f"/api/v1/datasets/{dataset_id}", headers=test_user["headers"])
    assert response.status_code == 200
    
    data = response.json()
    assert data["id"] == dataset_id
    assert data["filename"] == "dataset_detail.csv"


@pytest.mark.asyncio
async def test_set_target_column(client: AsyncClient, test_user: dict, mock_csv_data: bytes):
    """
    Test updating target column and triggering intelligence recalculations.
    """
    # 1. Upload
    files = {"file": ("target_test.csv", mock_csv_data, "text/csv")}
    upload_res = await client.post("/api/v1/datasets/upload", files=files, headers=test_user["headers"])
    dataset_id = upload_res.json()["id"]

    # 2. Set target
    payload = {"target_column": "Churn"}
    response = await client.patch(
        f"/api/v1/datasets/{dataset_id}/target",
        json=payload,
        headers=test_user["headers"]
    )
    assert response.status_code == 200
    
    data = response.json()
    assert data["target_column"] == "Churn"


@pytest.mark.asyncio
async def test_set_target_column_not_exists(client: AsyncClient, test_user: dict, mock_csv_data: bytes):
    """
    Test setting a target column that does not exist in dataset schema.
    """
    # 1. Upload
    files = {"file": ("target_error.csv", mock_csv_data, "text/csv")}
    upload_res = await client.post("/api/v1/datasets/upload", files=files, headers=test_user["headers"])
    dataset_id = upload_res.json()["id"]

    # 2. Set non-existent target
    payload = {"target_column": "NonExistentColumn"}
    response = await client.patch(
        f"/api/v1/datasets/{dataset_id}/target",
        json=payload,
        headers=test_user["headers"]
    )
    assert response.status_code == 400
    assert response.json()["error"] == "InvalidFileError"


@pytest.mark.asyncio
async def test_delete_dataset(client: AsyncClient, test_user: dict, mock_csv_data: bytes):
    """
    Test deleting a dataset.
    """
    # 1. Upload
    files = {"file": ("to_delete.csv", mock_csv_data, "text/csv")}
    upload_res = await client.post("/api/v1/datasets/upload", files=files, headers=test_user["headers"])
    dataset_id = upload_res.json()["id"]

    # 2. Delete
    response = await client.delete(f"/api/v1/datasets/{dataset_id}", headers=test_user["headers"])
    assert response.status_code == 204

    # 3. Try to fetch deleted dataset detail
    check_res = await client.get(f"/api/v1/datasets/{dataset_id}", headers=test_user["headers"])
    assert check_res.status_code == 404
