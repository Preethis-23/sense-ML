"""
Tests for dataset intelligence analysis endpoints.
"""

import pytest
from httpx import AsyncClient


@pytest.fixture
async def uploaded_dataset_id(client: AsyncClient, test_user: dict, mock_csv_data: bytes) -> str:
    """Helper fixture to upload a dataset and return its ID."""
    files = {"file": ("analysis_mock.csv", mock_csv_data, "text/csv")}
    upload_res = await client.post("/api/v1/datasets/upload", files=files, headers=test_user["headers"])
    return upload_res.json()["id"]


@pytest.mark.asyncio
async def test_get_dataset_profile(client: AsyncClient, test_user: dict, uploaded_dataset_id: str):
    """
    Test retrieving structural data profiling results.
    """
    dataset_id = uploaded_dataset_id
    response = await client.get(f"/api/v1/datasets/{dataset_id}/profile", headers=test_user["headers"])
    assert response.status_code == 200
    
    data = response.json()
    assert data["dataset_id"] == dataset_id
    assert "dimensions" in data
    assert "column_types_summary" in data
    assert "column_summaries" in data


@pytest.mark.asyncio
async def test_get_dataset_quality(client: AsyncClient, test_user: dict, uploaded_dataset_id: str):
    """
    Test retrieving data quality assessment.
    """
    dataset_id = uploaded_dataset_id
    response = await client.get(f"/api/v1/datasets/{dataset_id}/quality", headers=test_user["headers"])
    assert response.status_code == 200
    
    data = response.json()
    assert data["dataset_id"] == dataset_id
    assert "quality_score" in data
    assert "issues" in data


@pytest.mark.asyncio
async def test_get_dataset_tasks(client: AsyncClient, test_user: dict, uploaded_dataset_id: str):
    """
    Test task inference endpoint.
    """
    dataset_id = uploaded_dataset_id
    response = await client.get(f"/api/v1/datasets/{dataset_id}/tasks", headers=test_user["headers"])
    assert response.status_code == 200
    
    data = response.json()
    assert data["dataset_id"] == dataset_id
    assert "tasks" in data
    assert len(data["tasks"]) >= 1  # Should infer at least one task (e.g. Clustering)


@pytest.mark.asyncio
async def test_get_dataset_recommendations(client: AsyncClient, test_user: dict, uploaded_dataset_id: str):
    """
    Test retrieving AI/ML recommendations and preprocessing plans.
    """
    dataset_id = uploaded_dataset_id
    response = await client.get(f"/api/v1/datasets/{dataset_id}/recommendations", headers=test_user["headers"])
    assert response.status_code == 200
    
    data = response.json()
    assert data["dataset_id"] == dataset_id
    assert "model_recommendations" in data
    assert "preprocessing_plan" in data
    assert "feature_analysis" in data


@pytest.mark.asyncio
async def test_get_20_algorithms_compatibility(client: AsyncClient, test_user: dict, uploaded_dataset_id: str):
    """
    Test that /algorithms returns all 20 algorithms (9 class, 8 reg, 3 cluster) with applicability reasons.
    """
    response = await client.get(f"/api/v1/datasets/{uploaded_dataset_id}/algorithms", headers=test_user["headers"])
    assert response.status_code == 200
    data = response.json()
    assert data["counts"]["total"] == 20
    assert len(data["algorithms"]) == 20
    assert all("possible" in a and "reason" in a for a in data["algorithms"])


@pytest.mark.asyncio
async def test_learning_mode_experiments(client: AsyncClient, test_user: dict, uploaded_dataset_id: str):
    """
    Test real LearningEngine experiments across classification, regression, and clustering.
    """
    # Classification
    cls_res = await client.post(
        f"/api/v1/datasets/{uploaded_dataset_id}/learn",
        json={
            "algorithm": "Logistic Regression",
            "problem_type": "classification",
            "target_column": "Churn",
            "feature_columns": ["Age", "Salary", "City"],
            "params": {"threshold": 0.5, "C": 1.0, "train_split": 0.7},
        },
        headers=test_user["headers"],
    )
    assert cls_res.status_code == 200
    cls_data = cls_res.json()
    assert cls_data["mode"] == "classification"
    assert cls_data["pca_used"] is True
    assert "accuracy" in cls_data["test_metrics"]

    # Regression
    reg_res = await client.post(
        f"/api/v1/datasets/{uploaded_dataset_id}/learn",
        json={
            "algorithm": "Linear Regression",
            "problem_type": "regression",
            "target_column": "Salary",
            "feature_columns": ["Age"],
            "params": {"train_split": 0.8},
        },
        headers=test_user["headers"],
    )
    assert reg_res.status_code == 200
    assert reg_res.json()["mode"] == "regression"
    assert "r2" in reg_res.json()["test_metrics"]

    # Clustering
    clu_res = await client.post(
        f"/api/v1/datasets/{uploaded_dataset_id}/learn",
        json={
            "algorithm": "KMeans",
            "problem_type": "clustering",
            "feature_columns": ["Age", "Salary"],
            "params": {"n_clusters": 2},
        },
        headers=test_user["headers"],
    )
    assert clu_res.status_code == 200
    assert clu_res.json()["mode"] == "clustering"
    assert len(clu_res.json()["centroids"]) == 2
