"""Pydantic schemas for dataset endpoints."""

from datetime import datetime
from pydantic import BaseModel, Field
from typing import Optional


class DatasetResponse(BaseModel):
    """Dataset metadata returned from API."""
    id: str
    filename: str
    file_size_bytes: int
    row_count: Optional[int] = None
    column_count: Optional[int] = None
    quality_score: Optional[float] = None
    target_column: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class DatasetListResponse(BaseModel):
    """Paginated list of datasets."""
    datasets: list[DatasetResponse]
    total: int


class DatasetUploadResponse(BaseModel):
    """Response after successful upload + initial profiling."""
    id: str
    filename: str
    row_count: int
    column_count: int
    quality_score: float
    message: str = "Dataset uploaded and profiled successfully"


class SetTargetRequest(BaseModel):
    """Request to set/change the target column."""
    target_column: Optional[str] = Field(None, description="Column name or null for unsupervised")
