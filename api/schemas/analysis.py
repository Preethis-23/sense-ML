"""Pydantic schemas for analysis endpoints (profile, quality, tasks, recommendations)."""

from typing import Any, Optional
from pydantic import BaseModel


class ProfileResponse(BaseModel):
    """Dataset profiling results."""
    dataset_id: str
    dimensions: dict
    column_types_summary: dict
    column_summaries: dict
    correlation_matrix: Optional[dict] = None


class QualityResponse(BaseModel):
    """Data quality assessment results."""
    dataset_id: str
    quality_score: float
    severity_summary: dict
    deductions: dict
    issues: list[dict]


class TaskInferenceResponse(BaseModel):
    """ML task inference results."""
    dataset_id: str
    target_column: Optional[str]
    tasks: list[dict]
    target_candidates: list[dict] = []
    columns: list[str] = []


class RecommendationsResponse(BaseModel):
    """Combined recommendations: models, features, preprocessing."""
    dataset_id: str
    model_recommendations: list[dict]
    feature_analysis: list[dict]
    preprocessing_plan: dict
