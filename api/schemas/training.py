"""Pydantic schemas for training endpoints."""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel


class TrainRequest(BaseModel):
    """POST /datasets/{id}/train request body."""
    task_type: Optional[str] = None  # auto-detect if None
    target_column: Optional[str] = None


class TrainingJobResponse(BaseModel):
    """Training job status response."""
    id: str
    dataset_id: str
    task_type: str
    status: str  # pending, running, completed, failed
    best_model_name: Optional[str] = None
    models_trained: Optional[int] = None
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class LeaderboardEntry(BaseModel):
    """Single model entry in the leaderboard."""
    id: Optional[str] = None
    model_name: str
    metrics: dict
    is_best: bool
    pipeline_path: Optional[str] = None


class LeaderboardResponse(BaseModel):
    """Full training leaderboard."""
    job_id: str
    task_type: str
    best_model: Optional[str]
    models: list[LeaderboardEntry]


class TrainingChatRequest(BaseModel):
    """POST /training/jobs/{job_id}/chat request body."""
    question: str


class TrainingChatResponse(BaseModel):
    """POST /training/jobs/{job_id}/chat response."""
    job_id: str
    answer: str
    suggested_questions: list[str] = []
