"""Pydantic schemas for prediction endpoints."""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel


class PredictionResponse(BaseModel):
    """Prediction result metadata."""
    id: str
    model_id: str
    model_name: str
    input_filename: str
    row_count: int
    output_path: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}
