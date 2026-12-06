"""
SQLAlchemy ORM models for SenseML.
Defines the 5-table schema: User, Dataset, TrainingJob, TrainedModel, Prediction.
"""

import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Column, String, Integer, Float, Boolean, Text, DateTime,
    ForeignKey, JSON, Enum as SAEnum,
)
from sqlalchemy.orm import relationship
from sqlalchemy.dialects.postgresql import UUID

from db.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    """Registered users with hashed credentials."""

    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    # Relationships
    datasets = relationship("Dataset", back_populates="owner", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<User {self.email}>"


class Dataset(Base):
    """Uploaded dataset metadata and analysis results."""

    __tablename__ = "datasets"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(512), nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    row_count = Column(Integer, nullable=True)
    column_count = Column(Integer, nullable=True)

    # Analysis results stored as JSON
    profile_json = Column(JSON, nullable=True)
    quality_json = Column(JSON, nullable=True)
    quality_score = Column(Float, nullable=True)
    task_inference_json = Column(JSON, nullable=True)
    feature_analysis_json = Column(JSON, nullable=True)
    preprocessing_plan_json = Column(JSON, nullable=True)
    model_recommendations_json = Column(JSON, nullable=True)
    target_column = Column(String(255), nullable=True)

    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)

    # Relationships
    owner = relationship("User", back_populates="datasets")
    training_jobs = relationship("TrainingJob", back_populates="dataset", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Dataset {self.filename} ({self.row_count}×{self.column_count})>"


class TrainingJob(Base):
    """Tracks a model training run (may train multiple algorithms)."""

    __tablename__ = "training_jobs"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    task_type = Column(String(50), nullable=False)  # classification, regression, clustering
    status = Column(String(20), nullable=False, default="pending")  # pending, running, completed, failed
    error_message = Column(Text, nullable=True)

    best_model_name = Column(String(100), nullable=True)
    leaderboard_json = Column(JSON, nullable=True)
    models_trained = Column(Integer, nullable=True)

    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    # Relationships
    dataset = relationship("Dataset", back_populates="training_jobs")
    trained_models = relationship("TrainedModel", back_populates="job", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<TrainingJob {self.id[:8]} status={self.status}>"


class TrainedModel(Base):
    """A single trained model artifact from a training job."""

    __tablename__ = "trained_models"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    job_id = Column(String(36), ForeignKey("training_jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    model_name = Column(String(100), nullable=False)
    metrics_json = Column(JSON, nullable=True)
    pipeline_path = Column(String(512), nullable=True)  # Path to .pkl file
    is_best = Column(Boolean, default=False, nullable=False)

    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    # Relationships
    job = relationship("TrainingJob", back_populates="trained_models")
    predictions = relationship("Prediction", back_populates="model", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<TrainedModel {self.model_name} best={self.is_best}>"


class Prediction(Base):
    """Records a batch prediction run."""

    __tablename__ = "predictions"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    model_id = Column(String(36), ForeignKey("trained_models.id", ondelete="CASCADE"), nullable=False, index=True)
    input_filename = Column(String(255), nullable=False)
    output_path = Column(String(512), nullable=True)
    row_count = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    # Relationships
    model = relationship("TrainedModel", back_populates="predictions")

    def __repr__(self) -> str:
        return f"<Prediction {self.id[:8]} rows={self.row_count}>"
