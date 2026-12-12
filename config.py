"""
Configuration settings for SenseML.
Uses Pydantic BaseSettings for environment variable loading with .env support.
"""

import os
from typing import Set
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    # AI Tutor (Optional site-owner Groq key with per-IP daily quota)
    GROQ_API_KEY: str = Field(
        default="",
        description="Optional Groq API key for free IP-limited AI Tutor usage",
    )
    TUTOR_FREE_DAILY_LIMIT: int = 15

    # Application
    APP_NAME: str = "SenseML"
    APP_SUBTITLE: str = "Intelligent ML Assistant — Profile, Diagnose, Train, Explain"
    APP_ICON: str = "🧠"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Database (defaults to local SQLite for zero-config deploys; override via DATABASE_URL env var for PostgreSQL)
    DATABASE_URL: str = Field(
        default="sqlite+aiosqlite:///./senseml.db",
        description="Async SQLAlchemy connection string",
    )
    DATABASE_URL_SYNC: str = Field(
        default="sqlite:///./senseml.db",
        description="Sync SQLAlchemy connection string (for Alembic)",
    )

    # Authentication
    SECRET_KEY: str = Field(
        default="change-me-in-production-use-a-real-secret-key",
        description="JWT signing secret",
    )
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRY_MINUTES: int = 60 * 24  # 24 hours

    # File Upload
    MAX_FILE_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: Set[str] = {".csv", ".xlsx"}
    UPLOAD_DIR: str = "uploads"

    # Brand Colors (Teal / Navy / Slate)
    COLOR_PRIMARY: str = "#0D9488"
    COLOR_SECONDARY: str = "#0F172A"
    COLOR_BACKGROUND: str = "#020617"
    COLOR_TEXT: str = "#F8FAFC"
    COLOR_ACCENT: str = "#38BDF8"

    # Data Quality Thresholds
    CORRELATION_THRESHOLD: float = 0.85
    OUTLIER_IQR_FACTOR: float = 1.5
    IDENTIFIER_CARDINALITY_THRESHOLD: float = 0.95

    # Feature Analysis Thresholds
    SKEWNESS_THRESHOLD: float = 1.0
    LOW_CARDINALITY_LIMIT: int = 10
    HIGH_CARDINALITY_LIMIT: int = 50

    # Training Config
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42
    CV_FOLDS: int = 5

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"  # "json" or "text"

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
        "extra": "ignore",
    }


# Singleton instance — import this everywhere
settings = Settings()


# ============================================================
# Backward-compatible aliases (for existing core/ modules)
# ============================================================
# These allow existing code (profiler, quality, etc.) to keep
# doing `from config import CORRELATION_THRESHOLD` unchanged.
# ============================================================

APP_NAME = settings.APP_NAME
APP_SUBTITLE = settings.APP_SUBTITLE
APP_ICON = settings.APP_ICON

COLOR_PRIMARY = settings.COLOR_PRIMARY
COLOR_SECONDARY = settings.COLOR_SECONDARY
COLOR_BACKGROUND = settings.COLOR_BACKGROUND
COLOR_TEXT = settings.COLOR_TEXT
COLOR_ACCENT = settings.COLOR_ACCENT

MAX_FILE_SIZE_MB = settings.MAX_FILE_SIZE_MB
ALLOWED_EXTENSIONS = settings.ALLOWED_EXTENSIONS

CORRELATION_THRESHOLD = settings.CORRELATION_THRESHOLD
OUTLIER_IQR_FACTOR = settings.OUTLIER_IQR_FACTOR
IDENTIFIER_CARDINALITY_THRESHOLD = settings.IDENTIFIER_CARDINALITY_THRESHOLD

SKEWNESS_THRESHOLD = settings.SKEWNESS_THRESHOLD
LOW_CARDINALITY_LIMIT = settings.LOW_CARDINALITY_LIMIT
HIGH_CARDINALITY_LIMIT = settings.HIGH_CARDINALITY_LIMIT

TEST_SIZE = settings.TEST_SIZE
RANDOM_STATE = settings.RANDOM_STATE
CV_FOLDS = settings.CV_FOLDS

# Session State Keys (Streamlit only — kept for app.py compatibility)
STATE_DF = "dataframe"
STATE_FILENAME = "filename"
STATE_FILESIZE = "filesize"
STATE_PROFILE = "profile_results"
STATE_QUALITY = "quality_results"
STATE_ACTIVE_PAGE = "active_page"
STATE_TARGET_COL = "target_column"
STATE_TASK_INFERENCE = "task_inference_results"
STATE_TARGET_RECS = "target_recommendations"
STATE_FEATURE_ANALYSIS = "feature_analysis_results"
STATE_PREPROCESS_PLAN = "preprocessing_plan"
STATE_MODEL_RECS = "model_recommendations"
STATE_TRAINING_RESULTS = "training_results"
STATE_BEST_MODEL_NAME = "best_model_name"
STATE_TRAINED_PIPELINES = "trained_pipelines"
STATE_PREDICTIONS = "predictions_df"
STATE_PREPROCESS_OVERRIDES = "preprocess_overrides"
STATE_EXPORTED_CODE = "exported_code"
