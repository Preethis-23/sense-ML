"""
Custom exception classes and FastAPI exception handlers for SenseML API.
"""

from fastapi import Request, status
from fastapi.responses import JSONResponse
from loguru import logger


# ============================================================
# Custom Exceptions
# ============================================================

class SenseMLError(Exception):
    """Base exception for all SenseML errors."""
    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class DatasetNotFoundError(SenseMLError):
    """Raised when a dataset ID does not exist."""
    def __init__(self, dataset_id: str):
        super().__init__(f"Dataset not found: {dataset_id}", status_code=404)


class TrainingJobNotFoundError(SenseMLError):
    """Raised when a training job ID does not exist."""
    def __init__(self, job_id: str):
        super().__init__(f"Training job not found: {job_id}", status_code=404)


class ModelNotFoundError(SenseMLError):
    """Raised when a trained model ID does not exist."""
    def __init__(self, model_id: str):
        super().__init__(f"Trained model not found: {model_id}", status_code=404)


class InvalidFileError(SenseMLError):
    """Raised when an uploaded file is invalid."""
    def __init__(self, reason: str):
        super().__init__(f"Invalid file: {reason}", status_code=400)


class TrainingFailedError(SenseMLError):
    """Raised when model training encounters a fatal error."""
    def __init__(self, reason: str):
        super().__init__(f"Training failed: {reason}", status_code=500)


class AuthenticationError(SenseMLError):
    """Raised for authentication failures."""
    def __init__(self, message: str = "Authentication failed"):
        super().__init__(message, status_code=401)


class DuplicateEmailError(SenseMLError):
    """Raised when registering with an existing email."""
    def __init__(self, email: str):
        super().__init__(f"Email already registered: {email}", status_code=409)


# ============================================================
# Exception Handlers (registered in main.py)
# ============================================================

async def senseml_error_handler(request: Request, exc: SenseMLError) -> JSONResponse:
    """Handles all SenseML custom exceptions with structured JSON."""
    logger.warning(f"{exc.__class__.__name__}: {exc.message} | path={request.url.path}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.__class__.__name__,
            "message": exc.message,
            "path": str(request.url.path),
        },
    )


async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catches unhandled exceptions and returns 500."""
    logger.error(f"Unhandled error: {exc} | path={request.url.path}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "InternalServerError",
            "message": "An unexpected error occurred.",
            "path": str(request.url.path),
        },
    )
