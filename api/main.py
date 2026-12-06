"""
FastAPI application entry point for SenseML.
Orchestrates startup/shutdown lifespans, CORS, routing, and exception handling.
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from loguru import logger

from api.exceptions import (
    SenseMLError,
    senseml_error_handler,
    generic_error_handler,
)
from api.routers import auth, datasets, analysis, training, predictions, exports
from config import settings
from db.database import init_db, close_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan events handler (startup and shutdown).
    """
    logger.info("Starting up SenseML Backend API...")
    # Initialize DB (creates tables if they don't exist in dev env)
    try:
        await init_db()
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
    yield
    logger.info("Shutting down SenseML Backend API...")
    await close_db()


def create_app() -> FastAPI:
    """
    FastAPI Application Factory.
    """
    app = FastAPI(
        title=settings.APP_NAME,
        description=settings.APP_SUBTITLE,
        version=settings.APP_VERSION,
        debug=settings.DEBUG,
        lifespan=lifespan,
    )

    # CORS settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Adjust in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register Custom Exception Handlers
    app.add_exception_handler(SenseMLError, senseml_error_handler)
    app.add_exception_handler(Exception, generic_error_handler)

    # Include Routers
    api_prefix = "/api/v1"
    app.include_router(auth.router, prefix=api_prefix)
    app.include_router(datasets.router, prefix=api_prefix)
    app.include_router(analysis.router, prefix=api_prefix)
    app.include_router(training.router, prefix=api_prefix)
    app.include_router(predictions.router, prefix=api_prefix)
    app.include_router(exports.router, prefix=api_prefix)

    @app.get("/", tags=["Health"])
    async def root():
        return {
            "status": "online",
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "subtitle": settings.APP_SUBTITLE
        }

    @app.get("/health/", tags=["Health"])
    @app.get("/health", tags=["Health"])
    async def health():
        return {"status": "healthy"}

    if os.path.isdir("frontend"):
        app.mount("/workspace", StaticFiles(directory="frontend", html=True), name="workspace")

    return app


app = create_app()
