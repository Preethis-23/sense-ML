"""
Analysis Service for SenseML.
Orchestrates the core intelligence engines to profile a dataset, evaluate quality,
infer ML tasks, analyze features, generate preprocessing plans, and recommend models.
Saves these intelligence outputs directly to the database.
"""

import os
import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from db.models import Dataset
from db.repositories.dataset_repo import DatasetRepository
from core.profiler import DatasetProfiler
from core.quality import DataQualityEngine
from core.task_inference import TaskInferenceEngine
from core.target_recommender import TargetRecommender
from core.feature_analyzer import FeatureAnalyzer
from core.preprocessing_planner import PreprocessingPlanner
from core.model_recommender import ModelRecommender
from services.upload_service import UploadService
from api.exceptions import DatasetNotFoundError


class AnalysisService:
    """Orchestrates structural profiling and intelligence analysis for datasets."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.dataset_repo = DatasetRepository(db)

    async def run_initial_profiling(self, dataset_id: str) -> Dataset:
        """
        Loads the dataset file, performs basic profiling, quality analysis,
        and target column recommendation, then updates the DB.
        """
        dataset = await self.dataset_repo.get_by_id(dataset_id)
        if not dataset:
            raise DatasetNotFoundError(dataset_id)

        # Load dataset into memory
        if not os.path.exists(dataset.file_path):
            raise FileNotFoundError(f"Dataset file missing from storage: {dataset.file_path}")

        logger.info(f"Running initial profiling for dataset {dataset.filename} (ID: {dataset.id})")
        
        with open(dataset.file_path, "rb") as f:
            file_content = f.read()

        # Parse into DataFrame
        df = UploadService.load_dataset(file_content, dataset.filename)

        # 1. Profile Dataset
        profile = DatasetProfiler.profile_dataset(df)

        # 2. Quality Evaluation
        quality = DataQualityEngine.evaluate_quality(df, profile)

        # 3. Recommend targets
        target_recs = TargetRecommender.recommend_targets(df, profile)

        # Determine target column defaults: if not specified, default to None (unsupervised)
        target_col = None

        # Update dataset details
        updated_data = {
            "row_count": int(profile["dimensions"]["rows"]),
            "column_count": int(profile["dimensions"]["columns"]),
            "profile_json": profile,
            "quality_json": quality,
            "quality_score": float(quality["quality_score"]),
            "target_column": target_col,
            "model_recommendations_json": None, # Will populate when target or full intelligence runs
            "task_inference_json": None,
            "feature_analysis_json": None,
            "preprocessing_plan_json": None,
        }

        dataset = await self.dataset_repo.update(dataset, **updated_data)
        logger.info(f"Initial profiling complete for dataset ID: {dataset.id}. Quality Score: {dataset.quality_score}")
        return dataset

    async def run_full_intelligence(self, dataset_id: str, target_column: str | None = None) -> Dataset:
        """
        Runs the full intelligence pipeline for a specific target column selection.
        Calculates task inference, feature role classification, preprocessing steps,
        and algorithm recommendations.
        """
        dataset = await self.dataset_repo.get_by_id(dataset_id)
        if not dataset:
            raise DatasetNotFoundError(dataset_id)

        if not dataset.profile_json:
            # If initial profiling hasn't run yet
            dataset = await self.run_initial_profiling(dataset_id)

        # Load DataFrame from file path
        with open(dataset.file_path, "rb") as f:
            file_content = f.read()
        df = UploadService.load_dataset(file_content, dataset.filename)

        profile = dataset.profile_json
        quality = dataset.quality_json

        logger.info(f"Running full intelligence suite for dataset ID: {dataset.id} with target: {target_column}")

        # 1. ML Task Inference
        task_inference = TaskInferenceEngine.infer_tasks(df, profile, target_column)

        # 2. Feature Analysis (Roles, Outliers, Skewness)
        feature_analysis = FeatureAnalyzer.analyse_features(df, profile, target_column)

        # 3. Preprocessing Plan (Imputation, Scaling, Encoding)
        preprocessing_plan = PreprocessingPlanner.generate_plan(df, profile, quality, feature_analysis, target_column)

        # 4. Model Suitability Recommendations
        model_recommendations = ModelRecommender.recommend_models(task_inference, profile, quality, feature_analysis)

        # Update Database
        updated_data = {
            "target_column": target_column,
            "task_inference_json": task_inference,
            "feature_analysis_json": feature_analysis,
            "preprocessing_plan_json": preprocessing_plan,
            "model_recommendations_json": model_recommendations,
        }

        dataset = await self.dataset_repo.update(dataset, **updated_data)
        logger.info(f"Full intelligence suite complete for dataset ID: {dataset.id}")
        return dataset
