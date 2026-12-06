"""
API Router for model training operations (initiating training runs, checking progress, and leaderboards).
"""

from fastapi import APIRouter, Depends, BackgroundTasks, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.dependencies import get_db, get_workspace_user as get_current_user
from api.schemas.training import (
    TrainRequest,
    TrainingJobResponse,
    LeaderboardResponse,
    TrainingChatRequest,
    TrainingChatResponse,
)
from db.models import User
from db.repositories.dataset_repo import DatasetRepository
from services.training_service import TrainingService
from api.exceptions import DatasetNotFoundError

router = APIRouter(prefix="/training", tags=["Model Training"])


@router.post("/datasets/{dataset_id}/train", response_model=TrainingJobResponse, status_code=status.HTTP_202_ACCEPTED)
async def train_models(
    dataset_id: str,
    payload: TrainRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Trigger async model training for a dataset.
    Trains multiple models (e.g. classification or regression) and logs results in the background.
    """
    # 1. Verify dataset ownership
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(dataset_id)

    # 2. Update target column if supplied in request
    if payload.target_column and payload.target_column != dataset.target_column:
        from services.analysis_service import AnalysisService
        analysis_service = AnalysisService(db)
        # Update target and run full intelligence first
        dataset = await analysis_service.run_full_intelligence(dataset_id, payload.target_column)
        await db.commit()

    # 3. Trigger training service
    training_service = TrainingService(db)
    job = await training_service.trigger_training(
        dataset_id=dataset.id,
        background_tasks=background_tasks,
        task_type=payload.task_type
    )
    return job


@router.get("/jobs/{job_id}", response_model=TrainingJobResponse)
async def get_job_status(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieve current status and metadata of a training job.
    """
    training_service = TrainingService(db)
    job = await training_service.get_job_status(job_id)
    
    # Verify ownership via dataset user relationship
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(job.dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(job.dataset_id)

    return job


@router.get("/jobs/{job_id}/leaderboard", response_model=LeaderboardResponse)
async def get_job_leaderboard(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieve the sorted leaderboard of trained models for a completed job.
    """
    training_service = TrainingService(db)
    job = await training_service.get_job_status(job_id)

    # Verify ownership
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(job.dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(job.dataset_id)

    leaderboard = await training_service.get_leaderboard(job_id)
    return leaderboard


@router.post("/jobs/{job_id}/chat", response_model=TrainingChatResponse)
async def chat_about_training(
    job_id: str,
    payload: TrainingChatRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Interactive Model Advisor chat: explains why the winning algorithm was preferred,
    why other algorithms performed worse, and answers follow-up questions using real run metrics.
    """
    training_service = TrainingService(db)
    job = await training_service.get_job_status(job_id)

    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(job.dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(job.dataset_id)

    lb = await training_service.get_leaderboard(job_id)
    models = lb.get("models", [])
    best_name = lb.get("best_model")
    task_type = lb.get("task_type", "classification")
    q = (payload.question or "").strip().lower()

    if not models:
        return TrainingChatResponse(
            job_id=job_id,
            answer="No trained models were found for this job yet.",
            suggested_questions=[]
        )

    best = next((m for m in models if m["is_best"]), models[0])
    primary_key = "f1" if "classif" in task_type else ("r2" if "regress" in task_type else "silhouette")
    best_score = best["metrics"].get(primary_key, "N/A")
    best_cv = best["metrics"].get("cv_mean")
    best_std = best["metrics"].get("cv_std")
    best_time = best["metrics"].get("training_time")

    algo_traits = {
        "xgboost": "uses regularized gradient-boosted trees that capture non-linear interactions and handle mixed feature scales well",
        "lightgbm": "uses histogram-based leaf-wise boosting, making it fast and effective on tabular splits",
        "random forest": "averages many decorrelated decision trees, reducing variance and resisting noise",
        "extra trees": "uses randomized split thresholds across an ensemble, lowering variance",
        "gradient boosting": "builds sequential trees correcting prior residual errors",
        "logistic regression": "assumes a linear decision boundary, which struggles when features have non-linear interactions",
        "linear regression": "assumes strict linearity and is sensitive to multicollinearity or outliers",
        "ridge": "adds L2 regularization to linear regression, helping multicollinearity but still limited to linear relationships",
        "lasso": "adds L1 sparsity to linear regression, which can underfit complex non-linear patterns",
        "decision tree": "uses a single tree, which often overfits or creates coarse axis-aligned splits compared to ensembles",
        "svm": "relies on distance/margin kernels that can degrade on unscaled or noisy high-dimensional data",
        "knn": "relies on local Euclidean distances, which suffers in higher dimensions or with irrelevant features",
        "kmeans": "assumes spherical, evenly sized clusters",
        "dbscan": "depends heavily on density epsilon tuning and can label sparse regions as noise",
        "agglomerative": "builds hierarchical merges that can be sensitive to linkage choice",
    }

    def trait_for(name: str) -> str:
        low = name.lower()
        for k, v in algo_traits.items():
            if k in low:
                return v
        return "balances bias and variance for this dataset structure"

    # Check if user asked about a specific model
    mentioned = [m for m in models if m["model_name"].lower() in q]

    if "overfit" in q or "cv" in q or "stable" in q or "stability" in q:
        if best_cv is not None:
            answer = (
                f"**{best_name}** achieved a 5-fold CV mean of **{best_cv}** (±{best_std}) compared to its test {primary_key.upper()} of **{best_score}**. "
                f"{'The small gap and low std indicate strong generalization with minimal overfitting.' if (best_std or 0) < 0.05 else 'There is noticeable variance across folds, so collecting more rows or tuning regularization could improve stability.'}"
            )
        else:
            answer = f"**{best_name}** scored **{best_score}** on {primary_key.upper()}. Cross-validation spread was not available for this task."
    elif "speed" in q or "fast" in q or "time" in q:
        fastest = min(models, key=lambda m: m["metrics"].get("training_time", 999))
        answer = (
            f"The fastest model was **{fastest['model_name']}** ({fastest['metrics'].get('training_time')}s, {primary_key.upper()}={fastest['metrics'].get(primary_key)}), "
            f"whereas the top-ranked **{best_name}** took **{best_time}s** ({primary_key.upper()}={best_score}). "
            f"If you need ultra-low latency, consider {fastest['model_name']}; for maximum accuracy, keep {best_name}."
        )
    elif mentioned and mentioned[0]["model_name"] != best_name:
        m = mentioned[0]
        m_score = m["metrics"].get(primary_key, "N/A")
        answer = (
            f"**{m['model_name']}** scored **{m_score}** on {primary_key.upper()} (vs **{best_score}** for {best_name}). "
            f"In general, {m['model_name']} {trait_for(m['model_name'])}, which made it less competitive here than {best_name} ({trait_for(best_name)})."
        )
    elif "why" in q and ("other" in q or "worse" in q or "bad" in q or "fail" in q or "lose" in q or "behind" in q):
        weaker = models[-2:] if len(models) > 2 else models[1:]
        bullets = "; ".join(
            f"**{m['model_name']}** ({primary_key.upper()}={m['metrics'].get(primary_key)}) {trait_for(m['model_name'])}"
            for m in weaker
        )
        answer = (
            f"On this {dataset.row_count}-row, {dataset.column_count}-column {task_type} dataset (Quality Score: {round(dataset.quality_score or 0)}/100), "
            f"lower-ranked models struggled because: {bullets}. Meanwhile, **{best_name}** won ({primary_key.upper()}={best_score}) because it {trait_for(best_name)}."
        )
    else:
        runner_up = models[1] if len(models) > 1 else None
        runner_txt = (
            f" Runner-up **{runner_up['model_name']}** scored **{runner_up['metrics'].get(primary_key)}**."
            if runner_up else ""
        )
        answer = (
            f"**{best_name}** is preferred for `{dataset.filename}` because it achieved the highest {primary_key.upper()} (**{best_score}**) "
            f"in **{best_time}s**{f' with 5-fold CV mean {best_cv} (±{best_std})' if best_cv is not None else ''}.{runner_txt} "
            f"It succeeded because it {trait_for(best_name)}."
        )

    suggestions = [
        f"Why did {best_name} beat the other models?",
        "Why did the lowest-ranked models struggle?",
        "Is the best model overfitting?",
        "Which model is best for speed vs accuracy?",
    ]
    return TrainingChatResponse(job_id=job_id, answer=answer, suggested_questions=suggestions)
export_router = router  # alias for structure compatibility if needed
