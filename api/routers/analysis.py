"""
API Router for dataset analysis results (profiler, quality diagnostics, ML task inference, AI recommendations).
"""

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from api.dependencies import get_db, get_workspace_user as get_current_user
from api.schemas.analysis import (
    ProfileResponse,
    QualityResponse,
    TaskInferenceResponse,
    RecommendationsResponse,
)
from db.models import User
from db.repositories.dataset_repo import DatasetRepository
from services.analysis_service import AnalysisService
from api.exceptions import DatasetNotFoundError

router = APIRouter(prefix="/datasets", tags=["Analysis & Recommendations"])


@router.get("/{dataset_id}/profile", response_model=ProfileResponse)
async def get_profile(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieve structural dataset profiling characteristics (dimensions, correlations, schemas).
    """
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(dataset_id)

    profile = dataset.profile_json
    return ProfileResponse(
        dataset_id=dataset.id,
        dimensions=profile.get("dimensions", {}),
        column_types_summary=profile.get("column_types_summary", {}),
        column_summaries=profile.get("column_summaries", {}),
        correlation_matrix=profile.get("correlation_matrix")
    )


@router.get("/{dataset_id}/quality", response_model=QualityResponse)
async def get_quality(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieve detailed data quality diagnostics and warnings score.
    """
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(dataset_id)

    quality = dataset.quality_json
    return QualityResponse(
        dataset_id=dataset.id,
        quality_score=dataset.quality_score or 0.0,
        severity_summary=quality.get("severity_summary", {}),
        deductions=quality.get("deductions", {}),
        issues=quality.get("issues", [])
    )


@router.get("/{dataset_id}/tasks", response_model=TaskInferenceResponse)
async def get_tasks(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieve inferred machine learning tasks ranked by confidence.
    Runs full intelligence on target=None if not yet computed.
    """
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(dataset_id)

    # Auto-run intelligence with target=None if not pre-calculated
    if not dataset.task_inference_json:
        analysis_service = AnalysisService(db)
        dataset = await analysis_service.run_full_intelligence(dataset_id, dataset.target_column)
        await db.commit()

    from core.target_recommender import TargetRecommender
    profile = dataset.profile_json or {}
    col_summaries = profile.get("column_summaries", {})
    all_cols = list(col_summaries.keys())
    target_candidates = []
    try:
        import os
        if dataset.file_path and os.path.exists(dataset.file_path):
            from services.upload_service import UploadService
            with open(dataset.file_path, "rb") as f:
                df = UploadService.load_dataset(f.read(), dataset.filename)
            target_candidates = TargetRecommender.recommend_targets(df, profile)
    except Exception:
        target_candidates = []

    return TaskInferenceResponse(
        dataset_id=dataset.id,
        target_column=dataset.target_column,
        tasks=dataset.task_inference_json.get("tasks", []),
        target_candidates=target_candidates,
        columns=all_cols
    )


@router.get("/{dataset_id}/recommendations", response_model=RecommendationsResponse)
async def get_recommendations(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieve combined recommendations (suggested algorithms, preprocessing configs, and feature classifications).
    Runs full intelligence on target=None if not yet computed.
    """
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(dataset_id)

    if not dataset.preprocessing_plan_json:
        analysis_service = AnalysisService(db)
        dataset = await analysis_service.run_full_intelligence(dataset_id, dataset.target_column)
        await db.commit()

    return RecommendationsResponse(
        dataset_id=dataset.id,
        model_recommendations=dataset.model_recommendations_json or [],
        feature_analysis=dataset.feature_analysis_json or [],
        preprocessing_plan=dataset.preprocessing_plan_json or {}
    )


@router.get("/{dataset_id}/algorithms")
async def get_all_20_algorithms(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Returns all 20 ML algorithms (9 Classification, 8 Regression, 3 Clustering)
    with dataset-specific applicability status and beginner-friendly explanations
    of why each algorithm is possible or not possible for the uploaded dataset.
    """
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(dataset_id)

    if not dataset.task_inference_json:
        analysis_service = AnalysisService(db)
        dataset = await analysis_service.run_full_intelligence(dataset_id, dataset.target_column)
        await db.commit()

    tasks = dataset.task_inference_json.get("tasks", [])
    top_task = tasks[0]["task"] if tasks else "Clustering"
    top_lower = top_task.lower()
    target_col = dataset.target_column
    n_rows = dataset.row_count or 0
    n_cols = dataset.column_count or 0

    inferred_mode = (
        "classification" if "classif" in top_lower
        else ("regression" if "regress" in top_lower else "clustering")
    )

    catalog = [
        # 9 Classification
        ("logistic", "Logistic Regression", "classification", "linear", "Models class probability using a smooth Sigmoid curve."),
        ("tree", "Decision Tree", "classification", "tree", "Splits data into yes/no rules using Gini impurity."),
        ("forest", "Random Forest", "classification", "tree", "Combines 100 decision trees voting together for stability."),
        ("forest", "Extra Trees", "classification", "tree", "Uses randomized split thresholds across 100 trees to cut variance."),
        ("forest", "Gradient Boosting", "classification", "tree", "Builds sequential trees where each corrects prior mistakes."),
        ("forest", "XGBoost", "classification", "tree", "Regularized extreme gradient boosting built for tabular accuracy."),
        ("forest", "LightGBM", "classification", "tree", "Histogram-based leaf-wise boosting for high-speed training."),
        ("svm", "SVM", "classification", "svm", "Finds the widest margin boundary separating classes."),
        ("knn", "KNN", "classification", "knn", "Classifies points by voting among K nearest neighbors."),
        # 8 Regression
        ("linear", "Linear Regression", "regression", "linear", "Fits a straight hyperplane minimizing squared residuals."),
        ("linear", "Ridge", "regression", "linear", "Linear regression with L2 penalty to handle correlated features."),
        ("linear", "Lasso", "regression", "linear", "Linear regression with L1 penalty that zeroes weak features."),
        ("tree", "Decision Tree Regressor", "regression", "tree", "Predicts continuous averages inside rectangular rule leaves."),
        ("forest", "Random Forest Regressor", "regression", "tree", "Averages 100 regression trees to smooth noisy predictions."),
        ("forest", "Gradient Boosting Regressor", "regression", "tree", "Sequentially fits residual errors for continuous targets."),
        ("forest", "XGBoost Regressor", "regression", "tree", "Regularized boosted trees optimized for continuous RMSE."),
        ("forest", "LightGBM Regressor", "regression", "tree", "Fast histogram tree boosting for numeric regression."),
        # 3 Clustering
        ("kmeans", "KMeans", "clustering", "kmeans", "Groups unlabeled data into K spherical clusters."),
        ("kmeans", "Agglomerative", "clustering", "kmeans", "Builds a bottom-up hierarchy merging closest clusters."),
        ("kmeans", "DBSCAN", "clustering", "kmeans", "Finds dense clusters of any shape and flags outliers."),
    ]

    speed_map = {
        "Logistic Regression": 9, "Linear Regression": 10, "Ridge": 10, "Lasso": 10,
        "Decision Tree": 9, "Decision Tree Regressor": 9, "KNN": 8, "KMeans": 9,
        "LightGBM": 8, "LightGBM Regressor": 8, "Random Forest": 6, "Random Forest Regressor": 6,
        "Extra Trees": 7, "XGBoost": 7, "XGBoost Regressor": 7, "Gradient Boosting": 5,
        "Gradient Boosting Regressor": 5, "SVM": 4, "Agglomerative": 5, "DBSCAN": 7,
    }
    suit_map = {
        "XGBoost": 96, "LightGBM": 94, "Random Forest": 92, "Logistic Regression": 86,
        "Gradient Boosting": 89, "Extra Trees": 88, "SVM": 82, "Decision Tree": 79, "KNN": 76,
        "XGBoost Regressor": 96, "LightGBM Regressor": 94, "Random Forest Regressor": 92,
        "Gradient Boosting Regressor": 89, "Ridge": 85, "Linear Regression": 83, "Lasso": 82,
        "Decision Tree Regressor": 78, "KMeans": 91, "DBSCAN": 84, "Agglomerative": 80,
    }

    algorithms = []
    for visual_key, name, category, diagram_type, summary in catalog:
        possible = (category == inferred_mode)
        if possible:
            reason = (
                f"Applicable: Your dataset ({n_rows} rows × {n_cols} cols) is inferred as {top_task}"
                f"{f' predicting `{target_col}`' if target_col else ' (unsupervised)'}."
            )
        else:
            if category == "classification":
                if not target_col:
                    reason = f"Not possible: {name} needs a categorical target label, but no target column is selected (unsupervised mode)."
                else:
                    reason = f"Not possible: {name} predicts discrete classes, whereas `{target_col}` is continuous numeric ({top_task})."
            elif category == "regression":
                if not target_col:
                    reason = f"Not possible: {name} needs a continuous numeric target column, but no target is selected."
                else:
                    reason = f"Not possible: {name} outputs continuous numbers (e.g. price), but `{target_col}` is discrete classes ({top_task})."
            else:
                reason = f"Not possible for supervised prediction: {name} is unsupervised and ignores target `{target_col}`. Clear the target column to run clustering."

        algorithms.append({
            "name": name,
            "category": category,
            "visual_key": visual_key,
            "diagram_type": diagram_type,
            "summary": summary,
            "possible": possible,
            "reason": reason,
            "suitability_score": suit_map.get(name, 75) if possible else 0,
            "speed_score": speed_map.get(name, 6),
        })

    # Rank applicable models first by suitability_score descending, then non-applicable
    algorithms.sort(key=lambda a: (a["possible"], a["suitability_score"], a["speed_score"]), reverse=True)
    for idx, algo in enumerate(algorithms, start=1):
        algo["rank"] = idx

    return {
        "dataset_id": dataset.id,
        "inferred_mode": inferred_mode,
        "top_task": top_task,
        "target_column": target_col,
        "counts": {"total": 20, "classification": 9, "regression": 8, "clustering": 3},
        "algorithms": algorithms,
    }


@router.post("/{dataset_id}/learn")
async def run_learning_experiment(
    dataset_id: str,
    payload: dict,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Executes a real interactive learning experiment using LearningEngine for Beginner Learning Mode.
    Accepts: { algorithm, problem_type, target_column, feature_columns, params }.
    """
    import os
    from core.learning_engine import LearningEngine
    from services.upload_service import UploadService

    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(dataset_id)

    if not os.path.exists(dataset.file_path):
        raise DatasetNotFoundError("Dataset file missing from storage.")

    with open(dataset.file_path, "rb") as f:
        df = UploadService.load_dataset(f.read(), dataset.filename)

    try:
        result = LearningEngine.run_experiment(
            df=df,
            algorithm=payload.get("algorithm", "Logistic Regression"),
            problem_type=payload.get("problem_type", "classification"),
            target_column=payload.get("target_column", dataset.target_column),
            feature_columns=payload.get("feature_columns"),
            params=payload.get("params") or {},
            query_point=payload.get("query_point"),
            custom_points=payload.get("custom_points"),
            sample_index=int(payload.get("sample_index", 0) or 0),
        )
        return result
    except ValueError as e:
        from api.exceptions import InvalidFileError
        raise InvalidFileError(str(e))


@router.post("/{dataset_id}/tutor-chat")
async def unified_tutor_chat(
    dataset_id: str,
    payload: dict,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Common Unified AI Tutor Chat across all algorithms.
    Supports any API key (Gemini, OpenAI, Anthropic Claude, Groq, OpenRouter, or custom OpenAI-compatible base URL).
    """
    import httpx

    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(dataset_id)

    api_key = (payload.get("api_key") or "").strip()
    provider = (payload.get("provider") or "auto").lower().strip()
    custom_base_url = (payload.get("base_url") or "").strip()
    question = (payload.get("question") or "").strip()
    context = payload.get("context") or {}

    if not question:
        return {"answer": "Please enter a question."}
    if not api_key:
        return {
            "answer": "Please paste your API key (Gemini, OpenAI, Claude, Groq, OpenRouter, or any OpenAI-compatible key) above to chat with your AI Tutor."
        }

    # Auto-detect provider from key prefix if provider is 'auto'
    if provider == "auto":
        if api_key.startswith("AIza"):
            provider = "gemini"
        elif api_key.startswith("sk-ant-"):
            provider = "anthropic"
        elif api_key.startswith("gsk_"):
            provider = "groq"
        elif api_key.startswith("sk-or-"):
            provider = "openrouter"
        elif custom_base_url:
            provider = "custom"
        else:
            provider = "openai"

    system_prompt = (
        "You are SenseML's friendly ML Tutor for beginners. Explain concepts clearly in simple terms "
        "using the user's live experiment context below.\n"
        f"Dataset: {dataset.filename} ({dataset.row_count} rows x {dataset.column_count} cols), Target: {dataset.target_column}\n"
        f"Context: {context}"
    )

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            if provider == "gemini":
                model_name = payload.get("model") or "gemini-2.0-flash"
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
                res = await client.post(
                    url,
                    json={
                        "contents": [{"parts": [{"text": f"{system_prompt}\n\nStudent Question: {question}"}]}]
                    },
                )
                data = res.json()
                if res.status_code >= 400:
                    return {"answer": f"Gemini API error: {data.get('error', {}).get('message', res.text)}"}
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return {"answer": text, "provider": "gemini"}

            elif provider == "anthropic":
                res = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": payload.get("model") or "claude-3-5-haiku-latest",
                        "max_tokens": 800,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": question}],
                    },
                )
                data = res.json()
                if res.status_code >= 400:
                    return {"answer": f"Anthropic API error: {data.get('error', {}).get('message', res.text)}"}
                return {"answer": data["content"][0]["text"], "provider": "anthropic"}

            else:
                # OpenAI, Groq, OpenRouter, or any Custom OpenAI-compatible API endpoint
                endpoint_map = {
                    "openai": ("https://api.openai.com/v1/chat/completions", "gpt-4o-mini"),
                    "groq": ("https://api.groq.com/openai/v1/chat/completions", "llama-3.3-70b-versatile"),
                    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "openai/gpt-4o-mini"),
                }
                if provider in endpoint_map:
                    url, default_model = endpoint_map[provider]
                else:
                    base = (custom_base_url or "https://api.openai.com/v1").rstrip("/")
                    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
                    default_model = "gpt-4o-mini"

                res = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": payload.get("model") or default_model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": question},
                        ],
                    },
                )
                data = res.json()
                if res.status_code >= 400:
                    return {"answer": f"{provider.capitalize()} API error: {data.get('error', {}).get('message', res.text)}"}
                return {"answer": data["choices"][0]["message"]["content"], "provider": provider}
    except Exception as e:
        return {"answer": f"Could not reach {provider} API: {str(e)}"}
