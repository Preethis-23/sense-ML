"""
API Router for dataset operations (upload, retrieval, deletion, setting target columns).
"""

import os
import uuid
from fastapi import APIRouter, Depends, UploadFile, File, Form, status, Query
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from api.dependencies import get_db, get_workspace_user as get_current_user
from api.schemas.dataset import DatasetResponse, DatasetUploadResponse, SetTargetRequest
from db.models import User
from db.repositories.dataset_repo import DatasetRepository
from services.analysis_service import AnalysisService
from services.upload_service import UploadService, UploadError
from api.exceptions import DatasetNotFoundError, InvalidFileError
from config import settings

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.post("/upload", response_model=DatasetUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Upload a CSV or XLSX dataset file.
    Automatically profiles data and calculates initial quality scores.
    """
    # 1. Validate file extension
    try:
        UploadService.validate_file_extension(file.filename)
    except UploadError as e:
        raise InvalidFileError(str(e))

    # Create upload directory if not exists
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)

    # 2. Save file with a unique name to prevent collisions
    unique_filename = f"{uuid.uuid4()}_{file.filename}"
    file_path = os.path.join(settings.UPLOAD_DIR, unique_filename)

    try:
        content = await file.read()
        
        # Check size limits
        size_bytes = len(content)
        if size_bytes > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
            raise InvalidFileError(f"File size exceeds limit of {settings.MAX_FILE_SIZE_MB}MB")

        with open(file_path, "wb") as f:
            f.write(content)

    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise InvalidFileError(f"Failed to write file to disk: {e}")

    # 3. Create dataset record in db
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.create(
        user_id=current_user.id,
        filename=file.filename,
        file_path=file_path,
        file_size_bytes=size_bytes
    )
    
    # Save/commit model to generate ID
    await db.commit()

    # 4. Orchestrate initial profiling & quality calculation
    analysis_service = AnalysisService(db)
    try:
        dataset = await analysis_service.run_initial_profiling(dataset.id)
        # Commit profile updates
        await db.commit()
    except Exception as e:
        # Clean up file on failure
        if os.path.exists(file_path):
            os.remove(file_path)
        await dataset_repo.delete(dataset)
        await db.commit()
        logger.error(f"Initial profiling failed for uploaded file: {e}")
        raise InvalidFileError(f"Failed to profile and process dataset: {e}")

    return DatasetUploadResponse(
        id=dataset.id,
        filename=dataset.filename,
        row_count=dataset.row_count or 0,
        column_count=dataset.column_count or 0,
        quality_score=dataset.quality_score or 0.0
    )


@router.get("/", response_model=list[DatasetResponse])
async def list_datasets(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    List all uploaded datasets for the current authenticated user.
    """
    dataset_repo = DatasetRepository(db)
    datasets = await dataset_repo.list_by_user(user_id=current_user.id, limit=limit, offset=offset)
    return datasets


@router.get("/{dataset_id}", response_model=DatasetResponse)
async def get_dataset(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieve metadata for a specific dataset.
    """
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(dataset_id)
    return dataset


@router.patch("/{dataset_id}/target", response_model=DatasetResponse)
async def set_target_column(
    dataset_id: str,
    payload: SetTargetRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Set or update the target column for the dataset.
    Triggers full task inference, feature engineering, and suitability planning.
    """
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(dataset_id)

    # Validate target column if it's set
    if payload.target_column:
        profile = dataset.profile_json
        all_cols = profile.get("column_summaries", {}).keys()
        if payload.target_column not in all_cols:
            raise InvalidFileError(
                f"Selected target column '{payload.target_column}' does not exist in dataset. "
                f"Available columns: {list(all_cols)}"
            )

    # Trigger full analysis suite
    analysis_service = AnalysisService(db)
    dataset = await analysis_service.run_full_intelligence(dataset_id, payload.target_column)
    await db.commit()

    return dataset


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_dataset(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Delete a dataset record and its associated files on disk.
    """
    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(dataset_id)

    # Delete local file
    if os.path.exists(dataset.file_path):
        try:
            os.remove(dataset.file_path)
        except Exception as e:
            logger.error(f"Failed to remove file {dataset.file_path} from storage: {e}")

    await dataset_repo.delete(dataset)
    await db.commit()


@router.get("/{dataset_id}/preview")
async def get_dataset_preview(
    dataset_id: str,
    rows: int = Query(15, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Return preview rows, column type buckets, distribution histograms, and summary metadata
    for the interactive data inspector & preview grid.
    """
    import numpy as np
    import pandas as pd

    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.get_by_id(dataset_id)
    if not dataset or dataset.user_id != current_user.id:
        raise DatasetNotFoundError(dataset_id)

    if not os.path.exists(dataset.file_path):
        raise DatasetNotFoundError("Dataset file missing from disk storage.")

    with open(dataset.file_path, "rb") as f:
        df = UploadService.load_dataset(f.read(), dataset.filename)

    profile = dataset.profile_json or {}
    dims = profile.get("dimensions", {})
    col_summaries = profile.get("column_summaries", {})
    feature_list = dataset.feature_analysis_json or []
    role_map = {item.get("column"): item.get("role", "Predictive") for item in feature_list}

    counts = {"ALL": len(df.columns), "FLOAT64": 0, "INT64": 0, "CAT": 0, "BOOL": 0}
    columns_meta = []

    for col in df.columns:
        s = df[col]
        summary = col_summaries.get(col, {})
        sem_type = summary.get("type", "Categorical")
        if sem_type == "Boolean" or pd.api.types.is_bool_dtype(s):
            bucket = "BOOL"
        elif pd.api.types.is_float_dtype(s):
            bucket = "FLOAT64"
        elif pd.api.types.is_integer_dtype(s):
            bucket = "INT64"
        else:
            bucket = "CAT"
        counts[bucket] += 1

        # Compute 8-bar normalized histogram
        hist_vals = [20, 35, 50, 70, 60, 45, 30, 15]
        non_null = s.dropna()
        if len(non_null) > 0:
            if bucket in ("FLOAT64", "INT64"):
                try:
                    hist_counts, _ = np.histogram(non_null.astype(float), bins=8)
                    max_c = max(hist_counts) if max(hist_counts) > 0 else 1
                    hist_vals = [int(round((c / max_c) * 100)) for c in hist_counts]
                except Exception:
                    pass
            else:
                vc = non_null.astype(str).value_counts().head(8).values
                max_c = max(vc) if len(vc) > 0 and max(vc) > 0 else 1
                hist_vals = [int(round((c / max_c) * 100)) for c in vc] + [0] * max(0, 8 - len(vc))

        null_pct = round((s.isna().sum() / max(1, len(df))) * 100, 1)
        stats = []
        if bucket in ("FLOAT64", "INT64") and len(non_null) > 0:
            stats.append(["Mean", f"{non_null.mean():.2f}"])
            stats.append(["Std", f"{non_null.std():.2f}" if len(non_null) > 1 else "0.00"])
            try:
                stats.append(["Skew", f"{non_null.skew():.2f}"])
            except Exception:
                pass
        else:
            stats.append(["Unique", f"{non_null.nunique():,}"])
            if len(non_null) > 0:
                stats.append(["Mode", str(non_null.mode().iloc[0])[:16]])
        stats.append(["Nulls", f"{null_pct}%"])

        columns_meta.append({
            "key": col,
            "label": col,
            "type": bucket,
            "semantic_type": sem_type,
            "role": role_map.get(col, "Target" if col == dataset.target_column else "Predictive feature"),
            "hist": hist_vals,
            "stats": stats,
        })

    # Convert preview rows safely to JSON-serializable dicts
    preview_df = df.head(rows).copy()
    preview_rows = []
    for _, row in preview_df.iterrows():
        rec = {}
        for col in df.columns:
            val = row[col]
            if pd.isna(val):
                rec[col] = None
            elif hasattr(val, "item"):
                rec[col] = val.item()
            else:
                rec[col] = str(val) if not isinstance(val, (int, float, bool)) else val
        preview_rows.append(rec)

    return {
        "dataset_id": dataset.id,
        "filename": dataset.filename,
        "rows": int(dims.get("rows", len(df))),
        "columns_count": int(dims.get("columns", len(df.columns))),
        "memory_str": dims.get("memory_usage", f"{dataset.file_size_bytes / 1024:.1f} KB"),
        "file_size_bytes": dataset.file_size_bytes,
        "duplicate_rows": int(dims.get("duplicate_rows", 0)),
        "counts": counts,
        "columns": columns_meta,
        "preview_rows": preview_rows,
    }


@router.post("/sample/{sample_name}", response_model=DatasetUploadResponse, status_code=status.HTTP_201_CREATED)
async def load_sample_dataset(
    sample_name: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """
    Generates and profiles a built-in realistic sample dataset ('telco_churn', 'credit_risk', or 'housing_idx').
    """
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(42)
    n = 150

    if sample_name == "telco_churn":
        filename = "telco_churn_sample.csv"
        tenure = rng.integers(1, 72, size=n)
        monthly = np.round(rng.uniform(24.0, 115.0, size=n), 2)
        contracts = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20])
        churn_prob = np.where(contracts == "Month-to-month", 0.42, 0.10) + np.where(tenure < 12, 0.22, 0.0)
        churn = (rng.random(n) < churn_prob).astype(int)
        df = pd.DataFrame({
            "customer_id": [f"CUS-{90000 + i}" for i in range(n)],
            "tenure_months": tenure,
            "contract_type": contracts,
            "monthly_charges": monthly,
            "total_charges": np.round(tenure * monthly + rng.normal(0, 20, size=n), 2),
            "paperless_billing": rng.choice([True, False], size=n),
            "churn_label": churn,
        })
        default_target = "churn_label"
    elif sample_name == "credit_risk":
        filename = "credit_default_sample.csv"
        fico = rng.integers(540, 840, size=n)
        dti = np.round(rng.uniform(5.0, 38.0, size=n), 1)
        loan_amt = np.round(rng.uniform(3000, 35000, size=n), 0)
        grade = np.where(fico > 740, "A", np.where(fico > 690, "B", np.where(fico > 640, "C", "D")))
        default_prob = np.where(fico < 640, 0.48, np.where(dti > 28, 0.30, 0.07))
        defaulted = (rng.random(n) < default_prob).astype(int)
        df = pd.DataFrame({
            "loan_id": [f"LN-{44000 + i}" for i in range(n)],
            "fico_score": fico,
            "dti_ratio": dti,
            "loan_amount": loan_amt,
            "grade": grade,
            "verified_income": rng.choice([True, False], size=n),
            "defaulted": defaulted,
        })
        default_target = "defaulted"
    elif sample_name == "housing_idx":
        filename = "housing_price_sample.csv"
        sqft = rng.integers(800, 4500, size=n)
        bedrooms = rng.integers(2, 6, size=n)
        zips = rng.choice(["98178", "98125", "98028", "98136", "98053"], size=n)
        price = np.round(110000 + sqft * 185 + bedrooms * 22000 + rng.normal(0, 35000, size=n), 0)
        df = pd.DataFrame({
            "parcel_id": [f"KC-{71000 + i}" for i in range(n)],
            "sqft_living": sqft,
            "bedrooms": bedrooms,
            "lat_coord": np.round(rng.uniform(47.25, 47.76, size=n), 4),
            "zip_cluster": zips,
            "sale_price": price,
        })
        default_target = "sale_price"
    else:
        raise InvalidFileError(f"Unknown sample dataset '{sample_name}'.")

    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    unique_filename = f"{uuid.uuid4()}_{filename}"
    file_path = os.path.join(settings.UPLOAD_DIR, unique_filename)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    with open(file_path, "wb") as f:
        f.write(csv_bytes)

    dataset_repo = DatasetRepository(db)
    dataset = await dataset_repo.create(
        user_id=current_user.id,
        filename=filename,
        file_path=file_path,
        file_size_bytes=len(csv_bytes),
    )
    await db.commit()

    analysis_service = AnalysisService(db)
    dataset = await analysis_service.run_initial_profiling(dataset.id)
    dataset = await analysis_service.run_full_intelligence(dataset.id, default_target)
    await db.commit()

    return DatasetUploadResponse(
        id=dataset.id,
        filename=dataset.filename,
        row_count=dataset.row_count or 0,
        column_count=dataset.column_count or 0,
        quality_score=dataset.quality_score or 0.0,
    )
