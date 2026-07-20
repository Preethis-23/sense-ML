"""
Model Training Engine for SenseML.
Trains multiple ML algorithms depending on inferred task type, evaluates them,
and returns a ranked leaderboard of results.
"""

import time
import warnings
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, classification_report,
    silhouette_score, davies_bouldin_score,
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    ExtraTreesClassifier,
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

from config import TEST_SIZE, RANDOM_STATE, CV_FOLDS

warnings.filterwarnings('ignore')

# Optional imports (graceful fallback)
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False


def _get_classification_models() -> List[Tuple[str, Any]]:
    """Returns list of (name, instance) for classification algorithms."""
    models = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("Decision Tree", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
        ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        ("Extra Trees", ExtraTreesClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
        ("SVM", SVC(probability=True, random_state=RANDOM_STATE)),
        ("KNN", KNeighborsClassifier()),
    ]
    if HAS_XGBOOST:
        models.append(("XGBoost", XGBClassifier(
            n_estimators=100, random_state=RANDOM_STATE, eval_metric='logloss',
            use_label_encoder=False, verbosity=0)))
    if HAS_LIGHTGBM:
        models.append(("LightGBM", LGBMClassifier(
            n_estimators=100, random_state=RANDOM_STATE, verbose=-1)))
    if HAS_CATBOOST:
        models.append(("CatBoost", CatBoostClassifier(
            iterations=100, random_state=RANDOM_STATE, verbose=0)))
    return models


def _get_regression_models() -> List[Tuple[str, Any]]:
    """Returns list of (name, instance) for regression algorithms."""
    models = [
        ("Linear Regression", LinearRegression()),
        ("Ridge", Ridge(random_state=RANDOM_STATE)),
        ("Lasso", Lasso(random_state=RANDOM_STATE)),
        ("Decision Tree", DecisionTreeRegressor(random_state=RANDOM_STATE)),
        ("Random Forest", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
        ("Gradient Boosting", GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_STATE)),
    ]
    if HAS_XGBOOST:
        models.append(("XGBoost", XGBRegressor(
            n_estimators=100, random_state=RANDOM_STATE, verbosity=0)))
    if HAS_LIGHTGBM:
        models.append(("LightGBM", LGBMRegressor(
            n_estimators=100, random_state=RANDOM_STATE, verbose=-1)))
    return models


def _get_clustering_models(n_clusters: int = 3) -> List[Tuple[str, Any]]:
    """Returns list of (name, instance) for clustering algorithms."""
    return [
        ("KMeans", KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)),
        ("Agglomerative", AgglomerativeClustering(n_clusters=n_clusters)),
        ("DBSCAN", DBSCAN(eps=0.5, min_samples=5)),
    ]


class TrainingEngine:
    """Trains multiple models and produces an evaluation leaderboard."""

    @classmethod
    def train_all(
        cls,
        X: pd.DataFrame,
        y: Optional[pd.Series],
        preprocessor: Any,
        task_type: str,
        progress_callback=None,
    ) -> Dict[str, Any]:
        """
        Trains all applicable models for the given task type.

        Args:
            X: feature dataframe (raw, before preprocessing)
            y: target series (None for clustering)
            preprocessor: fitted or unfitted ColumnTransformer
            task_type: one of 'classification', 'regression', 'clustering'
            progress_callback: callable(current, total, model_name) for UI progress

        Returns dict with:
            - leaderboard: sorted list of model result dicts
            - best_model: name of the best model
            - task_type: the task that was trained
            - trained_pipelines: dict mapping model_name -> fitted Pipeline
        """
        task_lower = task_type.lower()

        if 'classif' in task_lower:
            return cls._train_supervised(X, y, preprocessor, 'classification', progress_callback)
        elif 'regress' in task_lower:
            return cls._train_supervised(X, y, preprocessor, 'regression', progress_callback)
        elif 'cluster' in task_lower:
            return cls._train_clustering(X, preprocessor, progress_callback)
        else:
            return cls._train_supervised(X, y, preprocessor, 'classification', progress_callback)

    @classmethod
    def _train_supervised(
        cls,
        X: pd.DataFrame,
        y: pd.Series,
        preprocessor: Any,
        mode: str,
        progress_callback=None,
    ) -> Dict[str, Any]:
        """Trains supervised models (classification or regression)."""
        from sklearn.pipeline import Pipeline as SkPipeline

        # Encode target for classification if it's string-like
        label_encoder = None
        y_encoded = y.copy()
        if mode == 'classification' and y.dtype == 'object':
            from sklearn.preprocessing import LabelEncoder
            label_encoder = LabelEncoder()
            y_encoded = pd.Series(label_encoder.fit_transform(y), name=y.name)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE,
            stratify=y_encoded if mode == 'classification' else None,
        )

        models = _get_classification_models() if mode == 'classification' else _get_regression_models()
        total = len(models)
        leaderboard: List[Dict[str, Any]] = []
        trained_pipelines: Dict[str, Any] = {}

        for idx, (name, model_instance) in enumerate(models):
            if progress_callback:
                progress_callback(idx, total, name)

            try:
                # Build pipeline
                pipe = SkPipeline([
                    ('preprocessor', preprocessor),
                    ('model', model_instance),
                ])

                start_time = time.time()
                pipe.fit(X_train, y_train)
                train_time = time.time() - start_time

                y_pred = pipe.predict(X_test)

                metrics = {}
                if mode == 'classification':
                    metrics = cls._classification_metrics(y_test, y_pred, pipe, X_test)
                else:
                    metrics = cls._regression_metrics(y_test, y_pred)

                metrics['training_time'] = round(train_time, 3)

                # Cross-validation score
                try:
                    scoring = 'accuracy' if mode == 'classification' else 'r2'
                    cv_scores = cross_val_score(pipe, X, y_encoded, cv=min(CV_FOLDS, len(X)), scoring=scoring)
                    metrics['cv_mean'] = round(float(cv_scores.mean()), 4)
                    metrics['cv_std'] = round(float(cv_scores.std()), 4)
                except Exception:
                    metrics['cv_mean'] = None
                    metrics['cv_std'] = None

                leaderboard.append({
                    'model': name,
                    'metrics': metrics,
                    'status': 'success',
                })
                trained_pipelines[name] = {
                    'pipeline': pipe,
                    'label_encoder': label_encoder,
                }

            except Exception as e:
                leaderboard.append({
                    'model': name,
                    'metrics': {},
                    'status': 'error',
                    'error': str(e),
                })

        if progress_callback:
            progress_callback(total, total, "Complete")

        # Sort leaderboard
        primary_metric = 'f1' if mode == 'classification' else 'r2'
        leaderboard.sort(
            key=lambda m: m['metrics'].get(primary_metric, -999) if m['status'] == 'success' else -999,
            reverse=True,
        )

        best_model = leaderboard[0]['model'] if leaderboard and leaderboard[0]['status'] == 'success' else None

        return {
            'leaderboard': leaderboard,
            'best_model': best_model,
            'task_type': mode,
            'trained_pipelines': trained_pipelines,
            'X_test': X_test,
            'y_test': y_test,
            'label_encoder': label_encoder,
        }

    @classmethod
    def _train_clustering(
        cls,
        X: pd.DataFrame,
        preprocessor: Any,
        progress_callback=None,
    ) -> Dict[str, Any]:
        """Trains clustering models."""
        from sklearn.pipeline import Pipeline as SkPipeline

        # Preprocess X first for metric computation
        try:
            X_transformed = preprocessor.fit_transform(X)
        except Exception:
            from sklearn.impute import SimpleImputer
            from sklearn.preprocessing import StandardScaler
            imputer = SimpleImputer(strategy='median')
            scaler = StandardScaler()
            X_num = X.select_dtypes(include=[np.number])
            X_transformed = scaler.fit_transform(imputer.fit_transform(X_num))

        n_samples = len(X_transformed)
        n_clusters = min(5, max(2, n_samples // 50))
        models = _get_clustering_models(n_clusters)
        total = len(models)
        leaderboard: List[Dict[str, Any]] = []
        trained_pipelines: Dict[str, Any] = {}

        for idx, (name, model_instance) in enumerate(models):
            if progress_callback:
                progress_callback(idx, total, name)

            try:
                start_time = time.time()
                labels = model_instance.fit_predict(X_transformed)
                train_time = time.time() - start_time

                n_labels = len(set(labels)) - (1 if -1 in labels else 0)
                metrics: Dict[str, Any] = {
                    'n_clusters': n_labels,
                    'training_time': round(train_time, 3),
                }

                if n_labels >= 2 and n_labels < n_samples:
                    metrics['silhouette'] = round(float(silhouette_score(X_transformed, labels)), 4)
                    metrics['davies_bouldin'] = round(float(davies_bouldin_score(X_transformed, labels)), 4)
                else:
                    metrics['silhouette'] = None
                    metrics['davies_bouldin'] = None

                leaderboard.append({
                    'model': name,
                    'metrics': metrics,
                    'status': 'success',
                })
                trained_pipelines[name] = {
                    'pipeline': model_instance,
                    'label_encoder': None,
                }

            except Exception as e:
                leaderboard.append({
                    'model': name,
                    'metrics': {},
                    'status': 'error',
                    'error': str(e),
                })

        if progress_callback:
            progress_callback(total, total, "Complete")

        leaderboard.sort(
            key=lambda m: (m['metrics'].get('silhouette') or -999) if m['status'] == 'success' else -999,
            reverse=True,
        )

        best_model = leaderboard[0]['model'] if leaderboard and leaderboard[0]['status'] == 'success' else None

        return {
            'leaderboard': leaderboard,
            'best_model': best_model,
            'task_type': 'clustering',
            'trained_pipelines': trained_pipelines,
            'X_transformed': X_transformed,
        }

    @staticmethod
    def _classification_metrics(y_true, y_pred, pipeline, X_test) -> Dict[str, Any]:
        """Computes classification evaluation metrics."""
        metrics: Dict[str, Any] = {
            'accuracy': round(float(accuracy_score(y_true, y_pred)), 4),
            'precision': round(float(precision_score(y_true, y_pred, average='weighted', zero_division=0)), 4),
            'recall': round(float(recall_score(y_true, y_pred, average='weighted', zero_division=0)), 4),
            'f1': round(float(f1_score(y_true, y_pred, average='weighted', zero_division=0)), 4),
        }

        # ROC-AUC (binary or multiclass)
        try:
            if hasattr(pipeline, 'predict_proba'):
                y_proba = pipeline.predict_proba(X_test)
                n_classes = y_proba.shape[1]
                if n_classes == 2:
                    metrics['roc_auc'] = round(float(roc_auc_score(y_true, y_proba[:, 1])), 4)
                else:
                    metrics['roc_auc'] = round(float(roc_auc_score(
                        y_true, y_proba, multi_class='ovr', average='weighted')), 4)
        except Exception:
            metrics['roc_auc'] = None

        # Confusion matrix as list-of-lists
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()

        return metrics

    @staticmethod
    def _regression_metrics(y_true, y_pred) -> Dict[str, Any]:
        """Computes regression evaluation metrics."""
        return {
            'mae': round(float(mean_absolute_error(y_true, y_pred)), 4),
            'mse': round(float(mean_squared_error(y_true, y_pred)), 4),
            'rmse': round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
            'r2': round(float(r2_score(y_true, y_pred)), 4),
        }
