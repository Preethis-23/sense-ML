"""
Interactive Beginner Learning Engine for SenseML.
Executes real Scikit-learn / XGBoost / LightGBM models with user-selected
features, target column, problem type, and hyperparameters, returning 2D
visualizations (via PCA when >2 features), decision boundaries, residuals,
cluster centroids/noise, train vs. test metrics, and structured experiment context.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score, davies_bouldin_score,
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    ExtraTreesClassifier,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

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


class LearningEngine:
    """Computes real interactive ML experiment data for Beginner Learning Mode."""

    @classmethod
    def run_experiment(
        cls,
        df: pd.DataFrame,
        algorithm: str,
        problem_type: str,
        target_column: Optional[str],
        feature_columns: Optional[List[str]],
        params: Optional[Dict[str, Any]] = None,
        query_point: Optional[List[float]] = None,
        custom_points: Optional[List[Dict[str, Any]]] = None,
        sample_index: int = 0,
    ) -> Dict[str, Any]:
        params = params or {}
        mode = problem_type.lower()

        # Select usable numeric/categorical features
        all_cols = [c for c in df.columns if c != target_column]
        selected = [c for c in (feature_columns or all_cols) if c in all_cols]
        if not selected:
            selected = all_cols[:4]

        X_raw = df[selected].copy()
        # Encode non-numeric features cleanly for 2D learning visualization
        for col in X_raw.columns:
            if not pd.api.types.is_numeric_dtype(X_raw[col]):
                X_raw[col] = LabelEncoder().fit_transform(X_raw[col].astype(str))

        # Impute & scale
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        X_imp = imputer.fit_transform(X_raw)
        X_scaled = scaler.fit_transform(X_imp)

        # Subsample for snappy interactive canvas if large
        max_pts = 300
        if len(X_scaled) > max_pts:
            idx = np.linspace(0, len(X_scaled) - 1, max_pts, dtype=int)
            X_scaled = X_scaled[idx]
            df_sub = df.iloc[idx].reset_index(drop=True)
            X_raw_sub = X_raw.iloc[idx].reset_index(drop=True)
        else:
            df_sub = df.reset_index(drop=True)
            X_raw_sub = X_raw.reset_index(drop=True)

        # 2D & 3D projection
        pca_used = False
        axis_labels = [selected[0], selected[1] if len(selected) > 1 else selected[0]]
        if X_scaled.shape[1] > 2:
            pca = PCA(n_components=2, random_state=42)
            X_2d = pca.fit_transform(X_scaled)
            pca_used = True
            axis_labels = ["PCA Component 1", "PCA Component 2"]
        elif X_scaled.shape[1] == 1:
            X_2d = np.column_stack([X_scaled[:, 0], np.zeros(len(X_scaled))])
            axis_labels = [selected[0], "Constant Axis"]
        else:
            X_2d = X_scaled[:, :2]

        if X_scaled.shape[1] > 3:
            X_3d = PCA(n_components=3, random_state=42).fit_transform(X_scaled)
            axis_labels_3d = ["PCA 1", "PCA 2", "PCA 3"]
        elif X_scaled.shape[1] == 3:
            X_3d = X_scaled[:, :3]
            axis_labels_3d = selected[:3]
        else:
            X_3d = np.column_stack([X_2d, np.zeros(len(X_2d))])
            axis_labels_3d = [axis_labels[0], axis_labels[1], target_column or "Depth"]

        s_idx = max(0, min(len(X_raw_sub) - 1, int(sample_index))) if len(X_raw_sub) > 0 else 0
        raw_row = X_raw_sub.iloc[s_idx].to_dict() if len(X_raw_sub) > 0 else {}
        mean_vals = scaler.mean_[:2]
        std_vals = scaler.scale_[:2]

        if "cluster" in mode:
            return cls._run_clustering(X_2d, X_3d, algorithm, params, axis_labels, axis_labels_3d, pca_used, selected, query_point=query_point, custom_points=custom_points, raw_row=raw_row, mean_vals=mean_vals, std_vals=std_vals, sample_index=s_idx)
        elif "regress" in mode:
            if not target_column or target_column not in df_sub.columns:
                raise ValueError("Regression requires a numeric target column.")
            y_raw = pd.to_numeric(df_sub[target_column], errors="coerce").fillna(0.0).values
            return cls._run_regression(X_2d, X_3d, y_raw, algorithm, params, axis_labels, axis_labels_3d, pca_used, selected, target_column, query_point=query_point, custom_points=custom_points, raw_row=raw_row, mean_vals=mean_vals, std_vals=std_vals, sample_index=s_idx)
        else:
            if not target_column or target_column not in df_sub.columns:
                raise ValueError("Classification requires a target column.")
            y_series = df_sub[target_column].astype(str)
            le = LabelEncoder()
            y_enc = le.fit_transform(y_series)
            return cls._run_classification(
                X_2d, X_3d, y_enc, le.classes_.tolist(), algorithm, params, axis_labels, axis_labels_3d, pca_used, selected, target_column,
                query_point=query_point, custom_points=custom_points, raw_row=raw_row, mean_vals=mean_vals, std_vals=std_vals, sample_index=s_idx
            )

    @classmethod
    def _build_classifier(cls, algorithm: str, params: Dict[str, Any], n_classes: int):
        name = algorithm.lower()
        max_depth = int(params.get("max_depth", 4))
        n_est = int(params.get("n_estimators", 50))
        c_val = float(params.get("C", 1.0))
        kernel = str(params.get("kernel", "rbf"))
        k_val = int(params.get("n_neighbors", 5))
        lr = float(params.get("learning_rate", 0.1))

        if "logistic" in name:
            return LogisticRegression(C=c_val, max_iter=500, random_state=42)
        if "decision tree" in name:
            return DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        if "random forest" in name:
            return RandomForestClassifier(n_estimators=n_est, max_depth=max_depth, random_state=42)
        if "extra trees" in name:
            return ExtraTreesClassifier(n_estimators=n_est, max_depth=max_depth, random_state=42)
        if "gradient boosting" in name:
            return GradientBoostingClassifier(n_estimators=n_est, learning_rate=lr, max_depth=min(5, max_depth), random_state=42)
        if "xgboost" in name and HAS_XGBOOST:
            return XGBClassifier(n_estimators=n_est, learning_rate=lr, max_depth=max_depth, eval_metric="logloss", verbosity=0, random_state=42)
        if "lightgbm" in name and HAS_LIGHTGBM:
            return LGBMClassifier(n_estimators=n_est, learning_rate=lr, max_depth=max_depth, verbose=-1, random_state=42)
        if "svm" in name:
            return SVC(C=c_val, kernel=kernel, probability=True, random_state=42)
        if "knn" in name:
            return KNeighborsClassifier(n_neighbors=max(1, min(20, k_val)))
        return LogisticRegression(C=c_val, max_iter=500, random_state=42)

    @classmethod
    def _run_classification(
        cls, X_2d, X_3d, y, class_names, algorithm, params, axis_labels, axis_labels_3d, pca_used, selected, target_col,
        query_point=None, custom_points=None, raw_row=None, mean_vals=None, std_vals=None, sample_index=0
    ) -> Dict[str, Any]:
        if custom_points:
            X_2d = np.array([[p["x2d"], p["y2d"]] for p in custom_points], dtype=float)
            y = np.array([int(p["label"]) for p in custom_points], dtype=int)
            X_3d = np.column_stack([X_2d, np.zeros(len(X_2d))])

        split_pct = float(params.get("train_split", 0.8))
        threshold = float(params.get("threshold", 0.5))
        strat = y if len(np.unique(y)) > 1 and np.min(np.bincount(y)) >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X_2d, y, test_size=round(1.0 - split_pct, 2), random_state=42, stratify=strat
        )

        model = cls._build_classifier(algorithm, params, len(class_names))
        model.fit(X_train, y_train)

        y_train_pred = model.predict(X_train)
        if len(class_names) == 2 and hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)[:, 1]
            y_test_pred = (probs >= threshold).astype(int)
            all_probs = model.predict_proba(X_2d)[:, 1].tolist()
        else:
            y_test_pred = model.predict(X_test)
            all_probs = model.predict(X_2d).astype(float).tolist()

        # Decision boundary grid (24x24 for fast JSON rendering)
        x_min, x_max = float(X_2d[:, 0].min() - 0.5), float(X_2d[:, 0].max() + 0.5)
        y_min, y_max = float(X_2d[:, 1].min() - 0.5), float(X_2d[:, 1].max() + 0.5)
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 24), np.linspace(y_min, y_max, 24))
        grid_pts = np.c_[xx.ravel(), yy.ravel()]
        if len(class_names) == 2 and hasattr(model, "predict_proba"):
            prob_grid = model.predict_proba(grid_pts)[:, 1]
            grid_z = (prob_grid >= threshold).astype(int).reshape(xx.shape).tolist()
            prob_grid_list = prob_grid.reshape(xx.shape).tolist()
        else:
            preds_g = model.predict(grid_pts)
            grid_z = preds_g.reshape(xx.shape).tolist()
            prob_grid_list = (preds_g / max(1, len(class_names) - 1)).reshape(xx.shape).tolist()

        # Optional tree rules or support vectors
        extra: Dict[str, Any] = {}
        if hasattr(model, "support_"):
            extra["support_vectors"] = X_train[model.support_].tolist()[:30]
        if isinstance(model, DecisionTreeClassifier):
            extra["tree_rules"] = export_text(model, feature_names=axis_labels[:2])

        train_acc = round(float(accuracy_score(y_train, y_train_pred)), 4)
        test_acc = round(float(accuracy_score(y_test, y_test_pred)), 4)

        query_result = None
        if query_point is not None and len(query_point) == 2:
            qp = np.array([query_point], dtype=float)
            q_prob = float(model.predict_proba(qp)[0, 1]) if (len(class_names) == 2 and hasattr(model, "predict_proba")) else None
            q_pred_idx = int((q_prob >= threshold) if q_prob is not None else model.predict(qp)[0])
            q_neighbors = []
            if "knn" in algorithm.lower():
                dists = np.linalg.norm(X_2d - qp[0], axis=1)
                k = max(1, min(int(params.get("n_neighbors", 5)), len(X_2d)))
                nn_idx = np.argsort(dists)[:k]
                q_neighbors = [{"x2d": float(X_2d[i, 0]), "y2d": float(X_2d[i, 1]), "label": int(y[i]), "dist": round(float(dists[i]), 3)} for i in nn_idx]
            query_result = {
                "x2d": float(query_point[0]),
                "y2d": float(query_point[1]),
                "predicted_label": class_names[q_pred_idx] if q_pred_idx < len(class_names) else str(q_pred_idx),
                "probability": round(q_prob, 3) if q_prob is not None else None,
                "neighbors": q_neighbors,
            }

        return {
            "mode": "classification",
            "algorithm": algorithm,
            "pca_used": pca_used,
            "axis_labels": axis_labels,
            "axis_labels_3d": axis_labels_3d,
            "class_names": class_names,
            "bounds": {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max},
            "points": [
                {
                    "x": float(X_3d[i, 0]),
                    "y": float(X_3d[i, 1]),
                    "z": float(X_3d[i, 2]) if np.any(X_3d[:, 2] != 0) else float(all_probs[i] * 2 - 1),
                    "x2d": float(X_2d[i, 0]),
                    "y2d": float(X_2d[i, 1]),
                    "prob": float(all_probs[i]),
                    "label": int(y[i]),
                }
                for i in range(len(X_2d))
            ],
            "grid": grid_z,
            "prob_grid": prob_grid_list,
            "extra": extra,
            "query_result": query_result,
            "train_metrics": {"accuracy": train_acc},
            "test_metrics": {
                "accuracy": test_acc,
                "precision": round(float(precision_score(y_test, y_test_pred, average="weighted", zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_test_pred, average="weighted", zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0)), 4),
                "confusion_matrix": confusion_matrix(y_test, y_test_pred).tolist(),
            },
            "math_walkthrough": cls._build_math_walkthrough(
                "classification", algorithm, model,
                X_2d[min(sample_index, len(X_2d) - 1)],
                y[min(sample_index, len(y) - 1)],
                all_probs[min(sample_index, len(all_probs) - 1)],
                selected, axis_labels, class_names, params,
                raw_row=raw_row, mean_vals=mean_vals, std_vals=std_vals,
                sample_index=min(sample_index, len(X_2d) - 1), sample_count=len(X_2d)
            ),
            "experiment_context": {
                "target": target_col,
                "features": selected,
                "params": params,
                "overfitting_gap": round(train_acc - test_acc, 4),
            },
        }

    @classmethod
    def _build_regressor(cls, algorithm: str, params: Dict[str, Any]):
        name = algorithm.lower()
        max_depth = int(params.get("max_depth", 4))
        n_est = int(params.get("n_estimators", 50))
        alpha = float(params.get("alpha", 1.0))
        lr = float(params.get("learning_rate", 0.1))

        if "ridge" in name:
            return Ridge(alpha=alpha, random_state=42)
        if "lasso" in name:
            return Lasso(alpha=alpha, random_state=42)
        if "decision tree" in name:
            return DecisionTreeRegressor(max_depth=max_depth, random_state=42)
        if "random forest" in name:
            return RandomForestRegressor(n_estimators=n_est, max_depth=max_depth, random_state=42)
        if "gradient boosting" in name:
            return GradientBoostingRegressor(n_estimators=n_est, learning_rate=lr, max_depth=min(5, max_depth), random_state=42)
        if "xgboost" in name and HAS_XGBOOST:
            return XGBRegressor(n_estimators=n_est, learning_rate=lr, max_depth=max_depth, verbosity=0, random_state=42)
        if "lightgbm" in name and HAS_LIGHTGBM:
            return LGBMRegressor(n_estimators=n_est, learning_rate=lr, max_depth=max_depth, verbose=-1, random_state=42)
        return LinearRegression()

    @classmethod
    def _run_regression(
        cls, X_2d, X_3d, y, algorithm, params, axis_labels, axis_labels_3d, pca_used, selected, target_col,
        query_point=None, custom_points=None, raw_row=None, mean_vals=None, std_vals=None, sample_index=0
    ) -> Dict[str, Any]:
        if custom_points:
            X_2d = np.array([[p["x"], p.get("y", 0.0)] for p in custom_points], dtype=float)
            y = np.array([float(p["y_actual"]) for p in custom_points], dtype=float)

        split_pct = float(params.get("train_split", 0.8))
        X_train, X_test, y_train, y_test = train_test_split(
            X_2d, y, test_size=round(1.0 - split_pct, 2), random_state=42
        )
        model = cls._build_regressor(algorithm, params)
        model.fit(X_train, y_train)
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        y_all_pred = model.predict(X_2d)

        # 3D regression surface over (x, y) grid
        x_min, x_max = float(X_2d[:, 0].min() - 0.3), float(X_2d[:, 0].max() + 0.3)
        y_min, y_max = float(X_2d[:, 1].min() - 0.3), float(X_2d[:, 1].max() + 0.3)
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 12), np.linspace(y_min, y_max, 12))
        surface_z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape).tolist()

        # Sort along primary axis for smooth fitted curve
        order = np.argsort(X_2d[:, 0])
        curve = [{"x": float(X_2d[i, 0]), "y_pred": float(y_all_pred[i])} for i in order[::max(1, len(order) // 40)]]

        train_r2 = round(float(r2_score(y_train, y_train_pred)), 4)
        test_r2 = round(float(r2_score(y_test, y_test_pred)), 4)
        mse = float(mean_squared_error(y_test, y_test_pred))

        query_result = None
        if query_point is not None and len(query_point) == 2:
            qp = np.array([query_point], dtype=float)
            q_pred = float(model.predict(qp)[0])
            query_result = {"x": float(query_point[0]), "y": float(query_point[1]), "predicted_value": round(q_pred, 3)}

        return {
            "mode": "regression",
            "algorithm": algorithm,
            "pca_used": pca_used,
            "axis_labels": [axis_labels[0], target_col],
            "axis_labels_3d": [axis_labels[0], axis_labels[1], target_col],
            "bounds": {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max},
            "surface_z": surface_z,
            "points": [
                {
                    "x": float(X_2d[i, 0]),
                    "y": float(X_2d[i, 1]),
                    "y_actual": float(y[i]),
                    "y_pred": float(y_all_pred[i]),
                    "residual": float(y[i] - y_all_pred[i]),
                }
                for i in range(len(X_2d))
            ],
            "curve": curve,
            "query_result": query_result,
            "train_metrics": {"r2": train_r2},
            "test_metrics": {
                "r2": test_r2,
                "mae": round(float(mean_absolute_error(y_test, y_test_pred)), 4),
                "mse": round(mse, 4),
                "rmse": round(float(np.sqrt(mse)), 4),
            },
            "math_walkthrough": cls._build_math_walkthrough(
                "regression", algorithm, model,
                X_2d[min(sample_index, len(X_2d) - 1)],
                y[min(sample_index, len(y) - 1)],
                y_all_pred[min(sample_index, len(y_all_pred) - 1)],
                selected, axis_labels, [], params,
                raw_row=raw_row, mean_vals=mean_vals, std_vals=std_vals,
                sample_index=min(sample_index, len(X_2d) - 1), sample_count=len(X_2d)
            ),
            "experiment_context": {
                "target": target_col,
                "features": selected,
                "params": params,
                "overfitting_gap": round(train_r2 - test_r2, 4),
            },
        }

    @classmethod
    def _run_clustering(
        cls, X_2d, X_3d, algorithm, params, axis_labels, axis_labels_3d, pca_used, selected,
        query_point=None, custom_points=None, raw_row=None, mean_vals=None, std_vals=None, sample_index=0
    ) -> Dict[str, Any]:
        if custom_points:
            X_2d = np.array([[p["x"], p["y"]] for p in custom_points], dtype=float)
            X_3d = np.column_stack([X_2d, np.zeros(len(X_2d))])

        name = algorithm.lower()
        k = int(params.get("n_clusters", 3))
        eps = float(params.get("eps", 0.5))
        min_samples = int(params.get("min_samples", 5))

        centroids = []
        centroids_3d = []
        step_history = []
        if "dbscan" in name:
            model = DBSCAN(eps=eps, min_samples=min_samples)
            labels = model.fit_predict(X_2d)
        elif "agglomerative" in name:
            model = AgglomerativeClustering(n_clusters=max(2, min(8, k)))
            labels = model.fit_predict(X_2d)
        else:
            n_k = max(2, min(8, k))
            # Capture real step-by-step K-Means iterations (1, 2, 3, final)
            for max_it in (1, 2, 3):
                km_step = KMeans(n_clusters=n_k, init="random", n_init=1, max_iter=max_it, random_state=42)
                step_lbls = km_step.fit_predict(X_2d)
                step_history.append({
                    "step": max_it,
                    "centroids": km_step.cluster_centers_.tolist(),
                    "labels": [int(v) for v in step_lbls],
                })
            model = KMeans(n_clusters=n_k, random_state=42, n_init=10)
            labels = model.fit_predict(X_2d)
            centroids = model.cluster_centers_.tolist()
            for cid in range(len(centroids)):
                mask = (labels == cid)
                cz = float(X_3d[mask, 2].mean()) if np.any(mask) else 0.0
                centroids_3d.append([centroids[cid][0], centroids[cid][1], cz])

        unique_clusters = set(labels) - {-1}
        n_clusters_found = len(unique_clusters)
        sil = None
        db_idx = None
        if n_clusters_found >= 2 and n_clusters_found < len(X_2d):
            sil = round(float(silhouette_score(X_2d, labels)), 4)
            db_idx = round(float(davies_bouldin_score(X_2d, labels)), 4)

        noise_count = int(np.sum(labels == -1))

        return {
            "mode": "clustering",
            "algorithm": algorithm,
            "pca_used": pca_used,
            "axis_labels": axis_labels,
            "axis_labels_3d": axis_labels_3d,
            "points": [
                {"x": float(X_3d[i, 0]), "y": float(X_3d[i, 1]), "z": float(X_3d[i, 2]), "cluster": int(labels[i])}
                for i in range(len(X_2d))
            ],
            "centroids": centroids,
            "centroids_3d": centroids_3d,
            "step_history": step_history,
            "train_metrics": {"n_clusters": n_clusters_found, "noise_points": noise_count},
            "test_metrics": {"silhouette": sil, "davies_bouldin": db_idx, "n_clusters": n_clusters_found, "noise_points": noise_count},
            "math_walkthrough": cls._build_math_walkthrough(
                "clustering", algorithm, model,
                X_2d[min(sample_index, len(X_2d) - 1)],
                int(labels[min(sample_index, len(labels) - 1)]),
                int(labels[min(sample_index, len(labels) - 1)]),
                selected, axis_labels, [], params,
                centroids=centroids, raw_row=raw_row, mean_vals=mean_vals, std_vals=std_vals,
                sample_index=min(sample_index, len(X_2d) - 1), sample_count=len(X_2d)
            ),
            "experiment_context": {
                "target": None,
                "features": selected,
                "params": params,
            },
        }

    @classmethod
    def _build_math_walkthrough(
        cls,
        mode: str,
        algorithm: str,
        model: Any,
        x_sample: np.ndarray,
        y_actual: Any,
        y_pred: Any,
        selected_cols: List[str],
        axis_labels: List[str],
        class_names: List[str],
        params: Dict[str, Any],
        centroids: Optional[List[List[float]]] = None,
        raw_row: Optional[Dict[str, Any]] = None,
        mean_vals: Optional[np.ndarray] = None,
        std_vals: Optional[np.ndarray] = None,
        sample_index: int = 0,
        sample_count: int = 1,
    ) -> Dict[str, Any]:
        """Builds a deep, simple-terms mathematical derivation for the selected sample row from the uploaded dataset."""
        name = algorithm.lower()
        row_label = f"Row #{sample_index + 1}"
        x1, x2 = round(float(x_sample[0]), 3), round(float(x_sample[1]), 3)
        f1, f2 = axis_labels[0], axis_labels[1]
        steps: List[str] = []
        formula = ""
        formula_explanation = ""
        applied_formula = ""
        calculated_value = ""

        # Step 1: Show how raw uploaded values are standardized
        if raw_row and mean_vals is not None and std_vals is not None and len(selected_cols) >= 1:
            c1 = selected_cols[0]
            raw1 = round(float(raw_row.get(c1, 0.0)), 2)
            m1 = round(float(mean_vals[0]), 2)
            s1 = round(float(std_vals[0]) if std_vals[0] != 0 else 1.0, 2)
            z_norm = round((raw1 - m1) / s1, 3)
            steps.append(
                f"Step 1 — Standardize {row_label}: Raw {c1} = {raw1}. Subtract column mean ({m1}) and divide by std dev ({s1}): "
                f"({raw1} - {m1}) / {s1} = {z_norm}. (Scaling puts all columns on the same 0-centered scale.)"
            )
        else:
            steps.append(f"Step 1 — Input Coordinates: {row_label} enters the model at {f1} = {x1}, {f2} = {x2}.")

        if mode == "classification":
            actual_lbl = class_names[int(y_actual)] if int(y_actual) < len(class_names) else str(y_actual)
            thresh = float(params.get("threshold", 0.5))
            if "logistic" in name and hasattr(model, "coef_"):
                w1 = round(float(model.coef_[0][0]), 3)
                w2 = round(float(model.coef_[0][1]), 3) if model.coef_.shape[1] > 1 else 0.0
                b = round(float(model.intercept_[0]), 3)
                z = round(w1 * x1 + w2 * x2 + b, 3)
                exp_neg = round(float(np.exp(-np.clip(z, -20, 20))), 4)
                prob = round(1.0 / (1.0 + exp_neg), 4)
                loss = round(-float(np.log(max(1e-6, prob if int(y_actual) == 1 else (1.0 - prob)))), 4)
                pred_lbl = class_names[1] if len(class_names) == 2 and prob >= thresh else class_names[0]
                formula = "z = w₁x₁ + w₂x₂ + b  →  σ(z) = 1 / (1 + e⁻ᶻ)  →  LogLoss = -log(p)"
                formula_explanation = "Multiply each input feature by its learned weight, add bias b, then squash into a 0–1 probability with Sigmoid σ(z)."
                applied_formula = f"z = ({w1} × {x1}) + ({w2} × {x2}) + ({b}) = {z}  →  σ({z}) = 1 / (1 + e⁻({z})) = {prob}"
                calculated_value = f"{round(prob * 100, 1)}% → {pred_lbl} (Actual: {actual_lbl})"
                steps.extend([
                    f"Step 2 — Weighted Sum (Linear Score): z = ({w1} × {x1}) + ({w2} × {x2}) + ({b}) = {z}.",
                    f"Step 3 — Sigmoid Probability: e^(-{z}) = {exp_neg}, so σ({z}) = 1 / (1 + {exp_neg}) = {prob} ({round(prob * 100, 1)}% probability).",
                    f"Step 4 — Decision & Verification: Compare {prob} ≥ threshold ({thresh}) → Predicted: {pred_lbl} vs Actual: {actual_lbl}. Log-Loss error on this row = {loss}.",
                ])
            elif "knn" in name:
                k = int(params.get("n_neighbors", 5))
                p_val = round(float(y_pred), 3)
                formula = "d = √[(x₁ - x₁')² + (x₂ - x₂')²]  →  Majority Vote of K nearest neighbors"
                formula_explanation = "Measures straight-line Euclidean distance from this row to all training rows, picks the K closest neighbors, and takes their majority vote."
                applied_formula = f"d = √[(x₁ - {x1})² + (x₂ - {x2})²] across K = {k} nearest neighbors → Vote Probability = {p_val}"
                calculated_value = f"Prob = {p_val} (Actual: {actual_lbl})"
                steps.extend([
                    f"Step 2 — Distance Calculation: Compute Euclidean distance √[(x₁ - {x1})² + (x₂ - {x2})²] from {row_label} to every training row.",
                    f"Step 3 — Neighbor Selection: Sort distances smallest-to-largest and pick the top K = {k} closest rows.",
                    f"Step 4 — Majority Vote & Check: Count the class labels of those {k} neighbors → Predicted class matches probability {p_val} (Actual: {actual_lbl}).",
                ])
            elif "svm" in name:
                c_val = params.get("C", 1.0)
                kern = params.get("kernel", "rbf")
                p_val = round(float(y_pred), 3)
                formula = "f(x) = Σ αᵢ yᵢ K(xᵢ, x) + b  |  Margin width = 2 / ||w||"
                formula_explanation = "Transforms (x₁, x₂) with a kernel function and measures how far the point sits from the maximum-margin separating boundary."
                applied_formula = f"f({x1}, {x2}) using '{kern}' kernel (C={c_val}) → Probability = {p_val}"
                calculated_value = f"Prob = {p_val} (Actual: {actual_lbl})"
                steps.extend([
                    f"Step 2 — Kernel Mapping: Project ({x1}, {x2}) using '{kern}' kernel with penalty C = {c_val}.",
                    f"Step 3 — Margin Distance: Compute signed distance f(x) from the separating hyperplane (farther = higher confidence).",
                    f"Step 4 — Verification: Probability = {p_val} → Actual class: {actual_lbl}.",
                ])
            else:
                depth = params.get("max_depth", 4)
                p_val = round(float(y_pred), 3)
                formula = "Gini(node) = 1 - Σ pᵢ²  →  Leaf class proportion = P(y=1 | x₁, x₂)"
                formula_explanation = "Routes the input features through True/False threshold splits that minimize Gini impurity, then outputs the winning leaf's class proportion."
                applied_formula = f"Route ({f1}={x1}, {f2}={x2}) through depth-{depth} splits → Leaf P(y=1) = {p_val}"
                calculated_value = f"Prob = {p_val} (Actual: {actual_lbl})"
                steps.extend([
                    f"Step 2 — Impurity Splitting: At each node (up to depth {depth}), the tree tests thresholds like ({f1} ≤ t) to minimize Gini impurity 1 - Σ pᵢ².",
                    f"Step 3 — Tree Traversal: {row_label} ({x1}, {x2}) follows True/False branches down to a terminal leaf.",
                    f"Step 4 — Leaf Output: Leaf class proportion = {p_val} (Actual class: {actual_lbl}).",
                ])
        elif mode == "regression":
            actual_v = round(float(y_actual), 2)
            pred_v = round(float(y_pred), 2)
            err = round(actual_v - pred_v, 2)
            sq_err = round(err ** 2, 2)
            if hasattr(model, "coef_"):
                w1 = round(float(model.coef_[0]), 2)
                w2 = round(float(model.coef_[1]), 2) if len(model.coef_) > 1 else 0.0
                b = round(float(model.intercept_), 2)
                formula = "ŷ = w₁x₁ + w₂x₂ + b  |  Residual = y - ŷ  |  Squared Error = (y - ŷ)²"
                formula_explanation = "Multiplies each input feature by its learned slope weight, adds intercept b to predict ŷ, then checks the error (y - ŷ)."
                applied_formula = f"ŷ = ({w1} × {x1}) + ({w2} × {x2}) + ({b}) = {pred_v}  |  Error = {actual_v} - {pred_v} = {err}"
                calculated_value = f"ŷ = {pred_v} (Actual: {actual_v})"
                steps.extend([
                    f"Step 2 — Linear Prediction: ŷ = ({w1} × {x1}) + ({w2} × {x2}) + {b} = {pred_v}.",
                    f"Step 3 — Residual Error: Actual ({actual_v}) - Predicted ({pred_v}) = {err}.",
                    f"Step 4 — Squared Loss Check: ({err})² = {sq_err}. The model minimizes the average of this squared error across all rows (MSE).",
                ])
            elif hasattr(model, "estimators_"):
                # Show real tree/boosting ensemble arithmetic on this exact row!
                x_arr = np.array([[float(x_sample[0]), float(x_sample[1])]])
                est_list = model.estimators_
                if isinstance(est_list, np.ndarray):
                    est_list = est_list.ravel().tolist()
                sample_preds = [round(float(e.predict(x_arr)[0]), 2) for e in est_list[:3]]
                if "gradient" in name or "boost" in name:
                    lr = float(params.get("learning_rate", 0.1))
                    formula = "ŷ = Base + lr × Σ Treeₖ(x₁, x₂)  |  Residual = y - ŷ"
                    formula_explanation = "Starts from a base average, then adds small corrections from each sequential tree using the input features (x₁, x₂)."
                    applied_formula = f"Input ({f1}={x1}, {f2}={x2}) → Base + {lr} × [({sample_preds[0]}) + ... ({len(est_list)} trees)] = {pred_v}"
                else:
                    formula = "ŷ = (1/N) × Σ Treeₖ(x₁, x₂)  |  Residual = y - ŷ"
                    formula_explanation = "Passes (x₁, x₂) through every decision tree in the forest and averages their predictions."
                    applied_formula = f"Input ({f1}={x1}, {f2}={x2}) → Mean of {len(est_list)} trees [{', '.join(str(v) for v in sample_preds)}, ...] = {pred_v}"
                calculated_value = f"ŷ = {pred_v} (Actual: {actual_v})"
                steps.extend([
                    f"Step 2 — Ensemble Evaluation: Input ({x1}, {x2}) runs through {len(est_list)} trees (first 3 outputs: {sample_preds}) → combined ŷ = {pred_v}.",
                    f"Step 3 — Residual Error: Actual ({actual_v}) - Predicted ({pred_v}) = {err}.",
                    f"Step 4 — Squared Loss Check: ({err})² = {sq_err} (lower squared error = better R² fit).",
                ])
            else:
                formula = "ŷ = Base + lr × Σ LeafWeightₖ(x₁, x₂)  |  Residual = y - ŷ"
                formula_explanation = "Routes the input features (x₁, x₂) through tree splits into a leaf region and computes the predicted value ŷ."
                applied_formula = f"f({f1}={x1}, {f2}={x2}) = {pred_v}  |  Residual = {actual_v} - {pred_v} = {err}"
                calculated_value = f"ŷ = {pred_v} (Actual: {actual_v})"
                steps.extend([
                    f"Step 2 — Region / Tree Prediction: {row_label} ({x1}, {x2}) lands in a leaf region predicting ŷ = {pred_v}.",
                    f"Step 3 — Residual Error: Actual ({actual_v}) - Predicted ({pred_v}) = {err}.",
                    f"Step 4 — Squared Loss Check: ({err})² = {sq_err} (lower squared error = better R² fit).",
                ])
        else:
            if centroids:
                dists = [round(float(np.hypot(x1 - c[0], x2 - c[1])), 3) for c in centroids[:4]]
                best_d = min(dists)
                c0 = centroids[int(y_pred)] if int(y_pred) < len(centroids) else centroids[0]
                formula = "d(x, μₖ) = √[(x₁ - μₖ₁)² + (x₂ - μₖ₂)²]  →  Assign min(d)"
                formula_explanation = "Computes Euclidean distance from your input point (x₁, x₂) to each cluster center μₖ and assigns it to the closest center."
                applied_formula = f"d = √[({x1} - {round(c0[0], 3)})² + ({x2} - {round(c0[1], 3)})²] = {best_d} (smallest of {dists})"
                calculated_value = f"Cluster {y_pred} (distance = {best_d})"
                steps.extend([
                    f"Step 2 — Measure Distances to Centroids: {', '.join(f'Cluster {i}: {d}' for i, d in enumerate(dists))}.",
                    f"Step 3 — Nearest Centroid Assignment: Smallest distance is {best_d} → {row_label} belongs to Cluster {y_pred}.",
                    f"Step 4 — Centroid Update Rule: Each centroid μₖ moves to the arithmetic mean of all points assigned to it.",
                ])
            else:
                eps = params.get("eps", 0.5)
                ms = params.get("min_samples", 5)
                formula = "N_ε(x) = { q ∈ D | dist(x, q) ≤ ε }  →  Core if |N_ε(x)| ≥ min_samples"
                formula_explanation = "Checks how many neighboring rows fall within radius ε of (x₁, x₂). If at least min_samples neighbors exist, it forms a dense cluster."
                applied_formula = f"N_ε({x1}, {x2}) with ε = {eps}, min_samples = {ms} → Assigned Cluster = {y_pred}"
                calculated_value = f"Cluster {y_pred}"
                steps.extend([
                    f"Step 2 — Neighborhood Radius: Draw a circle of radius ε = {eps} around ({x1}, {x2}).",
                    f"Step 3 — Density Check: If at least {ms} points fall inside, it's a Core Point; otherwise Border or Noise (-1).",
                    f"Step 4 — Result: {row_label} assigned label = {y_pred}.",
                ])

        return {
            "sample_index": sample_index,
            "sample_count": sample_count,
            "raw_row": {
                k: (round(float(v), 3) if isinstance(v, (int, float, np.number)) else str(v))
                for k, v in (raw_row or {}).items()
            },
            "sample_inputs": {f1: x1, f2: x2},
            "formula": formula,
            "formula_explanation": formula_explanation,
            "applied_formula": applied_formula,
            "calculated_value": calculated_value,
            "steps": steps,
        }
