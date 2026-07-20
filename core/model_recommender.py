"""
Model Recommendation Engine for SenseML.
Recommends suitable ML algorithms based on inferred task type, dataset size,
feature composition, and quality characteristics.  Each recommendation includes
a suitability score, advantages, disadvantages, and a dataset-specific rationale.
"""

from typing import Dict, List, Any, Optional


# ---------------------------------------------------------------------------
# Algorithm Knowledge Base
# ---------------------------------------------------------------------------
# Each entry is keyed by task type and contains a list of candidate algorithms.
# Fields per algorithm: name, family, advantages, disadvantages,
# base_score (before dataset-specific adjustments).

_CLASSIFICATION_ALGORITHMS = [
    {
        'name': 'Random Forest',
        'family': 'Ensemble (Bagging)',
        'advantages': [
            'Handles mixed feature types natively.',
            'Robust to outliers and missing values.',
            'Provides feature importance rankings.',
            'Low risk of overfitting with proper tuning.',
        ],
        'disadvantages': [
            'Slower prediction on very large datasets.',
            'Less interpretable than single decision trees.',
        ],
        'base_score': 88,
    },
    {
        'name': 'XGBoost',
        'family': 'Ensemble (Boosting)',
        'advantages': [
            'State-of-the-art performance on tabular data.',
            'Built-in regularisation prevents overfitting.',
            'Handles missing values internally.',
            'Efficient parallel training.',
        ],
        'disadvantages': [
            'Requires careful hyperparameter tuning.',
            'Can overfit on very small datasets.',
        ],
        'base_score': 90,
    },
    {
        'name': 'LightGBM',
        'family': 'Ensemble (Boosting)',
        'advantages': [
            'Extremely fast training on large datasets.',
            'Histogram-based splitting is memory efficient.',
            'Handles categorical features natively.',
            'Leaf-wise growth reaches lower loss.',
        ],
        'disadvantages': [
            'Prone to overfitting on small datasets (< 1,000 rows).',
            'Requires tuning of num_leaves and learning_rate.',
        ],
        'base_score': 87,
    },
    {
        'name': 'CatBoost',
        'family': 'Ensemble (Boosting)',
        'advantages': [
            'Best-in-class handling of categorical features (ordered target encoding).',
            'Symmetric tree structure reduces prediction latency.',
            'Minimal preprocessing required.',
        ],
        'disadvantages': [
            'Slower training than LightGBM on large datasets.',
            'Larger model files.',
        ],
        'base_score': 86,
    },
    {
        'name': 'Logistic Regression',
        'family': 'Linear Model',
        'advantages': [
            'Highly interpretable coefficients.',
            'Very fast to train and predict.',
            'Works well when features are linearly separable.',
            'Outputs calibrated probabilities.',
        ],
        'disadvantages': [
            'Cannot capture non-linear relationships.',
            'Performance degrades with high-dimensional categorical features.',
        ],
        'base_score': 72,
    },
    {
        'name': 'Support Vector Machine (SVM)',
        'family': 'Kernel Method',
        'advantages': [
            'Effective in high-dimensional spaces.',
            'Works well with clear class separation margins.',
            'Kernel trick enables non-linear boundaries.',
        ],
        'disadvantages': [
            'Slow on large datasets (O(n^2) to O(n^3) complexity).',
            'Requires feature scaling.',
            'Difficult to interpret.',
        ],
        'base_score': 68,
    },
    {
        'name': 'K-Nearest Neighbors (KNN)',
        'family': 'Instance-Based',
        'advantages': [
            'No training phase; lazy learner.',
            'Simple and intuitive.',
            'Naturally handles multi-class problems.',
        ],
        'disadvantages': [
            'Very slow on large datasets (distance computation).',
            'Sensitive to irrelevant features and scaling.',
            'Struggles with high-dimensional data (curse of dimensionality).',
        ],
        'base_score': 58,
    },
]

_REGRESSION_ALGORITHMS = [
    {
        'name': 'Random Forest Regressor',
        'family': 'Ensemble (Bagging)',
        'advantages': [
            'Handles non-linear relationships well.',
            'Robust to outliers.',
            'Provides feature importance.',
        ],
        'disadvantages': [
            'Cannot extrapolate beyond training range.',
            'Larger memory footprint.',
        ],
        'base_score': 85,
    },
    {
        'name': 'XGBoost Regressor',
        'family': 'Ensemble (Boosting)',
        'advantages': [
            'Top-tier performance on structured / tabular data.',
            'Handles missing values natively.',
            'Strong regularisation.',
        ],
        'disadvantages': [
            'Requires hyperparameter tuning.',
            'Cannot extrapolate.',
        ],
        'base_score': 88,
    },
    {
        'name': 'CatBoost Regressor',
        'family': 'Ensemble (Boosting)',
        'advantages': [
            'Excellent with mixed feature types.',
            'Handles categorical features without pre-encoding.',
            'Robust default hyperparameters.',
        ],
        'disadvantages': [
            'Slower than LightGBM.',
            'Less community support than XGBoost.',
        ],
        'base_score': 84,
    },
    {
        'name': 'Linear Regression',
        'family': 'Linear Model',
        'advantages': [
            'Fully interpretable coefficients.',
            'Extremely fast to train.',
            'Works well when linear assumptions hold.',
        ],
        'disadvantages': [
            'Assumes linearity between features and target.',
            'Sensitive to multicollinearity and outliers.',
        ],
        'base_score': 70,
    },
]

_CLUSTERING_ALGORITHMS = [
    {
        'name': 'KMeans',
        'family': 'Centroid-Based',
        'advantages': [
            'Fast and scalable.',
            'Simple to implement and interpret.',
            'Works well with spherical clusters.',
        ],
        'disadvantages': [
            'Requires specifying number of clusters (k).',
            'Sensitive to outliers.',
            'Assumes clusters are convex and isotropic.',
        ],
        'base_score': 82,
    },
    {
        'name': 'DBSCAN',
        'family': 'Density-Based',
        'advantages': [
            'Discovers clusters of arbitrary shapes.',
            'Does not require pre-specifying k.',
            'Identifies noise / outlier points.',
        ],
        'disadvantages': [
            'Sensitive to eps and min_samples parameters.',
            'Struggles with varying density clusters.',
        ],
        'base_score': 75,
    },
    {
        'name': 'Hierarchical (Agglomerative)',
        'family': 'Hierarchical',
        'advantages': [
            'No need to pre-specify k.',
            'Produces a dendrogram for visual analysis.',
            'Handles non-spherical clusters.',
        ],
        'disadvantages': [
            'O(n^3) time complexity — slow for large datasets.',
            'Sensitive to noise.',
        ],
        'base_score': 70,
    },
]

_TIMESERIES_ALGORITHMS = [
    {
        'name': 'Prophet',
        'family': 'Additive Decomposition',
        'advantages': [
            'Handles seasonality and holidays automatically.',
            'Robust to missing data and outliers.',
            'Intuitive parameter tuning.',
        ],
        'disadvantages': [
            'Less accurate for short series.',
            'External dependency (Meta Prophet).',
        ],
        'base_score': 78,
    },
    {
        'name': 'ARIMA',
        'family': 'Statistical',
        'advantages': [
            'Well-understood theoretical foundation.',
            'Good for univariate time series.',
            'Interpretable parameters (p, d, q).',
        ],
        'disadvantages': [
            'Requires stationary data or differencing.',
            'Cannot handle multiple seasonalities easily.',
            'Manual order selection (ACF/PACF analysis).',
        ],
        'base_score': 72,
    },
]

_ANOMALY_ALGORITHMS = [
    {
        'name': 'Isolation Forest',
        'family': 'Ensemble',
        'advantages': [
            'Scales well to large datasets.',
            'Handles high-dimensional data.',
            'No distributional assumptions.',
        ],
        'disadvantages': [
            'Contamination parameter requires domain knowledge.',
            'Less effective when anomalies form clusters.',
        ],
        'base_score': 82,
    },
    {
        'name': 'One-Class SVM',
        'family': 'Kernel Method',
        'advantages': [
            'Works well in high-dimensional spaces.',
            'Effective with small datasets.',
            'Flexible kernel choice.',
        ],
        'disadvantages': [
            'Slow on large datasets.',
            'Sensitive to kernel and nu parameters.',
            'Requires feature scaling.',
        ],
        'base_score': 70,
    },
]


class ModelRecommender:
    """Recommends ML algorithms with suitability scores and dataset-specific explanations."""

    @classmethod
    def recommend_models(
        cls,
        task_inference: Dict[str, Any],
        profile: Dict[str, Any],
        quality: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Returns a ranked list of model recommendations.

        Each dict contains:
            - name, family
            - suitability_score (0-100)
            - advantages, disadvantages
            - dataset_rationale: why this model fits *this* dataset
            - star_rating: 1-5 based on score
        """
        if not task_inference.get('tasks'):
            return []

        primary_task = task_inference['tasks'][0]['task']
        candidates = cls._get_candidates(primary_task)
        num_rows = profile['dimensions']['rows']
        num_cols = profile['dimensions']['columns']
        num_numerical = profile['column_types_summary']['numerical_count']
        num_categorical = profile['column_types_summary']['categorical_count']
        quality_score = quality['quality_score']
        has_missing = any(fa['missing_percentage'] > 0 for fa in feature_analysis)
        has_outliers = quality['summary_stats'].get('total_outliers', 0) > 0
        high_cardinality_cats = sum(
            1 for fa in feature_analysis
            if fa['profiled_type'] == 'Categorical' and fa['unique_count'] > LOW_CARDINALITY_LIMIT
        )

        results: List[Dict[str, Any]] = []

        for algo in candidates:
            score = float(algo['base_score'])
            rationale_parts: List[str] = []

            # ----- Dataset-size adjustments -----
            if num_rows < 500:
                if algo['name'] in ('LightGBM', 'XGBoost', 'XGBoost Regressor'):
                    score -= 8
                    rationale_parts.append('Small dataset may cause boosting models to overfit.')
                if algo['name'] in ('KMeans', 'DBSCAN'):
                    score += 3
                    rationale_parts.append('Clustering methods work reasonably on small datasets.')
                if algo['name'] in ('Logistic Regression', 'Linear Regression'):
                    score += 5
                    rationale_parts.append('Linear models generalise better on small datasets.')
            elif num_rows > 50_000:
                if algo['name'] in ('Support Vector Machine (SVM)', 'One-Class SVM',
                                     'K-Nearest Neighbors (KNN)', 'Hierarchical (Agglomerative)'):
                    score -= 12
                    rationale_parts.append('Algorithm has high computational cost on large datasets.')
                if algo['name'] in ('LightGBM',):
                    score += 5
                    rationale_parts.append('LightGBM is optimised for large-scale data.')

            # ----- Feature composition adjustments -----
            if num_categorical > num_numerical:
                if algo['name'] in ('CatBoost', 'CatBoost Regressor'):
                    score += 6
                    rationale_parts.append('CatBoost natively handles the majority-categorical feature space.')
                if algo['name'] in ('Support Vector Machine (SVM)', 'K-Nearest Neighbors (KNN)', 'Linear Regression'):
                    score -= 5
                    rationale_parts.append('Requires extensive pre-encoding for categorical features.')

            if high_cardinality_cats > 0:
                if algo['name'] in ('CatBoost', 'CatBoost Regressor'):
                    score += 4
                    rationale_parts.append(f'{high_cardinality_cats} high-cardinality categoricals suit CatBoost\'s ordered encoding.')

            # ----- Missing value handling -----
            if has_missing:
                if algo['name'] in ('XGBoost', 'XGBoost Regressor', 'LightGBM', 'CatBoost', 'CatBoost Regressor'):
                    score += 3
                    rationale_parts.append('Handles missing values internally without separate imputation.')
                if algo['name'] in ('Logistic Regression', 'Linear Regression',
                                     'Support Vector Machine (SVM)', 'K-Nearest Neighbors (KNN)'):
                    score -= 3
                    rationale_parts.append('Requires complete data; imputation step needed.')

            # ----- Outlier sensitivity -----
            if has_outliers:
                if algo['name'] in ('Random Forest', 'Random Forest Regressor'):
                    score += 3
                    rationale_parts.append('Tree ensembles are inherently robust to outliers.')
                if algo['name'] in ('Linear Regression', 'Logistic Regression'):
                    score -= 4
                    rationale_parts.append('Outliers can heavily influence linear model coefficients.')
                if algo['name'] == 'KMeans':
                    score -= 5
                    rationale_parts.append('KMeans centroids are pulled by outliers.')
                if algo['name'] == 'DBSCAN':
                    score += 4
                    rationale_parts.append('DBSCAN classifies outliers as noise, making it robust.')

            # ----- Quality score -----
            if quality_score >= 85:
                rationale_parts.append('High dataset quality supports reliable model training.')
            elif quality_score < 50:
                score -= 5
                rationale_parts.append('Low dataset quality score; preprocessing improvements strongly recommended first.')

            # Clamp
            score = max(10.0, min(100.0, score))

            # Star rating
            if score >= 85:
                stars = 5
            elif score >= 70:
                stars = 4
            elif score >= 55:
                stars = 3
            elif score >= 40:
                stars = 2
            else:
                stars = 1

            results.append({
                'name': algo['name'],
                'family': algo['family'],
                'suitability_score': round(score, 1),
                'star_rating': stars,
                'advantages': algo['advantages'],
                'disadvantages': algo['disadvantages'],
                'dataset_rationale': ' '.join(rationale_parts) if rationale_parts else 'Standard fit for the detected task type.',
            })

        results.sort(key=lambda m: m['suitability_score'], reverse=True)
        return results

    @staticmethod
    def _get_candidates(task: str) -> List[Dict[str, Any]]:
        """Returns the algorithm list for a given ML task name."""
        task_lower = task.lower()
        if 'classification' in task_lower:
            return list(_CLASSIFICATION_ALGORITHMS)
        elif 'regression' in task_lower:
            return list(_REGRESSION_ALGORITHMS)
        elif 'clustering' in task_lower:
            return list(_CLUSTERING_ALGORITHMS)
        elif 'time series' in task_lower:
            return list(_TIMESERIES_ALGORITHMS)
        elif 'anomaly' in task_lower:
            return list(_ANOMALY_ALGORITHMS)
        else:
            return list(_CLASSIFICATION_ALGORITHMS)


# Constant used internally
LOW_CARDINALITY_LIMIT = 10
