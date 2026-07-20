"""
ML Task Inference Engine for SenseML.
Analyzes a dataset and an optional target column to infer the most suitable
machine learning task type, ranked by confidence score.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional


class TaskInferenceEngine:
    """
    Infers the most suitable ML task(s) from dataset characteristics
    and an optional user-selected target column.
    """

    @staticmethod
    def _analyse_target(series: pd.Series) -> Dict[str, Any]:
        """Extracts key properties from a target column for task inference."""
        non_null = series.dropna()
        total = len(non_null)
        is_numeric = pd.api.types.is_numeric_dtype(series)
        is_bool = pd.api.types.is_bool_dtype(series)
        unique_count = int(non_null.nunique())
        unique_ratio = unique_count / total if total > 0 else 0.0

        class_distribution: Dict[str, int] = {}
        if not is_numeric or unique_count <= 50:
            class_distribution = non_null.value_counts().to_dict()
            # Convert keys to strings for serialisability
            class_distribution = {str(k): int(v) for k, v in class_distribution.items()}

        return {
            'is_numeric': is_numeric,
            'is_bool': is_bool,
            'unique_count': unique_count,
            'unique_ratio': unique_ratio,
            'total_non_null': total,
            'class_distribution': class_distribution,
        }

    @classmethod
    def infer_tasks(
        cls,
        df: pd.DataFrame,
        profile: Dict[str, Any],
        target_col: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Infers ranked ML tasks with confidence and reasoning.

        Returns a dict containing:
            - 'tasks': list of dicts with keys task, confidence, reason
            - 'target_analysis': analysis dict if target was supplied
        """
        tasks: List[Dict[str, Any]] = []
        has_datetime = len(profile['columns_by_type'].get('Datetime', [])) > 0
        num_rows = profile['dimensions']['rows']
        num_cols = profile['dimensions']['columns']
        target_analysis: Optional[Dict[str, Any]] = None

        # ----- Supervised path (target selected) -----
        if target_col and target_col in df.columns:
            target_analysis = cls._analyse_target(df[target_col])
            unique = target_analysis['unique_count']
            is_numeric = target_analysis['is_numeric']
            is_bool = target_analysis['is_bool']
            unique_ratio = target_analysis['unique_ratio']
            class_dist = target_analysis['class_distribution']

            # Binary Classification
            if unique == 2:
                tasks.append({
                    'task': 'Binary Classification',
                    'confidence': 96,
                    'reason': f"Target column '{target_col}' contains exactly 2 classes: {list(class_dist.keys())}.",
                    'icon': '🎯'
                })
            # Multi-class Classification
            elif 3 <= unique <= 20 and (not is_numeric or unique_ratio < 0.05):
                conf = max(50, 95 - (unique - 3) * 3)
                tasks.append({
                    'task': 'Multi-class Classification',
                    'confidence': min(conf, 95),
                    'reason': f"Target column '{target_col}' has {unique} discrete classes.",
                    'icon': '🏷️'
                })
            elif is_numeric and not is_bool:
                # Regression
                if unique_ratio > 0.05 or unique > 20:
                    tasks.append({
                        'task': 'Regression',
                        'confidence': 94,
                        'reason': f"Target column '{target_col}' is continuous numerical with {unique} unique values ({unique_ratio*100:.1f}% uniqueness).",
                        'icon': '📈'
                    })
                else:
                    # Low cardinality numeric — could be classification
                    tasks.append({
                        'task': 'Multi-class Classification',
                        'confidence': 70,
                        'reason': f"Target column '{target_col}' is numerical but has only {unique} distinct values — may represent encoded classes.",
                        'icon': '🏷️'
                    })
                    tasks.append({
                        'task': 'Regression',
                        'confidence': 55,
                        'reason': f"Target column '{target_col}' is numerical. Could be ordinal or continuous.",
                        'icon': '📈'
                    })

            # Secondary candidates even when target is selected
            # Regression as secondary when binary/multi-class target is numeric
            if is_numeric and unique == 2 and not is_bool:
                tasks.append({
                    'task': 'Regression',
                    'confidence': 35,
                    'reason': f"Target is numeric with 2 values — regression is possible but unlikely.",
                    'icon': '📈'
                })

            # Time Series secondary if datetime features exist
            if has_datetime and is_numeric:
                tasks.append({
                    'task': 'Time Series Forecasting',
                    'confidence': 40,
                    'reason': f"Datetime features detected alongside a continuous target. Time-series modelling may apply if data is temporally ordered.",
                    'icon': '📅'
                })

        # ----- Unsupervised path (no target) -----
        else:
            # Clustering is the primary unsupervised task
            num_numerical = profile['column_types_summary']['numerical_count']
            if num_numerical >= 2:
                tasks.append({
                    'task': 'Clustering',
                    'confidence': 75,
                    'reason': f"No target column selected. Dataset has {num_numerical} numerical features suitable for distance-based clustering.",
                    'icon': '🔮'
                })

            # Anomaly Detection
            if num_rows >= 100:
                tasks.append({
                    'task': 'Anomaly Detection',
                    'confidence': 60,
                    'reason': f"No target selected and dataset has {num_rows:,} rows — sufficient for outlier / anomaly detection models.",
                    'icon': '🚨'
                })

            # Time Series if datetime exists
            if has_datetime and num_numerical >= 1:
                tasks.append({
                    'task': 'Time Series Forecasting',
                    'confidence': 55,
                    'reason': f"Datetime features detected with numerical columns. Dataset may be suitable for time-series forecasting if temporally ordered.",
                    'icon': '📅'
                })

        # Sort by confidence descending
        tasks.sort(key=lambda t: t['confidence'], reverse=True)

        return {
            'tasks': tasks,
            'target_analysis': target_analysis,
            'target_column': target_col,
        }
