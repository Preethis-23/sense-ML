"""
Feature Analysis Engine for SenseML.
Analyses every feature column and generates a per-column role classification
and recommended preprocessing action with human-readable rationale.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from scipy import stats as sp_stats

from config import (
    IDENTIFIER_CARDINALITY_THRESHOLD,
    OUTLIER_IQR_FACTOR,
    SKEWNESS_THRESHOLD,
    LOW_CARDINALITY_LIMIT,
    HIGH_CARDINALITY_LIMIT,
)


class FeatureAnalyzer:
    """Produces a per-column analysis report with role, statistics, and action recommendations."""

    @classmethod
    def analyse_features(
        cls,
        df: pd.DataFrame,
        profile: Dict[str, Any],
        target_col: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Returns a list of feature analysis dicts, one per column.

        Each dict contains:
            - column, dtype, profiled_type, role
            - missing_pct, unique_count, unique_pct
            - skewness (for numerical)
            - has_outliers, outlier_count (for numerical)
            - recommended_actions: list of {action, reason} dicts
        """
        total_rows = profile['dimensions']['rows']
        results: List[Dict[str, Any]] = []

        for col in df.columns:
            col_type = profile['column_types'][col]
            summary = profile['column_summaries'][col]
            series = df[col]
            non_null = series.dropna()
            unique_count = summary['unique_count']
            missing_count = summary['missing_count']
            missing_pct = summary['missing_percentage']
            non_null_count = total_rows - missing_count
            unique_ratio = unique_count / non_null_count if non_null_count > 0 else 0.0

            actions: List[Dict[str, str]] = []
            role = col_type  # Default role matches profiled type

            # --- Role classification ---

            # Target column
            if target_col and col == target_col:
                role = "Target"
                actions.append({
                    'action': 'Use as Target Variable',
                    'reason': 'This column has been selected as the prediction target.'
                })

            # Identifier detection
            elif col_type == 'Categorical' and unique_ratio >= IDENTIFIER_CARDINALITY_THRESHOLD:
                role = "Identifier"
                actions.append({
                    'action': 'Drop',
                    'reason': (
                        f'Column has {unique_count} unique values across {non_null_count} rows '
                        f'({unique_ratio*100:.1f}% uniqueness). '
                        'It behaves like an ID/primary key and will cause overfitting if used as a feature.'
                    )
                })

            # Constant column
            elif unique_count <= 1:
                role = "Constant"
                actions.append({
                    'action': 'Drop',
                    'reason': 'Column contains only one unique value (zero variance) and carries no information.'
                })

            # Datetime
            elif col_type == 'Datetime':
                role = "Datetime"
                actions.append({
                    'action': 'Feature Engineering',
                    'reason': (
                        'Extract temporal features (year, month, day-of-week, hour) '
                        'or use as an index for time-series analysis.'
                    )
                })

            # Boolean
            elif col_type == 'Boolean':
                role = "Boolean"
                actions.append({
                    'action': 'Encode as 0/1',
                    'reason': 'Map boolean values to binary integers for model compatibility.'
                })

            # Numerical
            elif col_type == 'Numerical':
                role = "Numerical"

                # Skewness analysis
                skewness = None
                if len(non_null) > 3:
                    try:
                        skewness = float(non_null.skew())
                    except Exception:
                        skewness = None

                if skewness is not None and abs(skewness) > SKEWNESS_THRESHOLD:
                    direction = "right" if skewness > 0 else "left"
                    if (non_null > 0).all():
                        actions.append({
                            'action': 'Log Transform',
                            'reason': (
                                f'Column is highly {direction}-skewed (skewness = {skewness:.2f}). '
                                'All values are positive, so log transformation is applicable.'
                            )
                        })
                    else:
                        actions.append({
                            'action': 'Yeo-Johnson Transform',
                            'reason': (
                                f'Column is highly {direction}-skewed (skewness = {skewness:.2f}). '
                                'Contains zero or negative values, so Yeo-Johnson (generalised Box-Cox) is recommended.'
                            )
                        })

                # Outlier detection
                outlier_count = 0
                if len(non_null) > 0:
                    q1 = non_null.quantile(0.25)
                    q3 = non_null.quantile(0.75)
                    iqr = q3 - q1
                    if iqr > 0:
                        lower = q1 - OUTLIER_IQR_FACTOR * iqr
                        upper = q3 + OUTLIER_IQR_FACTOR * iqr
                        outlier_count = int(((non_null < lower) | (non_null > upper)).sum())

                if outlier_count > 0:
                    outlier_pct = (outlier_count / len(non_null)) * 100
                    if outlier_pct > 5.0:
                        actions.append({
                            'action': 'RobustScaler',
                            'reason': (
                                f'Column has {outlier_count} outliers ({outlier_pct:.1f}%). '
                                'RobustScaler uses IQR for scaling and is not influenced by outliers.'
                            )
                        })
                    else:
                        actions.append({
                            'action': 'StandardScaler',
                            'reason': (
                                f'Minor outliers detected ({outlier_count} values, {outlier_pct:.1f}%). '
                                'StandardScaler (Z-score normalisation) is suitable.'
                            )
                        })
                else:
                    actions.append({
                        'action': 'StandardScaler',
                        'reason': 'No significant outliers detected. StandardScaler is recommended for centering and scaling.'
                    })

            # Categorical
            elif col_type == 'Categorical':
                role = "Categorical"

                if unique_count <= LOW_CARDINALITY_LIMIT:
                    actions.append({
                        'action': 'One-Hot Encode',
                        'reason': (
                            f'Low cardinality ({unique_count} unique values). '
                            'One-hot encoding creates binary indicator columns without imposing ordinal relationships.'
                        )
                    })
                elif unique_count <= HIGH_CARDINALITY_LIMIT:
                    actions.append({
                        'action': 'Ordinal / Label Encode',
                        'reason': (
                            f'Moderate cardinality ({unique_count} unique values). '
                            'One-hot would create too many columns. Ordinal or target-based encoding is preferred.'
                        )
                    })
                else:
                    actions.append({
                        'action': 'Target / Frequency Encode',
                        'reason': (
                            f'High cardinality ({unique_count} unique values). '
                            'Target encoding or frequency encoding reduces dimensionality effectively.'
                        )
                    })

            # Missing value handling (for non-target, non-dropped columns)
            if missing_count > 0 and role not in ('Identifier', 'Constant'):
                if missing_pct > 50.0:
                    actions.append({
                        'action': 'Consider Dropping Column',
                        'reason': f'Column is more than 50% missing ({missing_pct}%). Imputation may introduce excessive noise.'
                    })
                elif col_type == 'Numerical':
                    actions.append({
                        'action': 'Median Imputation',
                        'reason': f'{missing_pct}% missing values. Median is robust to outliers for numerical data.'
                    })
                else:
                    actions.append({
                        'action': 'Mode Imputation',
                        'reason': f'{missing_pct}% missing values. Mode (most frequent value) is standard for categorical data.'
                    })

            # Compute extra stats for numerical columns
            extra: Dict[str, Any] = {}
            if col_type == 'Numerical' and len(non_null) > 3:
                try:
                    extra['skewness'] = round(float(non_null.skew()), 3)
                except Exception:
                    extra['skewness'] = None
                # Outlier count reuse
                extra['outlier_count'] = outlier_count if 'outlier_count' in dir() else 0

            results.append({
                'column': col,
                'dtype': str(series.dtype),
                'profiled_type': col_type,
                'role': role,
                'missing_percentage': missing_pct,
                'unique_count': unique_count,
                'unique_percentage': round(unique_ratio * 100, 2),
                'recommended_actions': actions,
                **extra,
            })

        return results
