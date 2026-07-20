"""
Preprocessing Planner for SenseML.
Generates a structured, explainable preprocessing plan covering missing values,
encoding, scaling, feature selection, outlier handling, and skewness correction.
Reuses results from the existing profiler, quality engine, and feature analyzer.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional

from config import (
    CORRELATION_THRESHOLD,
    OUTLIER_IQR_FACTOR,
    SKEWNESS_THRESHOLD,
    LOW_CARDINALITY_LIMIT,
    HIGH_CARDINALITY_LIMIT,
    IDENTIFIER_CARDINALITY_THRESHOLD,
)


class PreprocessingPlanner:
    """Generates a complete preprocessing plan with explained recommendations."""

    @classmethod
    def generate_plan(
        cls,
        df: pd.DataFrame,
        profile: Dict[str, Any],
        quality: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
        target_col: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Builds a categorised preprocessing plan.

        Returns a dict with sections:
            - missing_values: imputation strategy per column
            - encoding: categorical encoding strategy per column
            - scaling: scaling strategy per numerical column
            - feature_selection: columns to drop with reasons
            - outlier_handling: per-column outlier treatment
            - skewness_correction: per-column transform
            - summary: high-level counts
        """
        total_rows = profile['dimensions']['rows']

        missing_plan = cls._plan_missing_values(df, profile, feature_analysis, target_col)
        encoding_plan = cls._plan_encoding(profile, feature_analysis, target_col)
        scaling_plan = cls._plan_scaling(df, profile, feature_analysis, target_col)
        selection_plan = cls._plan_feature_selection(df, profile, quality, feature_analysis, target_col)
        outlier_plan = cls._plan_outlier_handling(df, profile, feature_analysis, target_col)
        skewness_plan = cls._plan_skewness(df, profile, feature_analysis, target_col)

        summary = {
            'columns_to_impute': len(missing_plan),
            'columns_to_encode': len(encoding_plan),
            'columns_to_scale': len(scaling_plan),
            'columns_to_drop': len(selection_plan),
            'columns_with_outlier_treatment': len(outlier_plan),
            'columns_with_skewness_treatment': len(skewness_plan),
            'total_steps': (
                len(missing_plan) + len(encoding_plan) + len(scaling_plan) +
                len(selection_plan) + len(outlier_plan) + len(skewness_plan)
            ),
        }

        return {
            'missing_values': missing_plan,
            'encoding': encoding_plan,
            'scaling': scaling_plan,
            'feature_selection': selection_plan,
            'outlier_handling': outlier_plan,
            'skewness_correction': skewness_plan,
            'summary': summary,
        }

    # ------------------------------------------------------------------
    # Missing Values
    # ------------------------------------------------------------------
    @staticmethod
    def _plan_missing_values(
        df: pd.DataFrame,
        profile: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
        target_col: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Determines imputation strategy for each column with missing values."""
        plan: List[Dict[str, Any]] = []
        total_rows = profile['dimensions']['rows']

        for fa in feature_analysis:
            col = fa['column']
            if col == target_col:
                continue
            if fa['role'] in ('Identifier', 'Constant'):
                continue

            missing_pct = fa['missing_percentage']
            if missing_pct <= 0:
                continue

            col_type = fa['profiled_type']

            if missing_pct > 60.0:
                plan.append({
                    'column': col,
                    'strategy': 'Drop Column',
                    'reason': (
                        f'{missing_pct}% of values are missing. '
                        'Imputation at this level introduces severe noise; dropping is safer.'
                    ),
                    'priority': 'High',
                })
            elif col_type == 'Numerical':
                # Check for outliers to decide mean vs median
                series = df[col].dropna()
                has_outliers = False
                if len(series) > 0:
                    q1, q3 = series.quantile(0.25), series.quantile(0.75)
                    iqr = q3 - q1
                    if iqr > 0:
                        lower = q1 - OUTLIER_IQR_FACTOR * iqr
                        upper = q3 + OUTLIER_IQR_FACTOR * iqr
                        has_outliers = ((series < lower) | (series > upper)).any()

                if has_outliers or missing_pct > 10.0:
                    plan.append({
                        'column': col,
                        'strategy': 'Median Imputation',
                        'reason': (
                            f'{missing_pct}% missing. '
                            'Median is robust to outliers and skewed distributions, making it the safest choice here.'
                        ),
                        'priority': 'Medium',
                    })
                else:
                    plan.append({
                        'column': col,
                        'strategy': 'Mean Imputation',
                        'reason': (
                            f'{missing_pct}% missing. Distribution appears roughly symmetrical '
                            'with no significant outliers, so the mean is an appropriate estimator.'
                        ),
                        'priority': 'Low',
                    })
            else:
                # Categorical / Boolean / Datetime
                plan.append({
                    'column': col,
                    'strategy': 'Mode Imputation',
                    'reason': (
                        f'{missing_pct}% missing. For categorical data the most frequent value '
                        '(mode) preserves the existing class distribution.'
                    ),
                    'priority': 'Medium' if missing_pct > 10 else 'Low',
                })

        return plan

    # ------------------------------------------------------------------
    # Categorical Encoding
    # ------------------------------------------------------------------
    @staticmethod
    def _plan_encoding(
        profile: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
        target_col: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Determines encoding strategy for categorical and boolean columns."""
        plan: List[Dict[str, Any]] = []

        for fa in feature_analysis:
            col = fa['column']
            if col == target_col:
                continue
            if fa['role'] in ('Identifier', 'Constant', 'Datetime', 'Numerical', 'Target'):
                continue

            unique = fa['unique_count']
            col_type = fa['profiled_type']

            if col_type == 'Boolean':
                plan.append({
                    'column': col,
                    'strategy': 'Binary Encode (0/1)',
                    'reason': 'Boolean column. Map to 0/1 integers for direct model consumption.',
                    'priority': 'Low',
                })
            elif unique <= LOW_CARDINALITY_LIMIT:
                plan.append({
                    'column': col,
                    'strategy': 'One-Hot Encoding',
                    'reason': (
                        f'Low cardinality ({unique} classes). '
                        'One-hot encoding avoids imposing any ordinal relationship and works well with tree and linear models.'
                    ),
                    'priority': 'Medium',
                })
            elif unique <= HIGH_CARDINALITY_LIMIT:
                plan.append({
                    'column': col,
                    'strategy': 'Ordinal / Label Encoding',
                    'reason': (
                        f'Moderate cardinality ({unique} classes). '
                        'One-hot would add excessive dimensionality. Label encoding is compact and tree-friendly.'
                    ),
                    'priority': 'Medium',
                })
            else:
                plan.append({
                    'column': col,
                    'strategy': 'Target / Frequency Encoding',
                    'reason': (
                        f'High cardinality ({unique} classes). '
                        'Target encoding maps categories to the mean of the target variable, controlling dimensionality. '
                        'Frequency encoding is an unsupervised alternative.'
                    ),
                    'priority': 'Medium',
                })

        return plan

    # ------------------------------------------------------------------
    # Scaling
    # ------------------------------------------------------------------
    @staticmethod
    def _plan_scaling(
        df: pd.DataFrame,
        profile: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
        target_col: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Determines scaling strategy per numerical column."""
        plan: List[Dict[str, Any]] = []

        for fa in feature_analysis:
            col = fa['column']
            if col == target_col:
                continue
            if fa['profiled_type'] != 'Numerical':
                continue
            if fa['role'] in ('Identifier', 'Constant', 'Target'):
                continue

            series = df[col].dropna()
            if len(series) == 0:
                continue

            has_outliers = False
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lower = q1 - OUTLIER_IQR_FACTOR * iqr
                upper = q3 + OUTLIER_IQR_FACTOR * iqr
                outlier_pct = ((series < lower) | (series > upper)).mean() * 100
                has_outliers = outlier_pct > 1.0
            else:
                outlier_pct = 0.0

            # Check range for MinMax candidacy
            col_min, col_max = float(series.min()), float(series.max())
            is_bounded = col_min >= 0 and col_max <= 1000

            if has_outliers:
                plan.append({
                    'column': col,
                    'strategy': 'RobustScaler',
                    'reason': (
                        f'Outliers detected ({outlier_pct:.1f}% outside IQR bounds). '
                        'RobustScaler centres on the median and scales by IQR, minimising outlier influence.'
                    ),
                    'priority': 'Medium',
                })
            elif is_bounded and col_min >= 0:
                plan.append({
                    'column': col,
                    'strategy': 'MinMaxScaler',
                    'reason': (
                        f'Values range from {col_min:.2f} to {col_max:.2f} with no significant outliers. '
                        'MinMaxScaler maps to [0, 1] and is ideal for bounded, non-negative distributions.'
                    ),
                    'priority': 'Low',
                })
            else:
                plan.append({
                    'column': col,
                    'strategy': 'StandardScaler',
                    'reason': (
                        'No significant outliers. StandardScaler (Z-score) centres on mean=0, std=1 '
                        'and works well with linear models, SVMs, and neural networks.'
                    ),
                    'priority': 'Low',
                })

        return plan

    # ------------------------------------------------------------------
    # Feature Selection (Drops)
    # ------------------------------------------------------------------
    @staticmethod
    def _plan_feature_selection(
        df: pd.DataFrame,
        profile: Dict[str, Any],
        quality: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
        target_col: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Identifies columns to drop: identifiers, constants, highly correlated."""
        plan: List[Dict[str, Any]] = []

        for fa in feature_analysis:
            col = fa['column']
            if col == target_col:
                continue
            if fa['role'] == 'Identifier':
                plan.append({
                    'column': col,
                    'strategy': 'Drop (Identifier)',
                    'reason': (
                        f"Column '{col}' has near-unique values ({fa['unique_percentage']}% uniqueness). "
                        'Identifiers cause overfitting and carry no generalizable signal.'
                    ),
                    'priority': 'High',
                })
            elif fa['role'] == 'Constant':
                plan.append({
                    'column': col,
                    'strategy': 'Drop (Zero Variance)',
                    'reason': (
                        f"Column '{col}' has only {fa['unique_count']} unique value(s). "
                        'Constant features cannot split data or contribute to predictions.'
                    ),
                    'priority': 'High',
                })

        # High correlation pairs
        corr_matrix = profile.get('correlation_matrix', {})
        numerical_cols = profile['columns_by_type']['Numerical']
        already_dropped = {p['column'] for p in plan}

        for i, col1 in enumerate(numerical_cols):
            for col2 in numerical_cols[i + 1:]:
                if col1 == target_col or col2 == target_col:
                    continue
                if col1 in corr_matrix and col2 in corr_matrix.get(col1, {}):
                    val = corr_matrix[col1][col2]
                    if val is not None and abs(val) >= CORRELATION_THRESHOLD:
                        # Drop the one with more missing values
                        s1 = profile['column_summaries'][col1]
                        s2 = profile['column_summaries'][col2]
                        to_drop = col1 if s1['missing_count'] >= s2['missing_count'] else col2
                        if to_drop not in already_dropped:
                            already_dropped.add(to_drop)
                            plan.append({
                                'column': to_drop,
                                'strategy': 'Drop (Multicollinearity)',
                                'reason': (
                                    f"'{col1}' and '{col2}' are highly correlated (|r| = {abs(val):.2f}). "
                                    f"Dropping '{to_drop}' (higher missing rate) to reduce multicollinearity."
                                ),
                                'priority': 'Medium',
                            })

        return plan

    # ------------------------------------------------------------------
    # Outlier Handling
    # ------------------------------------------------------------------
    @staticmethod
    def _plan_outlier_handling(
        df: pd.DataFrame,
        profile: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
        target_col: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Recommends outlier treatment strategies per numerical column."""
        plan: List[Dict[str, Any]] = []
        total_rows = profile['dimensions']['rows']

        for fa in feature_analysis:
            col = fa['column']
            if col == target_col:
                continue
            if fa['profiled_type'] != 'Numerical':
                continue
            if fa['role'] in ('Identifier', 'Constant', 'Target'):
                continue

            series = df[col].dropna()
            if len(series) == 0:
                continue

            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            if iqr <= 0:
                continue

            lower = q1 - OUTLIER_IQR_FACTOR * iqr
            upper = q3 + OUTLIER_IQR_FACTOR * iqr
            outlier_count = int(((series < lower) | (series > upper)).sum())

            if outlier_count == 0:
                continue

            outlier_pct = (outlier_count / len(series)) * 100

            if outlier_pct > 10.0:
                plan.append({
                    'column': col,
                    'strategy': 'Isolation Forest',
                    'reason': (
                        f'{outlier_count} outliers ({outlier_pct:.1f}%). '
                        'High outlier density suggests structural anomalies. '
                        'Isolation Forest is model-based and handles multivariate outliers.'
                    ),
                    'priority': 'High',
                })
            elif outlier_pct > 3.0:
                plan.append({
                    'column': col,
                    'strategy': 'Winsorization',
                    'reason': (
                        f'{outlier_count} outliers ({outlier_pct:.1f}%). '
                        'Winsorization caps extreme values at percentile boundaries (e.g., 5th/95th), '
                        'preserving the data point count while limiting influence.'
                    ),
                    'priority': 'Medium',
                })
            else:
                plan.append({
                    'column': col,
                    'strategy': 'IQR Capping',
                    'reason': (
                        f'{outlier_count} minor outliers ({outlier_pct:.1f}%). '
                        'Clip values to [Q1 - 1.5*IQR, Q3 + 1.5*IQR] boundaries.'
                    ),
                    'priority': 'Low',
                })

        return plan

    # ------------------------------------------------------------------
    # Skewness Correction
    # ------------------------------------------------------------------
    @staticmethod
    def _plan_skewness(
        df: pd.DataFrame,
        profile: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
        target_col: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Recommends skewness transformations for numerical columns."""
        plan: List[Dict[str, Any]] = []

        for fa in feature_analysis:
            col = fa['column']
            if col == target_col:
                continue
            if fa['profiled_type'] != 'Numerical':
                continue
            if fa['role'] in ('Identifier', 'Constant', 'Target'):
                continue

            series = df[col].dropna()
            if len(series) < 4:
                continue

            try:
                skew_val = float(series.skew())
            except Exception:
                continue

            if abs(skew_val) <= SKEWNESS_THRESHOLD:
                continue

            direction = "right" if skew_val > 0 else "left"
            all_positive = (series > 0).all()

            if all_positive:
                plan.append({
                    'column': col,
                    'strategy': 'Log Transform',
                    'reason': (
                        f'Skewness = {skew_val:.2f} ({direction}-skewed). '
                        'All values are positive, so log1p transform will normalise the distribution.'
                    ),
                    'priority': 'Medium',
                })
            elif (series >= 0).all():
                plan.append({
                    'column': col,
                    'strategy': 'Square Root Transform',
                    'reason': (
                        f'Skewness = {skew_val:.2f} ({direction}-skewed). '
                        'Values include zero; square-root transform is a gentle alternative to log.'
                    ),
                    'priority': 'Medium',
                })
            else:
                plan.append({
                    'column': col,
                    'strategy': 'Yeo-Johnson Transform',
                    'reason': (
                        f'Skewness = {skew_val:.2f} ({direction}-skewed). '
                        'Column contains negative values; Yeo-Johnson generalises Box-Cox to handle all reals.'
                    ),
                    'priority': 'Medium',
                })

        return plan
