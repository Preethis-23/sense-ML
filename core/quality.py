"""
Data Quality Engine for SenseML.
Identifies dataset quality issues, calculates a composite Quality Score (0-100),
assigns severity levels, and generates actionable preprocessing recommendations.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple
from config import CORRELATION_THRESHOLD, OUTLIER_IQR_FACTOR, IDENTIFIER_CARDINALITY_THRESHOLD


class DataQualityEngine:
    """Engine to perform quality checks and calculate the overall data quality score."""

    @staticmethod
    def detect_mixed_types(series: pd.Series) -> bool:
        """
        Detects if a column contains mixed Python data types.
        E.g., containing both numeric and string values.
        """
        non_null = series.dropna()
        if len(non_null) <= 1:
            return False
        # Map element types and count uniques
        types_set = {type(val) for val in non_null}
        
        # Consider float and int as compatible numeric types, not mixed
        numeric_types = {int, float, np.int64, np.float64, np.int32, np.float32}
        if types_set.issubset(numeric_types):
            return False
            
        return len(types_set) > 1

    @classmethod
    def evaluate_quality(cls, df: pd.DataFrame, profile: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluates the dataset for quality issues and computes a score from 0-100.
        Returns a dictionary containing the overall score, deductions breakdown,
        and list of detected issues with severity levels and recommendations.
        """
        issues: List[Dict[str, Any]] = []
        total_rows = len(df)
        total_cols = len(df.columns)
        total_cells = total_rows * total_cols if total_rows > 0 else 0

        # Score Deductions tracker
        deductions = {
            'Missing Values': 0.0,
            'Duplicate Records': 0.0,
            'Constant Columns': 0.0,
            'Mixed Data Types': 0.0,
            'High Correlation': 0.0,
            'Outliers': 0.0,
            'Identifier Columns': 0.0
        }

        # 1. Check Missing Values
        total_missing = 0
        for col, summary in profile['column_summaries'].items():
            missing_count = summary['missing_count']
            total_missing += missing_count
            
            if missing_count > 0:
                missing_pct = summary['missing_percentage']
                # Determine severity
                if missing_pct > 30.0:
                    severity = 'Critical'
                    rec = f"Drop this column or apply robust imputation (e.g., KNN Imputer) as {missing_pct}% of values are missing."
                elif missing_pct > 5.0:
                    severity = 'Warning'
                    rec = "Apply standard imputation (mean/median for numerical, mode/constant for categorical)."
                else:
                    severity = 'Info'
                    rec = "Impute missing values using mode or median."
                
                issues.append({
                    'type': 'Missing Values',
                    'column': col,
                    'severity': severity,
                    'description': f"Column has {missing_count} missing values ({missing_pct}%).",
                    'recommendation': rec,
                    'metric': missing_pct
                })

        if total_cells > 0:
            missing_ratio = total_missing / total_cells
            deductions['Missing Values'] = round(min(20.0, missing_ratio * 100), 2)


        # 2. Check Duplicate Records
        dup_count = profile['dimensions']['duplicate_rows']
        dup_pct = profile['dimensions']['duplicate_percentage']
        if dup_count > 0:
            severity = 'Critical' if dup_pct > 10.0 else 'Warning'
            issues.append({
                'type': 'Duplicate Records',
                'column': 'Dataset-wide',
                'severity': severity,
                'description': f"Dataset has {dup_count} duplicate rows ({dup_pct}%).",
                'recommendation': "Remove duplicate records using standard deduplication (e.g., pandas drop_duplicates).",
                'metric': dup_pct
            })
            deductions['Duplicate Records'] = round(min(15.0, (dup_count / total_rows) * 50), 2)


        # 3. Check Constant Columns & Identifier Columns & Mixed Types
        constant_cols_count = 0
        mixed_types_count = 0
        identifier_cols_count = 0

        for col in df.columns:
            series = df[col]
            col_type = profile['column_types'][col]
            unique_count = profile['column_summaries'][col]['unique_count']
            missing_count = profile['column_summaries'][col]['missing_count']
            
            # Constant Columns (only 1 unique value, ignoring NaNs)
            if unique_count == 1:
                constant_cols_count += 1
                issues.append({
                    'type': 'Constant Columns',
                    'column': col,
                    'severity': 'Warning',
                    'description': f"Column '{col}' is constant. It contains only 1 unique value.",
                    'recommendation': "Drop this column as it contains no variance and cannot contribute to learning models.",
                    'metric': 1.0
                })
                
            # Identifier Columns (High Cardinality Categorical, non-date, unique ratio > threshold)
            elif col_type == 'Categorical' and unique_count > 1:
                non_null_count = total_rows - missing_count
                if non_null_count > 0:
                    unique_ratio = unique_count / non_null_count
                    if unique_ratio >= IDENTIFIER_CARDINALITY_THRESHOLD:
                        identifier_cols_count += 1
                        issues.append({
                            'type': 'Identifier Columns',
                            'column': col,
                            'severity': 'Warning',
                            'description': f"Column '{col}' appears to be an identifier. Unique values ratio is {unique_ratio*100:.1f}%.",
                            'recommendation': "Remove this column from features as it behaves like an ID or primary key, which will lead to overfitting.",
                            'metric': round(unique_ratio * 100, 2)
                        })

            # Mixed Data Types
            if col_type == 'Categorical' and cls.detect_mixed_types(series):
                mixed_types_count += 1
                issues.append({
                    'type': 'Mixed Data Types',
                    'column': col,
                    'severity': 'Critical',
                    'description': f"Column '{col}' contains mixed data types (e.g. integer and string representations).",
                    'recommendation': "Ensure data consistency by casting the entire column to a single type (e.g. str or float).",
                    'metric': 1.0
                })

        deductions['Constant Columns'] = round(min(15.0, constant_cols_count * 5.0), 2)
        deductions['Identifier Columns'] = round(min(10.0, identifier_cols_count * 2.5), 2)
        deductions['Mixed Data Types'] = round(min(20.0, mixed_types_count * 10.0), 2)


        # 4. Check High Correlation
        high_corr_count = 0
        corr_matrix = profile['correlation_matrix']
        numerical_cols = profile['columns_by_type']['Numerical']
        
        # Track pairs we've already flagged to avoid duplicates (e.g. col1-col2 and col2-col1)
        flagged_pairs = set()

        for i, col1 in enumerate(numerical_cols):
            for col2 in numerical_cols[i+1:]:
                if col1 in corr_matrix and col2 in corr_matrix[col1]:
                    val = corr_matrix[col1][col2]
                    if val is not None and abs(val) >= CORRELATION_THRESHOLD:
                        pair_key = tuple(sorted([col1, col2]))
                        if pair_key not in flagged_pairs:
                            flagged_pairs.add(pair_key)
                            high_corr_count += 1
                            issues.append({
                                'type': 'High Correlation',
                                'column': f"{col1} ↔ {col2}",
                                'severity': 'Info',
                                'description': f"Strong correlation between '{col1}' and '{col2}' (|r| = {abs(val):.2f}).",
                                'recommendation': f"Consider dropping one of the two columns (usually the one with more missing values) to prevent multicollinearity.",
                                'metric': abs(val)
                            })

        deductions['High Correlation'] = round(min(10.0, high_corr_count * 2.0), 2)


        # 5. Check Outliers (IQR method)
        total_outliers = 0
        total_numeric_values = 0
        
        for col in numerical_cols:
            series = df[col].dropna()
            val_count = len(series)
            total_numeric_values += val_count
            if val_count > 0:
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    lower_bound = q1 - OUTLIER_IQR_FACTOR * iqr
                    upper_bound = q3 + OUTLIER_IQR_FACTOR * iqr
                    outliers_series = series[(series < lower_bound) | (series > upper_bound)]
                    outlier_count = len(outliers_series)
                    
                    if outlier_count > 0:
                        total_outliers += outlier_count
                        outlier_pct = (outlier_count / val_count) * 100
                        severity = 'Warning' if outlier_pct > 5.0 else 'Info'
                        
                        issues.append({
                            'type': 'Outliers',
                            'column': col,
                            'severity': severity,
                            'description': f"Column '{col}' has {outlier_count} outliers ({outlier_pct:.2f}% of numerical values).",
                            'recommendation': "Consider capping outliers using winsorization, or applying log-transformation/robust scaling (e.g. RobustScaler) to minimize impact.",
                            'metric': round(outlier_pct, 2)
                        })

        if total_numeric_values > 0:
            outlier_ratio = total_outliers / total_numeric_values
            deductions['Outliers'] = round(min(15.0, outlier_ratio * 150), 2)


        # Calculate final Quality Score
        total_deductions = sum(deductions.values())
        quality_score = max(0.0, 100.0 - total_deductions)

        # Count severity summary
        severity_summary = {'Critical': 0, 'Warning': 0, 'Info': 0}
        for issue in issues:
            severity_summary[issue['severity']] += 1

        return {
            'quality_score': round(quality_score, 1),
            'deductions': deductions,
            'total_deductions': round(total_deductions, 1),
            'issues': issues,
            'severity_summary': severity_summary,
            'summary_stats': {
                'total_issues': len(issues),
                'constant_columns_count': constant_cols_count,
                'identifier_columns_count': identifier_cols_count,
                'mixed_types_count': mixed_types_count,
                'high_correlation_pairs_count': high_corr_count,
                'total_outliers': total_outliers
            }
        }
