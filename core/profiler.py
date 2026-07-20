"""
Dataset Profiling Engine for SenseML.
Computes comprehensive dataset dimensions, column classifications, statistics, and correlations.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple


class DatasetProfiler:
    """Engine to compute metadata, column types, statistics, and correlation matrix from a DataFrame."""

    @staticmethod
    def get_memory_usage_str(df: pd.DataFrame) -> str:
        """Computes and formats the memory usage of the DataFrame."""
        try:
            bytes_used = df.memory_usage(deep=True).sum()
        except Exception:
            bytes_used = df.memory_usage().sum()
            
        if bytes_used < 1024:
            return f"{bytes_used} Bytes"
        elif bytes_used < 1024 * 1024:
            return f"{bytes_used / 1024:.2f} KB"
        else:
            return f"{bytes_used / (1024 * 1024):.2f} MB"

    @staticmethod
    def classify_column_type(series: pd.Series) -> str:
        """
        Classifies a single pandas Series into: 'Numerical', 'Categorical', 'Boolean', or 'Datetime'.
        """
        # Drop missing values to inspect contents
        non_null_series = series.dropna()
        if len(non_null_series) == 0:
            return 'Categorical'  # Fallback for empty columns

        # Check native datetime or attempt quick date parsing
        if pd.api.types.is_datetime64_any_dtype(series):
            return 'Datetime'
        
        # If object/string, try to check if it's datetime by checking if pd.to_datetime works on a sample
        if series.dtype == 'object' or isinstance(series.dtype, pd.CategoricalDtype):
            # Check a sample of non-null values (up to 100 values)
            sample = non_null_series.head(100)
            try:
                # Avoid converting plain integers/floats as datetime
                is_numeric_sample = pd.to_numeric(sample, errors='coerce').notna().all()
                if not is_numeric_sample:
                    pd.to_datetime(sample, errors='raise')
                    return 'Datetime'
            except (ValueError, TypeError, OverflowError):
                pass

        # Check boolean
        if pd.api.types.is_bool_dtype(series):
            return 'Boolean'
            
        # Check if values are strictly binary, e.g., {0, 1}, {0.0, 1.0}, {'y', 'n'}, {'yes', 'no'}, {'true', 'false'}
        unique_vals = set(non_null_series.unique())
        if len(unique_vals) <= 2:
            # Check representation
            normalized_vals = {str(val).strip().lower() for val in unique_vals}
            binary_sets = [
                {'0', '1'}, {'0.0', '1.0'}, {'true', 'false'}, 
                {'t', 'f'}, {'y', 'n'}, {'yes', 'no'}
            ]
            for binary_set in binary_sets:
                if normalized_vals.issubset(binary_set):
                    return 'Boolean'

        # Check numerical
        if pd.api.types.is_numeric_dtype(series):
            return 'Numerical'

        return 'Categorical'

    @classmethod
    def profile_dataset(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Profiles the dataset and returns a dictionary with key metrics, statistics, and configurations.
        """
        total_rows = len(df)
        total_cols = len(df.columns)
        
        # Classify all columns
        column_types = {}
        for col in df.columns:
            column_types[col] = cls.classify_column_type(df[col])

        # Group columns by type
        classified_cols = {
            'Numerical': [col for col, t in column_types.items() if t == 'Numerical'],
            'Categorical': [col for col, t in column_types.items() if t == 'Categorical'],
            'Boolean': [col for col, t in column_types.items() if t == 'Boolean'],
            'Datetime': [col for col, t in column_types.items() if t == 'Datetime']
        }

        # Computations
        memory_usage = cls.get_memory_usage_str(df)
        duplicate_rows_count = int(df.duplicated().sum())
        duplicate_percentage = (duplicate_rows_count / total_rows) * 100 if total_rows > 0 else 0.0

        # Column stats and summary
        column_summaries = {}
        for col in df.columns:
            col_type = column_types[col]
            series = df[col]
            missing_count = int(series.isna().sum())
            missing_pct = (missing_count / total_rows) * 100 if total_rows > 0 else 0.0
            unique_count = int(series.nunique(dropna=True))
            unique_pct = (unique_count / total_rows) * 100 if total_rows > 0 else 0.0

            stats: Dict[str, Any] = {
                'dtype': str(series.dtype),
                'missing_count': missing_count,
                'missing_percentage': round(missing_pct, 2),
                'unique_count': unique_count,
                'unique_percentage': round(unique_pct, 2),
            }

            if col_type == 'Numerical':
                desc = series.describe()
                stats.update({
                    'mean': float(desc.get('mean', 0.0)) if not pd.isna(desc.get('mean')) else None,
                    'std': float(desc.get('std', 0.0)) if not pd.isna(desc.get('std')) else None,
                    'min': float(desc.get('min', 0.0)) if not pd.isna(desc.get('min')) else None,
                    '25%': float(desc.get('25%', 0.0)) if not pd.isna(desc.get('25%')) else None,
                    '50%': float(desc.get('50%', 0.0)) if not pd.isna(desc.get('50%')) else None,
                    '75%': float(desc.get('75%', 0.0)) if not pd.isna(desc.get('75%')) else None,
                    'max': float(desc.get('max', 0.0)) if not pd.isna(desc.get('max')) else None,
                })
            else:
                non_null_series = series.dropna()
                if len(non_null_series) > 0:
                    top_val = non_null_series.mode().iloc[0] if not non_null_series.mode().empty else None
                    top_freq = int(non_null_series.value_counts().iloc[0]) if not non_null_series.value_counts().empty else 0
                    top_pct = (top_freq / len(non_null_series)) * 100
                else:
                    top_val = None
                    top_freq = 0
                    top_pct = 0.0

                stats.update({
                    'top_value': str(top_val) if top_val is not None else None,
                    'frequency': top_freq,
                    'frequency_percentage': round(top_pct, 2),
                })

            column_summaries[col] = stats

        # Correlation Matrix
        correlation_matrix = {}
        numeric_cols = classified_cols['Numerical']
        if len(numeric_cols) > 1:
            try:
                corr_df = df[numeric_cols].corr(method='pearson')
                correlation_matrix = corr_df.replace({np.nan: None}).to_dict()
            except Exception:
                correlation_matrix = {}

        return {
            'dimensions': {
                'rows': total_rows,
                'columns': total_cols,
                'memory_usage': memory_usage,
                'duplicate_rows': duplicate_rows_count,
                'duplicate_percentage': round(duplicate_percentage, 2)
            },
            'column_types_summary': {
                'numerical_count': len(classified_cols['Numerical']),
                'categorical_count': len(classified_cols['Categorical']),
                'boolean_count': len(classified_cols['Boolean']),
                'datetime_count': len(classified_cols['Datetime']),
            },
            'column_types': column_types,
            'columns_by_type': classified_cols,
            'column_summaries': column_summaries,
            'correlation_matrix': correlation_matrix
        }
