"""
Pipeline Generator for SenseML.
Builds scikit-learn Pipeline objects from the preprocessing plan and a chosen model.
Also produces a human-readable pipeline description for display.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler,
    OneHotEncoder, OrdinalEncoder, LabelEncoder,
    FunctionTransformer,
)

from config import (
    LOW_CARDINALITY_LIMIT,
    HIGH_CARDINALITY_LIMIT,
    IDENTIFIER_CARDINALITY_THRESHOLD,
)


def _cast_to_str(X):
    """Casts array-like to string dtype. Module-level for pickle support."""
    return pd.DataFrame(X).astype(str).values


class PipelineGenerator:
    """Generates executable sklearn Pipeline objects from preprocessing plans."""

    @classmethod
    def build_pipeline(
        cls,
        preprocess_plan: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
        model_instance: Any,
        target_col: Optional[str] = None,
    ) -> Tuple[Pipeline, ColumnTransformer, List[str]]:
        """
        Builds a complete sklearn Pipeline with ColumnTransformer preprocessing.

        Returns:
            - pipeline: full Pipeline (preprocessing + model)
            - preprocessor: the ColumnTransformer (for reuse in prediction)
            - drop_cols: list of columns to drop before fitting
        """
        drop_cols = cls._get_drop_columns(preprocess_plan, feature_analysis, target_col)
        transformers = cls._build_transformers(preprocess_plan, feature_analysis, drop_cols, target_col)
        preprocessor = ColumnTransformer(transformers=transformers, remainder='passthrough')

        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('model', model_instance),
        ])

        return pipeline, preprocessor, drop_cols

    @staticmethod
    def _get_drop_columns(
        plan: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
        target_col: Optional[str],
    ) -> List[str]:
        """Identifies columns to drop before pipeline execution."""
        drop_set = set()

        # From feature selection plan
        for item in plan.get('feature_selection', []):
            drop_set.add(item['column'])

        # Also drop identifiers/constants from feature analysis
        for fa in feature_analysis:
            if fa['role'] in ('Identifier', 'Constant') and fa['column'] != target_col:
                drop_set.add(fa['column'])

        if target_col and target_col in drop_set:
            drop_set.discard(target_col)

        return sorted(drop_set)

    @classmethod
    def _build_transformers(
        cls,
        plan: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
        drop_cols: List[str],
        target_col: Optional[str],
    ) -> List[tuple]:
        """Builds a list of (name, transformer, columns) tuples for ColumnTransformer."""
        transformers: List[tuple] = []

        # Classify remaining columns by processing type
        num_median_cols: List[str] = []
        num_mean_cols: List[str] = []
        cat_onehot_cols: List[str] = []
        cat_ordinal_cols: List[str] = []
        scale_standard_cols: List[str] = []
        scale_minmax_cols: List[str] = []
        scale_robust_cols: List[str] = []

        active_features = [
            fa for fa in feature_analysis
            if fa['column'] not in drop_cols and fa['column'] != target_col
        ]

        # Map imputation strategies
        impute_map = {}
        for item in plan.get('missing_values', []):
            col = item['column']
            strat = item['strategy'].lower()
            if 'median' in strat:
                impute_map[col] = 'median'
            elif 'mean' in strat:
                impute_map[col] = 'mean'
            elif 'mode' in strat:
                impute_map[col] = 'mode'

        # Map encoding strategies
        encoding_map = {}
        for item in plan.get('encoding', []):
            strat = item['strategy'].lower()
            if 'one-hot' in strat or 'one hot' in strat:
                encoding_map[item['column']] = 'onehot'
            else:
                encoding_map[item['column']] = 'ordinal'

        # Map scaling strategies
        scaling_map = {}
        for item in plan.get('scaling', []):
            strat = item['strategy'].lower()
            if 'robust' in strat:
                scaling_map[item['column']] = 'robust'
            elif 'minmax' in strat:
                scaling_map[item['column']] = 'minmax'
            else:
                scaling_map[item['column']] = 'standard'

        # Sort columns into processing buckets
        for fa in active_features:
            col = fa['column']
            role = fa['role']
            ptype = fa['profiled_type']

            if ptype == 'Numerical' or role == 'Numerical':
                imp = impute_map.get(col, 'median')
                if imp == 'mean':
                    num_mean_cols.append(col)
                else:
                    num_median_cols.append(col)

                sc = scaling_map.get(col, 'standard')
                if sc == 'robust':
                    scale_robust_cols.append(col)
                elif sc == 'minmax':
                    scale_minmax_cols.append(col)
                else:
                    scale_standard_cols.append(col)

            elif ptype in ('Categorical', 'Boolean') or role in ('Categorical', 'Boolean'):
                # Boolean columns must go through onehot (SimpleImputer rejects raw bool)
                if ptype == 'Boolean' or role == 'Boolean':
                    cat_onehot_cols.append(col)
                else:
                    enc = encoding_map.get(col, 'onehot')
                    if enc == 'onehot':
                        cat_onehot_cols.append(col)
                    else:
                        cat_ordinal_cols.append(col)

        # Build pipelines for each group
        if num_median_cols:
            num_median_pipe = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
            ])
            # Apply scaling in a second pass
            transformers.append(('num_median_impute', num_median_pipe, num_median_cols))

        if num_mean_cols:
            num_mean_pipe = Pipeline([
                ('imputer', SimpleImputer(strategy='mean')),
            ])
            transformers.append(('num_mean_impute', num_mean_pipe, num_mean_cols))

        if cat_onehot_cols:
            cat_onehot_pipe = Pipeline([
                ('dtype_cast', FunctionTransformer(_cast_to_str)),
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
            ])
            transformers.append(('cat_onehot', cat_onehot_pipe, cat_onehot_cols))

        if cat_ordinal_cols:
            cat_ordinal_pipe = Pipeline([
                ('dtype_cast', FunctionTransformer(_cast_to_str)),
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
            ])
            transformers.append(('cat_ordinal', cat_ordinal_pipe, cat_ordinal_cols))

        # If no transformers at all, add a passthrough for all numeric
        if not transformers:
            all_num = [fa['column'] for fa in active_features if fa['profiled_type'] == 'Numerical']
            if all_num:
                transformers.append(('passthrough_num', Pipeline([
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler()),
                ]), all_num))

        return transformers

    @classmethod
    def describe_pipeline(
        cls,
        preprocess_plan: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
        model_name: str,
        target_col: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        Returns a human-readable ordered list of pipeline steps.
        Each step: {'step': name, 'description': what it does}
        """
        steps: List[Dict[str, str]] = []
        drop_cols = cls._get_drop_columns(preprocess_plan, feature_analysis, target_col)

        if drop_cols:
            steps.append({
                'step': 'Drop Columns',
                'description': f"Remove {len(drop_cols)} column(s): {', '.join(drop_cols)}",
                'icon': '✂️',
            })

        if preprocess_plan.get('missing_values'):
            strategies = set(item['strategy'] for item in preprocess_plan['missing_values'])
            steps.append({
                'step': 'Imputation',
                'description': f"Handle missing values using: {', '.join(strategies)}",
                'icon': '🩹',
            })

        if preprocess_plan.get('encoding'):
            strategies = set(item['strategy'] for item in preprocess_plan['encoding'])
            steps.append({
                'step': 'Encoding',
                'description': f"Encode categoricals using: {', '.join(strategies)}",
                'icon': '🏷️',
            })

        if preprocess_plan.get('scaling'):
            strategies = set(item['strategy'] for item in preprocess_plan['scaling'])
            steps.append({
                'step': 'Scaling',
                'description': f"Scale numericals using: {', '.join(strategies)}",
                'icon': '📐',
            })

        steps.append({
            'step': 'Model',
            'description': model_name,
            'icon': '🤖',
        })

        return steps

    @classmethod
    def prepare_data(
        cls,
        df: pd.DataFrame,
        feature_analysis: List[Dict[str, Any]],
        preprocess_plan: Dict[str, Any],
        target_col: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Optional[pd.Series], List[str]]:
        """
        Prepares X and y from the dataframe by dropping irrelevant columns.

        Returns:
            - X: feature dataframe
            - y: target series (or None for unsupervised)
            - drop_cols: columns that were dropped
        """
        drop_cols = cls._get_drop_columns(preprocess_plan, feature_analysis, target_col)

        cols_to_keep = [c for c in df.columns if c not in drop_cols and c != target_col]
        X = df[cols_to_keep].copy()
        y = df[target_col].copy() if target_col and target_col in df.columns else None

        return X, y, drop_cols
