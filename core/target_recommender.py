"""
Target Column Recommendation Engine for SenseML.
When the user has not selected a target, this engine ranks candidate
target columns using heuristics on cardinality, data type, missing-ness,
and structural role (identifier / constant detection).
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any

from config import IDENTIFIER_CARDINALITY_THRESHOLD


class TargetRecommender:
    """Recommends potential target columns ranked by suitability score."""

    @classmethod
    def recommend_targets(
        cls,
        df: pd.DataFrame,
        profile: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Evaluates every column and returns a ranked list of target candidates.

        Each candidate dict contains:
            - column: column name
            - score: suitability 0-100
            - data_type: profiled type class
            - unique_count, unique_pct, missing_pct
            - reasons: list of human-readable reasoning strings
        """
        total_rows = profile['dimensions']['rows']
        candidates: List[Dict[str, Any]] = []

        for col in df.columns:
            col_type = profile['column_types'][col]
            summary = profile['column_summaries'][col]
            unique_count = summary['unique_count']
            missing_pct = summary['missing_percentage']
            non_null_count = total_rows - summary['missing_count']
            unique_ratio = unique_count / non_null_count if non_null_count > 0 else 0.0

            score = 50.0  # Base score
            reasons: List[str] = []

            # --- Disqualifiers ---

            # Skip constant columns (zero variance)
            if unique_count <= 1:
                continue

            # Skip identifier columns (too high cardinality for non-numeric)
            if col_type == 'Categorical' and unique_ratio >= IDENTIFIER_CARDINALITY_THRESHOLD:
                continue

            # Skip datetime columns (not target material)
            if col_type == 'Datetime':
                continue

            # --- Positive heuristics ---

            # Binary target (ideal for classification)
            if unique_count == 2:
                score += 30.0
                reasons.append("Binary column — ideal for binary classification.")

            # Low-to-moderate cardinality categorical (good multi-class target)
            elif col_type == 'Categorical' and 3 <= unique_count <= 20:
                score += 22.0
                reasons.append(f"Categorical with {unique_count} classes — suitable for multi-class classification.")

            # Boolean column (natural binary target)
            elif col_type == 'Boolean':
                score += 28.0
                reasons.append("Boolean column — natural binary classification target.")

            # Continuous numeric (good regression target)
            elif col_type == 'Numerical' and unique_ratio > 0.05 and unique_count > 20:
                score += 18.0
                reasons.append(f"Continuous numerical with high variance ({unique_count} unique values) — suitable for regression.")

            # Low-cardinality numeric (ordinal / encoded classes)
            elif col_type == 'Numerical' and unique_count <= 20:
                score += 15.0
                reasons.append(f"Numerical with {unique_count} distinct values — may represent encoded class labels.")

            # --- Negative heuristics ---

            # Penalise high missing percentage
            if missing_pct > 20.0:
                penalty = min(25.0, missing_pct * 0.6)
                score -= penalty
                reasons.append(f"High missing rate ({missing_pct}%) reduces suitability.")
            elif missing_pct > 0:
                penalty = min(8.0, missing_pct * 0.4)
                score -= penalty
                reasons.append(f"Some missing values ({missing_pct}%) detected.")

            # Penalise extremely high cardinality in numeric (possible ID stored as int)
            if col_type == 'Numerical' and unique_ratio >= 0.95 and unique_count > 100:
                score -= 20.0
                reasons.append("Very high unique ratio — may be a numerical identifier.")

            # Bonus: last column heuristic (many datasets put target as last column)
            if col == df.columns[-1]:
                score += 5.0
                reasons.append("Located as the last column — a common convention for target columns.")

            # Clamp score
            score = max(0.0, min(100.0, score))

            candidates.append({
                'column': col,
                'score': round(score, 1),
                'data_type': col_type,
                'unique_count': unique_count,
                'unique_percentage': round(unique_ratio * 100, 2),
                'missing_percentage': missing_pct,
                'reasons': reasons,
            })

        # Sort by score descending
        candidates.sort(key=lambda c: c['score'], reverse=True)

        return candidates
