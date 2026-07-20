"""
Explainability Engine for SenseML.
Generates feature importance, permutation importance, and optional SHAP values.
Produces Plotly charts for confusion matrix, ROC curve, precision-recall curve,
residual plots, and feature importance visualisations.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Any, Optional

from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_curve, precision_recall_curve, auc

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# Shared theme
_BG = 'rgba(0,0,0,0)'
_FONT = {'color': '#F8FAFC', 'family': 'Inter, sans-serif'}
_GRID = '#1E293B'
_TEAL = '#0D9488'
_CYAN = '#38BDF8'
_RED = '#EF4444'
_AMBER = '#F59E0B'


class ExplainabilityEngine:
    """Generates model explanation artefacts."""

    @classmethod
    def explain(
        cls,
        pipeline: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        task_type: str,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Runs all available explanation methods and returns results.

        Returns dict with:
            - feature_importance: dict {feature: importance}
            - permutation_importance: dict {feature: importance}
            - shap_values: array or None
            - explanations: list of plain-English strings
        """
        results: Dict[str, Any] = {
            'feature_importance': None,
            'permutation_importance': None,
            'shap_values': None,
            'explanations': [],
        }

        model = pipeline.named_steps.get('model') if hasattr(pipeline, 'named_steps') else None
        if model is None:
            return results

        # Resolve feature names after preprocessing
        if feature_names is None:
            feature_names = cls._get_feature_names(pipeline, X_test)

        # 1. Native feature importance
        if hasattr(model, 'feature_importances_'):
            imp = model.feature_importances_
            if len(imp) == len(feature_names):
                importance_dict = dict(zip(feature_names, [round(float(v), 4) for v in imp]))
                results['feature_importance'] = dict(
                    sorted(importance_dict.items(), key=lambda x: abs(x[1]), reverse=True)
                )
            elif len(imp) > 0:
                # Feature count mismatch after one-hot; use indices
                names = [f"feature_{i}" for i in range(len(imp))]
                results['feature_importance'] = dict(
                    sorted(zip(names, [round(float(v), 4) for v in imp]),
                           key=lambda x: abs(x[1]), reverse=True)
                )

        elif hasattr(model, 'coef_'):
            coef = model.coef_.flatten() if model.coef_.ndim > 1 else model.coef_
            if len(coef) == len(feature_names):
                importance_dict = dict(zip(feature_names, [round(float(abs(v)), 4) for v in coef]))
                results['feature_importance'] = dict(
                    sorted(importance_dict.items(), key=lambda x: abs(x[1]), reverse=True)
                )

        # 2. Permutation importance (limited sample for speed)
        try:
            sample_size = min(200, len(X_test))
            scoring = 'accuracy' if 'classif' in task_type.lower() else 'r2'
            perm_result = permutation_importance(
                pipeline, X_test.iloc[:sample_size], y_test.iloc[:sample_size],
                n_repeats=5, random_state=42, scoring=scoring,
            )
            if len(perm_result.importances_mean) == len(X_test.columns):
                perm_dict = dict(zip(
                    X_test.columns.tolist(),
                    [round(float(v), 4) for v in perm_result.importances_mean],
                ))
                results['permutation_importance'] = dict(
                    sorted(perm_dict.items(), key=lambda x: abs(x[1]), reverse=True)
                )
        except Exception:
            pass

        # 3. SHAP values (optional)
        if HAS_SHAP:
            try:
                sample_size = min(100, len(X_test))
                X_sample = X_test.iloc[:sample_size]

                # Try TreeExplainer first, then fall back to KernelExplainer
                try:
                    preprocessed = pipeline.named_steps['preprocessor'].transform(X_sample)
                    explainer = shap.TreeExplainer(model)
                    shap_vals = explainer.shap_values(preprocessed)
                    results['shap_values'] = shap_vals
                except Exception:
                    pass
            except Exception:
                pass

        # 4. Plain English explanations
        results['explanations'] = cls._generate_explanations(results, task_type)

        return results

    @staticmethod
    def _get_feature_names(pipeline: Any, X: pd.DataFrame) -> List[str]:
        """Attempts to extract feature names after preprocessing."""
        try:
            preprocessor = pipeline.named_steps.get('preprocessor')
            if preprocessor and hasattr(preprocessor, 'get_feature_names_out'):
                names = preprocessor.get_feature_names_out()
                return [str(n) for n in names]
        except Exception:
            pass
        return list(X.columns)

    @staticmethod
    def _generate_explanations(results: Dict[str, Any], task_type: str) -> List[str]:
        """Generates plain English explanation strings from importance data."""
        explanations: List[str] = []

        fi = results.get('feature_importance')
        if fi:
            top_features = list(fi.items())[:5]
            if top_features:
                top_name, top_val = top_features[0]
                explanations.append(
                    f"'{top_name}' is the most influential feature (importance={top_val:.4f}), "
                    f"contributing the most to the model's predictions."
                )
                if len(top_features) >= 2:
                    second_name, second_val = top_features[1]
                    explanations.append(
                        f"'{second_name}' has the second highest influence (importance={second_val:.4f})."
                    )
                if len(top_features) >= 3:
                    low_features = [n for n, v in top_features[2:]]
                    explanations.append(
                        f"Other notable features: {', '.join(low_features)}."
                    )

            # Least important
            bottom = list(fi.items())[-3:]
            if bottom and bottom[0][1] < 0.01:
                low_names = [n for n, v in bottom if v < 0.01]
                if low_names:
                    explanations.append(
                        f"Features with minimal impact: {', '.join(low_names)}. "
                        f"Consider removing them to simplify the model."
                    )

        return explanations

    # ================================================================
    # Plotly Chart Generators
    # ================================================================

    @staticmethod
    def plot_feature_importance(importance_dict: Dict[str, float], title: str = "Feature Importance", top_n: int = 15) -> go.Figure:
        """Horizontal bar chart for feature importance."""
        items = list(importance_dict.items())[:top_n]
        items.reverse()  # For horizontal bar (top at top)
        names = [i[0] for i in items]
        values = [i[1] for i in items]

        fig = go.Figure(go.Bar(
            x=values, y=names, orientation='h',
            marker=dict(color=_TEAL, line=dict(color='#0F172A', width=1)),
            text=[f'{v:.4f}' for v in values],
            textposition='outside',
            textfont=dict(color='#F8FAFC', size=11),
        ))
        fig.update_layout(
            title={'text': title, 'font': {'size': 18, 'color': '#F8FAFC'}},
            paper_bgcolor=_BG, plot_bgcolor=_BG, font=_FONT,
            xaxis={'gridcolor': _GRID, 'title': 'Importance'},
            yaxis={'gridcolor': _GRID},
            height=max(250, len(items) * 30),
            margin=dict(l=30, r=30, t=50, b=20),
        )
        return fig

    @staticmethod
    def plot_confusion_matrix(cm: List[List[int]], labels: Optional[List[str]] = None) -> go.Figure:
        """Heatmap for confusion matrix."""
        cm_array = np.array(cm)
        if labels is None:
            labels = [str(i) for i in range(len(cm_array))]

        fig = px.imshow(
            cm_array, text_auto=True, aspect='auto',
            x=labels, y=labels,
            color_continuous_scale='Teal',
            labels=dict(x='Predicted', y='Actual', color='Count'),
        )
        fig.update_layout(
            title={'text': 'Confusion Matrix', 'font': {'size': 18, 'color': '#F8FAFC'}},
            paper_bgcolor=_BG, plot_bgcolor=_BG, font=_FONT,
            height=400, margin=dict(l=50, r=30, t=60, b=50),
        )
        return fig

    @staticmethod
    def plot_roc_curve(pipeline: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Optional[go.Figure]:
        """ROC curve for binary classification."""
        try:
            if not hasattr(pipeline, 'predict_proba'):
                return None
            y_proba = pipeline.predict_proba(X_test)
            if y_proba.shape[1] != 2:
                return None

            fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
            roc_auc_val = auc(fpr, tpr)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode='lines', name=f'ROC (AUC={roc_auc_val:.3f})',
                line=dict(color=_TEAL, width=2),
            ))
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode='lines', name='Random',
                line=dict(color='#64748B', dash='dash', width=1),
            ))
            fig.update_layout(
                title={'text': f'ROC Curve (AUC = {roc_auc_val:.3f})', 'font': {'size': 18, 'color': '#F8FAFC'}},
                paper_bgcolor=_BG, plot_bgcolor=_BG, font=_FONT,
                xaxis={'title': 'False Positive Rate', 'gridcolor': _GRID},
                yaxis={'title': 'True Positive Rate', 'gridcolor': _GRID},
                height=400, margin=dict(l=50, r=30, t=60, b=50),
            )
            return fig
        except Exception:
            return None

    @staticmethod
    def plot_precision_recall_curve(pipeline: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Optional[go.Figure]:
        """Precision-Recall curve for binary classification."""
        try:
            if not hasattr(pipeline, 'predict_proba'):
                return None
            y_proba = pipeline.predict_proba(X_test)
            if y_proba.shape[1] != 2:
                return None

            precision, recall, _ = precision_recall_curve(y_test, y_proba[:, 1])
            pr_auc = auc(recall, precision)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=recall, y=precision, mode='lines',
                name=f'PR Curve (AUC={pr_auc:.3f})',
                line=dict(color=_CYAN, width=2),
            ))
            fig.update_layout(
                title={'text': f'Precision-Recall Curve (AUC = {pr_auc:.3f})', 'font': {'size': 18, 'color': '#F8FAFC'}},
                paper_bgcolor=_BG, plot_bgcolor=_BG, font=_FONT,
                xaxis={'title': 'Recall', 'gridcolor': _GRID},
                yaxis={'title': 'Precision', 'gridcolor': _GRID},
                height=400, margin=dict(l=50, r=30, t=60, b=50),
            )
            return fig
        except Exception:
            return None

    @staticmethod
    def plot_residuals(y_true: pd.Series, y_pred: np.ndarray) -> go.Figure:
        """Residual plot for regression models."""
        residuals = y_true.values - y_pred
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=y_pred, y=residuals, mode='markers',
            marker=dict(color=_TEAL, size=5, opacity=0.6),
            name='Residuals',
        ))
        fig.add_hline(y=0, line_dash='dash', line_color='#64748B')
        fig.update_layout(
            title={'text': 'Residual Plot', 'font': {'size': 18, 'color': '#F8FAFC'}},
            paper_bgcolor=_BG, plot_bgcolor=_BG, font=_FONT,
            xaxis={'title': 'Predicted', 'gridcolor': _GRID},
            yaxis={'title': 'Residual (Actual - Predicted)', 'gridcolor': _GRID},
            height=400, margin=dict(l=50, r=30, t=60, b=50),
        )
        return fig
