"""
Plotly chart builders for the SenseML Intelligence Layer.
Provides themed visualisations for task inference, model recommendations,
preprocessing plans, and feature analysis dashboards.
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import List, Dict, Any

# Shared theme constants
_PAPER_BG = 'rgba(0,0,0,0)'
_PLOT_BG = 'rgba(0,0,0,0)'
_FONT = {'color': '#F8FAFC', 'family': 'Inter, sans-serif'}
_GRID = '#1E293B'
_TEAL = '#0D9488'
_CYAN = '#38BDF8'
_AMBER = '#F59E0B'
_RED = '#EF4444'
_PURPLE = '#818CF8'


def create_task_confidence_bar(tasks: List[Dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart showing ML task inference confidence scores."""
    if not tasks:
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor=_PAPER_BG, plot_bgcolor=_PLOT_BG,
            xaxis={'visible': False}, yaxis={'visible': False},
            annotations=[{
                'text': 'No tasks inferred yet.',
                'xref': 'paper', 'yref': 'paper', 'showarrow': False,
                'font': {'size': 16, 'color': '#94A3B8'}
            }]
        )
        return fig

    names = [t['task'] for t in tasks]
    scores = [t['confidence'] for t in tasks]
    colours = [_TEAL if s >= 70 else _AMBER if s >= 40 else _RED for s in scores]

    fig = go.Figure(go.Bar(
        x=scores,
        y=names,
        orientation='h',
        marker=dict(color=colours, line=dict(color='#0F172A', width=1)),
        text=[f'{s}%' for s in scores],
        textposition='outside',
        textfont=dict(color='#F8FAFC', size=13),
    ))

    fig.update_layout(
        title={'text': 'ML Task Confidence Ranking', 'font': {'size': 18, 'color': '#F8FAFC'}},
        paper_bgcolor=_PAPER_BG,
        plot_bgcolor=_PLOT_BG,
        font=_FONT,
        xaxis={'range': [0, 110], 'gridcolor': _GRID, 'title': 'Confidence %'},
        yaxis={'gridcolor': _GRID, 'autorange': 'reversed'},
        height=max(200, len(tasks) * 60),
        margin=dict(l=30, r=30, t=50, b=20),
    )
    return fig


def create_model_suitability_chart(models: List[Dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart showing model suitability scores with star ratings."""
    if not models:
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor=_PAPER_BG, plot_bgcolor=_PLOT_BG,
            xaxis={'visible': False}, yaxis={'visible': False},
            annotations=[{
                'text': 'No models recommended.',
                'xref': 'paper', 'yref': 'paper', 'showarrow': False,
                'font': {'size': 16, 'color': '#94A3B8'}
            }]
        )
        return fig

    names = [f"{m['name']}  {'★' * m['star_rating']}{'☆' * (5 - m['star_rating'])}" for m in models]
    scores = [m['suitability_score'] for m in models]
    colours = [_TEAL if s >= 80 else _CYAN if s >= 65 else _AMBER if s >= 50 else _RED for s in scores]

    fig = go.Figure(go.Bar(
        x=scores,
        y=names,
        orientation='h',
        marker=dict(color=colours, line=dict(color='#0F172A', width=1)),
        text=[f'{s:.0f}' for s in scores],
        textposition='outside',
        textfont=dict(color='#F8FAFC', size=12),
    ))

    fig.update_layout(
        title={'text': 'Algorithm Suitability Ranking', 'font': {'size': 18, 'color': '#F8FAFC'}},
        paper_bgcolor=_PAPER_BG,
        plot_bgcolor=_PLOT_BG,
        font=_FONT,
        xaxis={'range': [0, 110], 'gridcolor': _GRID, 'title': 'Suitability Score'},
        yaxis={'gridcolor': _GRID, 'autorange': 'reversed'},
        height=max(250, len(models) * 55),
        margin=dict(l=30, r=30, t=50, b=20),
    )
    return fig


def create_feature_role_donut(feature_analysis: List[Dict[str, Any]]) -> go.Figure:
    """Donut chart showing the distribution of feature roles (Numerical, Categorical, Identifier, etc.)."""
    role_counts: Dict[str, int] = {}
    for fa in feature_analysis:
        role = fa['role']
        role_counts[role] = role_counts.get(role, 0) + 1

    labels = list(role_counts.keys())
    values = list(role_counts.values())

    palette = {
        'Numerical': _CYAN,
        'Categorical': _PURPLE,
        'Boolean': _TEAL,
        'Datetime': _AMBER,
        'Identifier': _RED,
        'Constant': '#64748B',
        'Target': '#22D3EE',
    }
    colours = [palette.get(l, '#94A3B8') for l in labels]

    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values, hole=0.5,
        marker=dict(colors=colours, line=dict(color='#0F172A', width=2)),
    )])

    fig.update_layout(
        title={'text': 'Feature Role Distribution', 'font': {'size': 18, 'color': '#F8FAFC'},
               'y': 0.95, 'x': 0.5, 'xanchor': 'center', 'yanchor': 'top'},
        paper_bgcolor=_PAPER_BG,
        plot_bgcolor=_PLOT_BG,
        font=_FONT,
        legend=dict(orientation='h', yanchor='bottom', y=-0.15, xanchor='center', x=0.5),
        height=320,
        margin=dict(l=20, r=20, t=50, b=40),
    )
    return fig


def create_preprocessing_summary_bar(plan_summary: Dict[str, int]) -> go.Figure:
    """Bar chart showing the count of actions per preprocessing category."""
    mapping = {
        'columns_to_impute': 'Missing Value\nImputation',
        'columns_to_encode': 'Categorical\nEncoding',
        'columns_to_scale': 'Feature\nScaling',
        'columns_to_drop': 'Feature\nSelection (Drop)',
        'columns_with_outlier_treatment': 'Outlier\nHandling',
        'columns_with_skewness_treatment': 'Skewness\nCorrection',
    }

    labels = []
    values = []
    for key, label in mapping.items():
        count = plan_summary.get(key, 0)
        labels.append(label)
        values.append(count)

    colours = [_CYAN, _PURPLE, _TEAL, _RED, _AMBER, '#A78BFA']

    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker=dict(color=colours, line=dict(color='#0F172A', width=1)),
        text=values,
        textposition='outside',
        textfont=dict(color='#F8FAFC', size=13),
    ))

    fig.update_layout(
        title={'text': 'Preprocessing Plan Overview', 'font': {'size': 18, 'color': '#F8FAFC'}},
        paper_bgcolor=_PAPER_BG,
        plot_bgcolor=_PLOT_BG,
        font=_FONT,
        xaxis={'gridcolor': _GRID},
        yaxis={'gridcolor': _GRID, 'title': 'Columns Affected'},
        height=350,
        margin=dict(l=30, r=30, t=50, b=50),
    )
    return fig


def create_target_candidates_bar(candidates: List[Dict[str, Any]], top_n: int = 8) -> go.Figure:
    """Horizontal bar chart showing top target column candidates with scores."""
    shown = candidates[:top_n]
    if not shown:
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor=_PAPER_BG, plot_bgcolor=_PLOT_BG,
            xaxis={'visible': False}, yaxis={'visible': False},
            annotations=[{'text': 'No target candidates found.', 'xref': 'paper', 'yref': 'paper',
                          'showarrow': False, 'font': {'size': 16, 'color': '#94A3B8'}}]
        )
        return fig

    names = [c['column'] for c in shown]
    scores = [c['score'] for c in shown]
    colours = [_TEAL if s >= 70 else _AMBER if s >= 45 else _RED for s in scores]

    fig = go.Figure(go.Bar(
        x=scores, y=names, orientation='h',
        marker=dict(color=colours, line=dict(color='#0F172A', width=1)),
        text=[f'{s:.0f}' for s in scores],
        textposition='outside',
        textfont=dict(color='#F8FAFC', size=12),
    ))

    fig.update_layout(
        title={'text': 'Target Column Candidates', 'font': {'size': 18, 'color': '#F8FAFC'}},
        paper_bgcolor=_PAPER_BG, plot_bgcolor=_PLOT_BG, font=_FONT,
        xaxis={'range': [0, 110], 'gridcolor': _GRID, 'title': 'Suitability Score'},
        yaxis={'gridcolor': _GRID, 'autorange': 'reversed'},
        height=max(200, len(shown) * 50),
        margin=dict(l=30, r=30, t=50, b=20),
    )
    return fig
