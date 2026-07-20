"""
Utility helpers for SenseML.
Includes code to generate premium Plotly charts styled to match the application theme.
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import Dict, Any


def create_quality_gauge_chart(score: float) -> go.Figure:
    """
    Creates a premium Plotly Gauge chart for the dataset Quality Score.
    """
    # Define colors based on score ranges
    if score >= 80:
        score_color = "#0D9488"  # Teal
    elif score >= 50:
        score_color = "#F59E0B"  # Amber/Orange
    else:
        score_color = "#EF4444"  # Red

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Dataset Quality Score", 'font': {'size': 18, 'color': '#F8FAFC'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94A3B8"},
            'bar': {'color': score_color},
            'bgcolor': "#1E293B",
            'borderwidth': 2,
            'bordercolor': "#334155",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(239, 68, 68, 0.15)'},
                {'range': [50, 80], 'color': 'rgba(245, 158, 11, 0.15)'},
                {'range': [80, 100], 'color': 'rgba(13, 148, 136, 0.15)'}
            ],
            'threshold': {
                'line': {'color': "#F8FAFC", 'width': 3},
                'thickness': 0.75,
                'value': score
            }
        }
    ))

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "#F8FAFC", 'family': "Inter, sans-serif"},
        height=280,
        margin=dict(l=30, r=30, t=50, b=20)
    )
    
    return fig


def create_correlation_heatmap(corr_dict: Dict[str, Any]) -> go.Figure:
    """
    Creates a premium Plotly Heatmap for the Pearson correlation matrix.
    """
    if not corr_dict:
        # Empty placeholder figure
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis={'visible': False},
            yaxis={'visible': False},
            annotations=[{
                'text': "Not enough numerical features for correlation.",
                'xref': "paper", 'yref': "paper", 'showarrow': False,
                'font': {'size': 16, 'color': '#94A3B8'}
            }]
        )
        return fig

    # Reconstruct DataFrame from dictionary
    corr_df = pd.DataFrame(corr_dict)
    
    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu",
        color_continuous_midpoint=0,
        labels=dict(color="Correlation")
    )

    fig.update_layout(
        title={
            'text': "Pearson Correlation Heatmap",
            'y': 0.95, 'x': 0.5,
            'xanchor': 'center', 'yanchor': 'top',
            'font': {'size': 18, 'color': '#F8FAFC'}
        },
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "#F8FAFC", 'family': "Inter, sans-serif"},
        xaxis={'tickangle': -45, 'gridcolor': '#1E293B'},
        yaxis={'gridcolor': '#1E293B'},
        height=450,
        margin=dict(l=50, r=50, t=80, b=50)
    )
    
    return fig


def create_missing_values_bar(column_summaries: Dict[str, Any]) -> go.Figure:
    """
    Creates a bar chart showing the percentage of missing values per column.
    Only shows columns with missing values > 0.
    """
    cols_with_missing = []
    missing_pcts = []
    
    for col, summary in column_summaries.items():
        pct = summary['missing_percentage']
        if pct > 0:
            cols_with_missing.append(col)
            missing_pcts.append(pct)
            
    if not cols_with_missing:
        # Empty placeholder for perfect dataset
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis={'visible': False},
            yaxis={'visible': False},
            annotations=[{
                'text': "Perfect Dataset! No missing values detected.",
                'xref': "paper", 'yref': "paper", 'showarrow': False,
                'font': {'size': 16, 'color': '#0D9488'}
            }]
        )
        return fig

    # Sort columns by missing percentage descending
    sorted_data = sorted(zip(cols_with_missing, missing_pcts), key=lambda x: x[1], reverse=True)
    cols_sorted, pcts_sorted = zip(*sorted_data)

    df_missing = pd.DataFrame({
        'Feature': cols_sorted,
        'Missing %': pcts_sorted
    })

    fig = px.bar(
        df_missing,
        x='Missing %',
        y='Feature',
        orientation='h',
        color='Missing %',
        color_continuous_scale=["#38BDF8", "#0D9488", "#EF4444"],
        labels={'Missing %': 'Missing %', 'Feature': ''}
    )

    fig.update_layout(
        title={
            'text': "Missing Values Distribution (%)",
            'font': {'size': 18, 'color': '#F8FAFC'}
        },
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "#F8FAFC", 'family': "Inter, sans-serif"},
        xaxis={'gridcolor': '#1E293B', 'range': [0, 100]},
        yaxis={'gridcolor': '#1E293B', 'autorange': 'reversed'},
        coloraxis_showscale=False,
        height=max(250, len(cols_with_missing) * 35),
        margin=dict(l=50, r=20, t=50, b=20)
    )
    
    return fig


def create_data_types_donut(types_summary: Dict[str, int]) -> go.Figure:
    """
    Creates a donut chart showing the distribution of column types in the dataset.
    """
    labels = []
    values = []
    
    mapping = {
        'numerical_count': 'Numerical',
        'categorical_count': 'Categorical',
        'boolean_count': 'Boolean',
        'datetime_count': 'Datetime'
    }
    
    for key, label in mapping.items():
        count = types_summary.get(key, 0)
        if count > 0:
            labels.append(label)
            values.append(count)

    colors = ['#38BDF8', '#818CF8', '#0D9488', '#F59E0B']

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=.5,
        marker=dict(colors=colors, line=dict(color='#0F172A', width=2))
    )])

    fig.update_layout(
        title={
            'text': "Feature Schema Breakdown",
            'font': {'size': 18, 'color': '#F8FAFC'},
            'y': 0.95, 'x': 0.5,
            'xanchor': 'center', 'yanchor': 'top'
        },
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "#F8FAFC", 'family': "Inter, sans-serif"},
        legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5),
        height=320,
        margin=dict(l=20, r=20, t=50, b=40)
    )
    
    return fig
