# -*- coding: utf-8 -*-
"""
Verification script for SenseML Phase 2: Intelligence Layer.
Tests all five new engines on a mock dataset.
"""

import sys
import os

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

from core.profiler import DatasetProfiler
from core.quality import DataQualityEngine
from core.task_inference import TaskInferenceEngine
from core.target_recommender import TargetRecommender
from core.feature_analyzer import FeatureAnalyzer
from core.preprocessing_planner import PreprocessingPlanner
from core.model_recommender import ModelRecommender


def build_mock_dataset() -> pd.DataFrame:
    """Builds a realistic mock dataset with varied column types and issues."""
    np.random.seed(42)
    n = 200

    ids = [f"CUST_{i:04d}" for i in range(n)]
    age = np.random.normal(35, 10, n).astype(int)
    salary = np.random.exponential(50000, n)           # Right-skewed
    city = np.random.choice(["NYC", "LA", "Chicago", "Houston", "Phoenix"], n)
    gender = np.random.choice(["M", "F"], n)
    is_active = np.random.choice([True, False], n)
    target = np.random.choice([0, 1], n, p=[0.6, 0.4])  # Binary classification target
    constant_col = ["X"] * n

    # Correlated pair
    feature_a = np.random.normal(100, 15, n)
    feature_b = feature_a * 1.2 + np.random.normal(0, 2, n)

    # Outliers in salary
    salary[0] = 5_000_000
    salary[1] = 4_500_000

    df = pd.DataFrame({
        "CustomerID": ids,
        "Age": age,
        "Salary": salary,
        "City": city,
        "Gender": gender,
        "IsActive": is_active,
        "Feature_A": feature_a,
        "Feature_B": feature_b,
        "ConstantCol": constant_col,
        "Churn": target,
    })

    # Inject missing values
    df.loc[5:15, "Age"] = np.nan
    df.loc[20:30, "Salary"] = np.nan
    df.loc[50:55, "City"] = np.nan

    # Inject duplicate rows
    df = pd.concat([df, df.iloc[100:103]], ignore_index=True)

    return df


def main():
    print("=" * 60)
    print("    SenseML Phase 2 - Intelligence Layer Verification")
    print("=" * 60)

    # 1. Build dataset and run Phase 1 engines
    print("\n[1] Building mock dataset...")
    df = build_mock_dataset()
    print(f"    Shape: {df.shape}")

    print("\n[2] Running DatasetProfiler...")
    profile = DatasetProfiler.profile_dataset(df)
    print(f"    Rows={profile['dimensions']['rows']}, Cols={profile['dimensions']['columns']}")

    print("\n[3] Running DataQualityEngine...")
    quality = DataQualityEngine.evaluate_quality(df, profile)
    print(f"    Quality Score: {quality['quality_score']}/100")
    print(f"    Issues found: {quality['summary_stats']['total_issues']}")

    # 2. Target Recommender
    print("\n[4] Running TargetRecommender...")
    target_recs = TargetRecommender.recommend_targets(df, profile)
    print(f"    Candidates found: {len(target_recs)}")
    for i, c in enumerate(target_recs[:3]):
        print(f"      {i+1}. {c['column']} (score={c['score']}, type={c['data_type']})")
    assert len(target_recs) > 0, "Should find at least one target candidate"
    # Churn (binary, last column) should rank high
    churn_cand = [c for c in target_recs if c['column'] == 'Churn']
    assert len(churn_cand) > 0, "Churn column should be a candidate"
    print("    [PASS] TargetRecommender OK")

    # 3. Task Inference (with target)
    print("\n[5] Running TaskInferenceEngine (target=Churn)...")
    task_inf = TaskInferenceEngine.infer_tasks(df, profile, target_col="Churn")
    print(f"    Tasks inferred: {len(task_inf['tasks'])}")
    for t in task_inf['tasks']:
        print(f"      - {t['task']} ({t['confidence']}%)")
    assert len(task_inf['tasks']) > 0, "Should infer at least one task"
    assert task_inf['tasks'][0]['task'] == 'Binary Classification', (
        f"Expected Binary Classification first, got {task_inf['tasks'][0]['task']}")
    print("    [PASS] TaskInferenceEngine OK (supervised)")

    # 4. Task Inference (no target)
    print("\n[6] Running TaskInferenceEngine (no target)...")
    task_inf_unsup = TaskInferenceEngine.infer_tasks(df, profile, target_col=None)
    print(f"    Tasks inferred: {len(task_inf_unsup['tasks'])}")
    for t in task_inf_unsup['tasks']:
        print(f"      - {t['task']} ({t['confidence']}%)")
    assert len(task_inf_unsup['tasks']) > 0, "Should infer unsupervised tasks"
    task_names = [t['task'] for t in task_inf_unsup['tasks']]
    assert 'Clustering' in task_names or 'Anomaly Detection' in task_names, \
        "Should infer Clustering or Anomaly Detection when no target"
    print("    [PASS] TaskInferenceEngine OK (unsupervised)")

    # 5. Feature Analyzer
    print("\n[7] Running FeatureAnalyzer (target=Churn)...")
    feature_analysis = FeatureAnalyzer.analyse_features(df, profile, target_col="Churn")
    print(f"    Features analysed: {len(feature_analysis)}")
    roles = {fa['column']: fa['role'] for fa in feature_analysis}
    print(f"    Roles: {roles}")
    assert roles['CustomerID'] == 'Identifier', f"CustomerID should be Identifier, got {roles['CustomerID']}"
    assert roles['Churn'] == 'Target', f"Churn should be Target, got {roles['Churn']}"
    assert roles['ConstantCol'] == 'Constant', f"ConstantCol should be Constant, got {roles['ConstantCol']}"
    assert roles['Age'] == 'Numerical', f"Age should be Numerical, got {roles['Age']}"
    assert roles['City'] == 'Categorical', f"City should be Categorical, got {roles['City']}"
    # Check actions exist
    salary_fa = [fa for fa in feature_analysis if fa['column'] == 'Salary'][0]
    action_names = [a['action'] for a in salary_fa['recommended_actions']]
    print(f"    Salary actions: {action_names}")
    assert len(action_names) > 0, "Salary should have at least one action"
    print("    [PASS] FeatureAnalyzer OK")

    # 6. Preprocessing Planner
    print("\n[8] Running PreprocessingPlanner...")
    plan = PreprocessingPlanner.generate_plan(df, profile, quality, feature_analysis, target_col="Churn")
    print(f"    Summary: {plan['summary']}")
    assert plan['summary']['total_steps'] > 0, "Should have at least one preprocessing step"
    assert plan['summary']['columns_to_drop'] > 0, "Should recommend dropping at least CustomerID or ConstantCol"
    assert plan['summary']['columns_to_impute'] > 0, "Should recommend imputing missing values"
    assert plan['summary']['columns_to_encode'] > 0, "Should recommend encoding categorical columns"
    assert plan['summary']['columns_to_scale'] > 0, "Should recommend scaling numerical columns"
    print("    [PASS] PreprocessingPlanner OK")

    # 7. Model Recommender
    print("\n[9] Running ModelRecommender...")
    model_recs = ModelRecommender.recommend_models(task_inf, profile, quality, feature_analysis)
    print(f"    Models recommended: {len(model_recs)}")
    for m in model_recs:
        stars = "*" * m['star_rating']
        print(f"      - {m['name']} (score={m['suitability_score']}, {stars})")
    assert len(model_recs) >= 3, "Should recommend at least 3 classification algorithms"
    # Check sorting
    scores = [m['suitability_score'] for m in model_recs]
    assert scores == sorted(scores, reverse=True), "Models should be sorted by suitability descending"
    print("    [PASS] ModelRecommender OK")

    print("\n" + "=" * 60)
    print("    ALL INTELLIGENCE LAYER TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
