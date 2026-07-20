# -*- coding: utf-8 -*-
"""
Phase 3 Verification — tests the full SenseML Execution Layer end-to-end.
Tests pipeline generation, model training, evaluation, explainability,
code export, and download service.
"""

import sys
import os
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
from core.training_engine import TrainingEngine
from core.explainability import ExplainabilityEngine
from services.pipeline_service import PipelineGenerator
from services.code_exporter import CodeExporter
from services.download_service import DownloadService


def build_mock():
    np.random.seed(42)
    n = 200
    df = pd.DataFrame({
        "CustomerID": [f"C{i:04d}" for i in range(n)],
        "Age": np.random.normal(35, 10, n).astype(int),
        "Salary": np.random.exponential(50000, n),
        "City": np.random.choice(["NYC", "LA", "Chicago", "Houston"], n),
        "Gender": np.random.choice(["M", "F"], n),
        "IsActive": np.random.choice([True, False], n),
        "Score": np.random.normal(75, 15, n),
        "Churn": np.random.choice([0, 1], n, p=[0.6, 0.4]),
    })
    df.loc[5:15, "Age"] = np.nan
    df.loc[20:28, "Salary"] = np.nan
    df.loc[50:55, "City"] = np.nan
    return df


def main():
    print("=" * 64)
    print("   SenseML Phase 3 — Execution Layer Verification")
    print("=" * 64)

    # 1. Build dataset + Phase 1/2 engines
    print("\n[1] Building mock dataset...")
    df = build_mock()
    print(f"    Shape: {df.shape}")

    print("[2] Profiling...")
    profile = DatasetProfiler.profile_dataset(df)

    print("[3] Quality...")
    quality = DataQualityEngine.evaluate_quality(df, profile)
    print(f"    Score: {quality['quality_score']}")

    print("[4] Intelligence layer...")
    target_col = "Churn"
    task_inf = TaskInferenceEngine.infer_tasks(df, profile, target_col)
    target_recs = TargetRecommender.recommend_targets(df, profile)
    feature_analysis = FeatureAnalyzer.analyse_features(df, profile, target_col)
    preprocess_plan = PreprocessingPlanner.generate_plan(df, profile, quality, feature_analysis, target_col)
    model_recs = ModelRecommender.recommend_models(task_inf, profile, quality, feature_analysis)

    print(f"    Task: {task_inf['tasks'][0]['task']} ({task_inf['tasks'][0]['confidence']}%)")
    print(f"    Top model rec: {model_recs[0]['name']}")

    # 2. Pipeline Generator
    print("\n[5] Pipeline Generator...")
    X, y, drop_cols = PipelineGenerator.prepare_data(df, feature_analysis, preprocess_plan, target_col)
    print(f"    X shape: {X.shape}, y shape: {y.shape}")
    print(f"    Dropped: {drop_cols}")
    assert X.shape[1] < df.shape[1], "Should have fewer columns after dropping"
    assert target_col not in X.columns, "Target should not be in X"
    for dc in drop_cols:
        assert dc not in X.columns, f"Dropped col {dc} should not be in X"

    steps = PipelineGenerator.describe_pipeline(preprocess_plan, feature_analysis, "Random Forest", target_col)
    print(f"    Pipeline steps: {[s['step'] for s in steps]}")
    assert len(steps) >= 2, "Should have at least imputation + model steps"
    print("    [PASS] PipelineGenerator OK")

    # 3. Training Engine — Classification
    print("\n[6] Training Engine (Classification)...")
    transformers_list = PipelineGenerator._build_transformers(preprocess_plan, feature_analysis, drop_cols, target_col)
    from sklearn.compose import ColumnTransformer
    preprocessor = ColumnTransformer(transformers=transformers_list, remainder='passthrough')

    results = TrainingEngine.train_all(X, y, preprocessor, 'classification')
    leaderboard = results['leaderboard']
    best = results['best_model']
    pipelines = results['trained_pipelines']

    print(f"    Models trained: {len([m for m in leaderboard if m['status']=='success'])}")
    print(f"    Best model: {best}")

    successful = [m for m in leaderboard if m['status'] == 'success']
    assert len(successful) >= 3, f"Should train at least 3 models, got {len(successful)}"
    assert best is not None, "Should identify a best model"
    assert best in pipelines, "Best model should have a pipeline"

    # Check metrics
    first = successful[0]
    assert 'accuracy' in first['metrics'], "Should have accuracy"
    assert 'f1' in first['metrics'], "Should have F1"
    assert 'confusion_matrix' in first['metrics'], "Should have confusion matrix"
    print(f"    Best F1: {first['metrics']['f1']}")
    print("    [PASS] TrainingEngine Classification OK")

    # 4. Training Engine — Regression
    print("\n[7] Training Engine (Regression on 'Score')...")
    fa_reg = FeatureAnalyzer.analyse_features(df, profile, "Score")
    pp_reg = PreprocessingPlanner.generate_plan(df, profile, quality, fa_reg, "Score")
    X_reg, y_reg, dc_reg = PipelineGenerator.prepare_data(df, fa_reg, pp_reg, "Score")
    tl_reg = PipelineGenerator._build_transformers(pp_reg, fa_reg, dc_reg, "Score")
    pre_reg = ColumnTransformer(transformers=tl_reg, remainder='passthrough')
    res_reg = TrainingEngine.train_all(X_reg, y_reg, pre_reg, 'regression')
    reg_ok = [m for m in res_reg['leaderboard'] if m['status'] == 'success']
    print(f"    Regression models trained: {len(reg_ok)}")
    assert len(reg_ok) >= 3, "Should train regression models"
    assert 'r2' in reg_ok[0]['metrics'], "Should have R2"
    print(f"    Best R2: {reg_ok[0]['metrics']['r2']}")
    print("    [PASS] TrainingEngine Regression OK")

    # 5. Explainability Engine
    print("\n[8] Explainability Engine...")
    X_test = results.get('X_test')
    y_test = results.get('y_test')
    best_pipeline = pipelines[best]['pipeline']

    expl = ExplainabilityEngine.explain(best_pipeline, X_test, y_test, 'classification')
    assert expl['feature_importance'] is not None or expl['permutation_importance'] is not None, \
        "Should have at least one importance method"
    print(f"    Feature importance keys: {len(expl['feature_importance'] or {})}")
    print(f"    Permutation importance: {'Yes' if expl['permutation_importance'] else 'No'}")
    print(f"    Explanations: {len(expl['explanations'])}")
    for e in expl['explanations'][:2]:
        print(f"      - {e[:80]}...")

    # Test charts
    if expl['feature_importance']:
        fig = ExplainabilityEngine.plot_feature_importance(expl['feature_importance'])
        assert fig is not None, "Should create feature importance chart"

    model_entry = next(m for m in leaderboard if m['model'] == best and m['status'] == 'success')
    if 'confusion_matrix' in model_entry['metrics']:
        cm_fig = ExplainabilityEngine.plot_confusion_matrix(model_entry['metrics']['confusion_matrix'])
        assert cm_fig is not None, "Should create confusion matrix chart"

    roc_fig = ExplainabilityEngine.plot_roc_curve(best_pipeline, X_test, y_test)
    pr_fig = ExplainabilityEngine.plot_precision_recall_curve(best_pipeline, X_test, y_test)
    print(f"    ROC curve: {'Generated' if roc_fig else 'N/A'}")
    print(f"    PR curve: {'Generated' if pr_fig else 'N/A'}")
    print("    [PASS] ExplainabilityEngine OK")

    # 6. Code Exporter
    print("\n[9] Code Exporter...")
    code = CodeExporter.generate_code(
        preprocess_plan, feature_analysis, best, 'classification', target_col, "dataset.csv")
    assert len(code) > 200, "Generated code should be substantial"
    assert "Pipeline" in code, "Code should reference Pipeline"
    assert "fit" in code, "Code should contain fit"
    assert target_col in code, "Code should reference target column"
    assert "predict" in code, "Code should contain predict"
    print(f"    Code length: {len(code)} characters")
    print("    [PASS] CodeExporter OK")

    # 7. Download Service
    print("\n[10] Download Service...")
    pkl_bytes = DownloadService.pickle_object(best_pipeline)
    assert len(pkl_bytes) > 100, "Pickle should produce bytes"

    csv_bytes = DownloadService.dataframe_to_csv_bytes(df)
    assert len(csv_bytes) > 100, "CSV export should produce bytes"

    qr_html = DownloadService.generate_quality_report_html(quality, profile, "test.csv")
    assert "<html>" in qr_html, "Should produce HTML"
    assert str(quality['quality_score']) in qr_html, "Report should contain quality score"

    eval_html = DownloadService.generate_evaluation_report_html(results, 'classification', "test.csv")
    assert "<html>" in eval_html, "Should produce evaluation HTML"
    assert best in eval_html, "Report should contain best model name"
    print("    [PASS] DownloadService OK")

    # 8. Clustering test
    print("\n[11] Clustering test...")
    task_inf_unsup = TaskInferenceEngine.infer_tasks(df, profile, None)
    fa_unsup = FeatureAnalyzer.analyse_features(df, profile, None)
    pp_unsup = PreprocessingPlanner.generate_plan(df, profile, quality, fa_unsup, None)
    X_clust, _, dc_clust = PipelineGenerator.prepare_data(df, fa_unsup, pp_unsup, None)
    tl_clust = PipelineGenerator._build_transformers(pp_unsup, fa_unsup, dc_clust, None)
    pre_clust = ColumnTransformer(transformers=tl_clust, remainder='passthrough')
    res_clust = TrainingEngine.train_all(X_clust, None, pre_clust, 'clustering')
    clust_ok = [m for m in res_clust['leaderboard'] if m['status'] == 'success']
    print(f"    Clustering models: {len(clust_ok)}")
    assert len(clust_ok) >= 1, "Should train at least 1 clustering model"
    first_clust = clust_ok[0]
    print(f"    Best silhouette: {first_clust['metrics'].get('silhouette', 'N/A')}")
    print("    [PASS] Clustering OK")

    print("\n" + "=" * 64)
    print("   ALL PHASE 3 TESTS PASSED!")
    print("=" * 64)


if __name__ == "__main__":
    main()
