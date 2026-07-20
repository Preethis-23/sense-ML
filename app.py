"""
SenseML main application — the complete Streamlit UI.
Implements all pages: Landing, Home Dashboard, Dataset Profiler, Data Quality,
ML Task Analysis, Recommendations, Preprocessing Plan, Model Training,
Explainability, Predictions, Project Summary, Downloads, and Code Export.
"""

import os
import io
import pickle
import streamlit as st
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional

import config
from services.upload_service import UploadService, UploadError
from services.pipeline_service import PipelineGenerator
from services.code_exporter import CodeExporter
from services.download_service import DownloadService
from core.profiler import DatasetProfiler
from core.quality import DataQualityEngine
from core.task_inference import TaskInferenceEngine
from core.target_recommender import TargetRecommender
from core.feature_analyzer import FeatureAnalyzer
from core.preprocessing_planner import PreprocessingPlanner
from core.model_recommender import ModelRecommender
from core.training_engine import TrainingEngine
from core.explainability import ExplainabilityEngine
from utils import helpers
from utils import intelligence_charts as icharts

# ============================================================
# Page Config & CSS
# ============================================================
st.set_page_config(page_title=config.APP_NAME, page_icon=config.APP_ICON,
                   layout="wide", initial_sidebar_state="expanded")

css_path = os.path.join(os.path.dirname(__file__), "assets", "custom.css")
if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
else:
    st.markdown("<style>.stApp{background:#020617;color:#F8FAFC;}h1{background:linear-gradient(135deg,#38BDF8,#0D9488);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}</style>", unsafe_allow_html=True)

# ============================================================
# Session State
# ============================================================
_DEFAULTS = {
    config.STATE_DF: None, config.STATE_FILENAME: "", config.STATE_FILESIZE: "",
    config.STATE_PROFILE: None, config.STATE_QUALITY: None,
    config.STATE_TARGET_COL: None, config.STATE_TASK_INFERENCE: None,
    config.STATE_TARGET_RECS: None, config.STATE_FEATURE_ANALYSIS: None,
    config.STATE_PREPROCESS_PLAN: None, config.STATE_MODEL_RECS: None,
    config.STATE_TRAINING_RESULTS: None, config.STATE_BEST_MODEL_NAME: None,
    config.STATE_TRAINED_PIPELINES: None, config.STATE_PREDICTIONS: None,
    config.STATE_PREPROCESS_OVERRIDES: None, config.STATE_EXPORTED_CODE: None,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_app_state():
    for k, v in _DEFAULTS.items():
        st.session_state[k] = v
    for extra in ["uploader_key", "prediction_uploader"]:
        if extra in st.session_state:
            del st.session_state[extra]


def _run_intelligence():
    df = st.session_state[config.STATE_DF]
    profile = st.session_state[config.STATE_PROFILE]
    quality = st.session_state[config.STATE_QUALITY]
    tc = st.session_state[config.STATE_TARGET_COL]
    st.session_state[config.STATE_TARGET_RECS] = TargetRecommender.recommend_targets(df, profile)
    st.session_state[config.STATE_TASK_INFERENCE] = TaskInferenceEngine.infer_tasks(df, profile, tc)
    st.session_state[config.STATE_FEATURE_ANALYSIS] = FeatureAnalyzer.analyse_features(df, profile, tc)
    st.session_state[config.STATE_PREPROCESS_PLAN] = PreprocessingPlanner.generate_plan(
        df, profile, quality, st.session_state[config.STATE_FEATURE_ANALYSIS], tc)
    st.session_state[config.STATE_MODEL_RECS] = ModelRecommender.recommend_models(
        st.session_state[config.STATE_TASK_INFERENCE], profile, quality,
        st.session_state[config.STATE_FEATURE_ANALYSIS])


# ============================================================
# Helpers
# ============================================================
def mc(label, value, sub="", severity=""):
    s = f"severity-{severity.lower()}" if severity else ""
    return f'<div class="metric-card {s}"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-sub">{sub}</div></div>'


# ============================================================
# Sidebar
# ============================================================
_ALL_PAGES = [
    "🏠 Home", "📊 Profiler", "🛡️ Quality", "🔬 ML Tasks",
    "🤖 Recommendations", "🔧 Preprocessing", "⚡ Train Models",
    "📈 Explainability", "🔮 Predictions", "📋 Summary", "💾 Downloads",
]

with st.sidebar:
    logo_path = os.path.join(os.path.dirname(__file__), "assets", "logo.png")
    if os.path.exists(logo_path):
        st.image(logo_path, use_container_width=True)
    else:
        st.markdown(f"<h2 style='text-align:center;color:{config.COLOR_PRIMARY};'>{config.APP_ICON} {config.APP_NAME}</h2>", unsafe_allow_html=True)
    st.markdown("<hr style='margin:10px 0;border-color:#1E293B;'/>", unsafe_allow_html=True)

    if st.session_state[config.STATE_DF] is not None:
        st.markdown(f"📄 `{st.session_state[config.STATE_FILENAME]}`")
        st.markdown(f"📦 `{st.session_state[config.STATE_FILESIZE]}`")
        st.markdown("<hr style='margin:8px 0;border-color:#1E293B;'/>", unsafe_allow_html=True)

        selected_page = st.radio("Navigation", options=_ALL_PAGES, label_visibility="collapsed")
        st.markdown("<hr style='margin:8px 0;border-color:#1E293B;'/>", unsafe_allow_html=True)

        st.markdown("##### Target Column")
        all_cols = list(st.session_state[config.STATE_DF].columns)
        opts = ["(None — Unsupervised)"] + all_cols
        cur = st.session_state[config.STATE_TARGET_COL]
        idx = opts.index(cur) if cur in opts else 0
        chosen = st.selectbox("target", options=opts, index=idx, label_visibility="collapsed")
        new_t = None if chosen == "(None — Unsupervised)" else chosen
        if new_t != st.session_state[config.STATE_TARGET_COL]:
            st.session_state[config.STATE_TARGET_COL] = new_t
            st.session_state[config.STATE_TRAINING_RESULTS] = None
            _run_intelligence()
            st.rerun()

        st.markdown("<hr style='margin:8px 0;border-color:#1E293B;'/>", unsafe_allow_html=True)
        if st.button("🔄 Reset", use_container_width=True):
            reset_app_state()
            st.rerun()
    else:
        st.info("Upload a dataset to begin.")

# ============================================================
# Landing Page
# ============================================================
if st.session_state[config.STATE_DF] is None:
    st.markdown("<h1 style='text-align:center;font-size:3rem;'>SenseML</h1>", unsafe_allow_html=True)
    st.markdown(f"<p class='subtitle-text' style='text-align:center;'>{config.APP_SUBTITLE}</p>", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload", type=["csv", "xlsx"], key="uploader_key", label_visibility="collapsed")
    if uploaded:
        try:
            with st.spinner("Processing..."):
                fb = uploaded.read()
                fn = uploaded.name
                sz = len(fb)
                fs = f"{sz/1024:.1f} KB" if sz < 1048576 else f"{sz/1048576:.1f} MB"
                if sz > config.MAX_FILE_SIZE_MB * 1048576:
                    raise UploadError(f"File exceeds {config.MAX_FILE_SIZE_MB} MB.")
                df = UploadService.load_dataset(fb, fn)
                profile = DatasetProfiler.profile_dataset(df)
                quality = DataQualityEngine.evaluate_quality(df, profile)
                st.session_state.update({
                    config.STATE_DF: df, config.STATE_FILENAME: fn, config.STATE_FILESIZE: fs,
                    config.STATE_PROFILE: profile, config.STATE_QUALITY: quality,
                    config.STATE_TARGET_COL: None,
                })
                _run_intelligence()
                st.rerun()
        except UploadError as e:
            st.error(f"❌ {e}")
        except Exception as e:
            st.error(f"❌ {e}")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(mc("Profiling", "Instant", "Schemas, correlations, stats"), unsafe_allow_html=True)
    with c2:
        st.markdown(mc("Quality", "0-100 Score", "Outliers, duplicates, mixed types"), unsafe_allow_html=True)
    with c3:
        st.markdown(mc("Intelligence", "Full Pipeline", "Task inference to model training"), unsafe_allow_html=True)
    st.stop()

# ============================================================
# Data loaded — resolve variables
# ============================================================
df = st.session_state[config.STATE_DF]
profile = st.session_state[config.STATE_PROFILE]
quality = st.session_state[config.STATE_QUALITY]
tc = st.session_state[config.STATE_TARGET_COL]
task_inf = st.session_state[config.STATE_TASK_INFERENCE]
fa = st.session_state[config.STATE_FEATURE_ANALYSIS]
pp = st.session_state[config.STATE_PREPROCESS_PLAN]
mr = st.session_state[config.STATE_MODEL_RECS]
tr = st.session_state[config.STATE_TRAINING_RESULTS]

# ============================================================
# PAGE: Home
# ============================================================
if selected_page == "🏠 Home":
    st.markdown("<h1>Dataset Overview</h1>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(mc("Rows", f"{profile['dimensions']['rows']:,}", ""), unsafe_allow_html=True)
    with c2: st.markdown(mc("Columns", f"{profile['dimensions']['columns']}", ""), unsafe_allow_html=True)
    with c3: st.markdown(mc("Memory", profile['dimensions']['memory_usage'], ""), unsafe_allow_html=True)
    with c4:
        d = profile['dimensions']
        st.markdown(mc("Duplicates", f"{d['duplicate_rows']:,}", f"{d['duplicate_percentage']}%",
                       "warning" if d['duplicate_rows'] else ""), unsafe_allow_html=True)
    lc, rc = st.columns(2)
    with lc:
        st.plotly_chart(helpers.create_data_types_donut(profile['column_types_summary']), use_container_width=True)
    with rc:
        st.markdown("### Schema")
        st.table(pd.DataFrame({"Type": ["Numerical","Categorical","Boolean","Datetime"],
                                "Count": [profile['column_types_summary'][k] for k in
                                          ['numerical_count','categorical_count','boolean_count','datetime_count']]}))
    st.markdown("### Preview")
    st.dataframe(df.head(10), use_container_width=True)

# ============================================================
# PAGE: Profiler
# ============================================================
elif selected_page == "📊 Profiler":
    st.markdown("<h1>Dataset Profiler</h1>", unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["🔢 Numerical", "🔤 Categorical", "📈 Correlation", "❓ Missing"])
    with t1:
        ncols = profile['columns_by_type']['Numerical']
        if ncols:
            rows = {}
            for c in ncols:
                s = profile['column_summaries'][c]
                rows[c] = {"Missing": f"{s['missing_count']}({s['missing_percentage']}%)",
                           "Mean": f"{s['mean']:.3f}" if s['mean'] else "N/A",
                           "Std": f"{s['std']:.3f}" if s['std'] else "N/A",
                           "Min": f"{s['min']:.3f}" if s['min'] else "N/A",
                           "Median": f"{s['50%']:.3f}" if s['50%'] else "N/A",
                           "Max": f"{s['max']:.3f}" if s['max'] else "N/A"}
            st.dataframe(pd.DataFrame(rows).T, use_container_width=True)
        else:
            st.info("No numerical columns.")
    with t2:
        other = profile['columns_by_type']['Categorical'] + profile['columns_by_type']['Boolean'] + profile['columns_by_type']['Datetime']
        if other:
            rows = {}
            for c in other:
                s = profile['column_summaries'][c]
                rows[c] = {"Class": profile['column_types'][c], "Missing": f"{s['missing_count']}({s['missing_percentage']}%)",
                           "Uniques": s['unique_count'], "Top": s.get('top_value','N/A')}
            st.dataframe(pd.DataFrame(rows).T, use_container_width=True)
        else:
            st.info("No categorical columns.")
    with t3:
        corr = profile['correlation_matrix']
        if corr and len(profile['columns_by_type']['Numerical']) > 1:
            st.plotly_chart(helpers.create_correlation_heatmap(corr), use_container_width=True)
        else:
            st.info("Need 2+ numerical columns.")
    with t4:
        st.plotly_chart(helpers.create_missing_values_bar(profile['column_summaries']), use_container_width=True)

# ============================================================
# PAGE: Quality
# ============================================================
elif selected_page == "🛡️ Quality":
    st.markdown("<h1>Data Quality Report</h1>", unsafe_allow_html=True)
    c1, c2 = st.columns([2,3])
    with c1:
        st.plotly_chart(helpers.create_quality_gauge_chart(quality['quality_score']), use_container_width=True)
    with c2:
        s1, s2, s3 = st.columns(3)
        for col, (lbl, key) in zip([s1,s2,s3], [("Critical","Critical"),("Warning","Warning"),("Info","Info")]):
            cnt = quality['severity_summary'][key]
            sev = key.lower() if cnt else ""
            col.markdown(mc(lbl, str(cnt), "", sev), unsafe_allow_html=True)
        sc = quality['quality_score']
        (st.success if sc >= 85 else st.warning if sc >= 50 else st.error)(
            f"{'✅ Excellent' if sc>=85 else '⚠️ Fair' if sc>=50 else '🚨 Poor'} — Score: {sc}")

    with st.expander("Deduction Breakdown"):
        dd = [{"Category": k, "Points": f"-{v}"} for k, v in quality['deductions'].items() if v > 0]
        st.table(pd.DataFrame(dd)) if dd else st.success("No deductions!")

    if quality['issues']:
        grouped: Dict[str, list] = {}
        for i in quality['issues']:
            grouped.setdefault(i['type'], []).append(i)
        for itype, items in grouped.items():
            ico = "🚨" if any(i['severity']=='Critical' for i in items) else "⚠️"
            with st.expander(f"{ico} {itype} ({len(items)})"):
                st.table(pd.DataFrame([{"Column": i['column'], "Severity": i['severity'],
                                        "Issue": i['description'], "Fix": i['recommendation']} for i in items]))

# ============================================================
# PAGE: ML Tasks
# ============================================================
elif selected_page == "🔬 ML Tasks":
    st.markdown("<h1>ML Task Analysis</h1>", unsafe_allow_html=True)
    if tc:
        st.markdown(mc("Target", tc, "Change in sidebar"), unsafe_allow_html=True)
    else:
        st.info("No target selected — showing unsupervised inference.")

    if task_inf and task_inf['tasks']:
        cl, cr = st.columns([3,2])
        with cl:
            st.plotly_chart(icharts.create_task_confidence_bar(task_inf['tasks']), use_container_width=True)
        with cr:
            for i, t in enumerate(task_inf['tasks']):
                clr = "#0D9488" if t['confidence']>=70 else "#F59E0B" if t['confidence']>=40 else "#EF4444"
                st.markdown(f"**{i+1}. {t.get('icon','')} {t['task']}** <span style='color:{clr};font-weight:700'>{t['confidence']}%</span>", unsafe_allow_html=True)
                st.caption(t['reason'])
                st.progress(t['confidence']/100)

    tr_recs = st.session_state[config.STATE_TARGET_RECS]
    if tr_recs:
        st.markdown("---")
        st.markdown("### Target Candidates")
        st.plotly_chart(icharts.create_target_candidates_bar(tr_recs), use_container_width=True)

# ============================================================
# PAGE: Recommendations
# ============================================================
elif selected_page == "🤖 Recommendations":
    st.markdown("<h1>AI Recommendations</h1>", unsafe_allow_html=True)
    primary = task_inf['tasks'][0] if task_inf and task_inf['tasks'] else None
    top_m = mr[0] if mr else None
    m1, m2, m3, m4 = st.columns(4)
    with m1: st.markdown(mc("Health", f"{quality['quality_score']}%", "Quality"), unsafe_allow_html=True)
    with m2: st.markdown(mc("Task", primary['task'] if primary else "—", f"{primary['confidence']}%" if primary else ""), unsafe_allow_html=True)
    with m3: st.markdown(mc("Top Model", top_m['name'] if top_m else "—", f"{top_m['suitability_score']:.0f}" if top_m else ""), unsafe_allow_html=True)
    with m4: st.markdown(mc("Steps", str(pp['summary']['total_steps']) if pp else "0", "Preprocessing"), unsafe_allow_html=True)

    if mr:
        st.plotly_chart(icharts.create_model_suitability_chart(mr), use_container_width=True)
        for m in mr:
            stars = "★"*m['star_rating'] + "☆"*(5-m['star_rating'])
            with st.expander(f"{stars} {m['name']} — {m['suitability_score']:.0f}"):
                st.markdown(f"**Family:** {m['family']}")
                st.progress(m['suitability_score']/100)
                a, d = st.columns(2)
                with a:
                    st.markdown("**✅ Advantages**")
                    for x in m['advantages']: st.markdown(f"- {x}")
                with d:
                    st.markdown("**❌ Disadvantages**")
                    for x in m['disadvantages']: st.markdown(f"- {x}")
                st.markdown(f"**Why:** {m['dataset_rationale']}")

    if fa:
        st.markdown("---")
        st.markdown("### Feature Analysis")
        st.plotly_chart(icharts.create_feature_role_donut(fa), use_container_width=True)
        fa_rows = [{"Feature": f['column'], "Role": f['role'], "Missing%": f['missing_percentage'],
                     "Actions": " → ".join(a['action'] for a in f['recommended_actions'])} for f in fa]
        st.dataframe(pd.DataFrame(fa_rows), use_container_width=True)

# ============================================================
# PAGE: Preprocessing
# ============================================================
elif selected_page == "🔧 Preprocessing":
    st.markdown("<h1>Preprocessing Plan</h1>", unsafe_allow_html=True)
    if pp:
        st.plotly_chart(icharts.create_preprocessing_summary_bar(pp['summary']), use_container_width=True)
        sm = pp['summary']
        s1, s2, s3 = st.columns(3)
        with s1: st.markdown(mc("Total Steps", str(sm['total_steps']), ""), unsafe_allow_html=True)
        with s2: st.markdown(mc("Drops", str(sm['columns_to_drop']), "ID+Const+Corr"), unsafe_allow_html=True)
        with s3: st.markdown(mc("Imputation", str(sm['columns_to_impute']), "Missing fixes"), unsafe_allow_html=True)
        tabs = st.tabs(["🩹 Missing", "🏷️ Encoding", "📐 Scaling", "✂️ Drops", "📊 Outliers", "📈 Skewness"])
        sections = ['missing_values', 'encoding', 'scaling', 'feature_selection', 'outlier_handling', 'skewness_correction']
        labels = ['Missing Values', 'Encoding', 'Scaling', 'Feature Selection', 'Outlier Handling', 'Skewness']
        for tab, key, lbl in zip(tabs, sections, labels):
            with tab:
                data = pp.get(key, [])
                if data:
                    pri_map = {'High': '🔴', 'Medium': '🟡', 'Low': '🟢'}
                    st.table(pd.DataFrame([{"Column": d['column'], "Strategy": d['strategy'],
                                            "Priority": f"{pri_map.get(d['priority'],'⚪')} {d['priority']}"} for d in data]))
                    with st.expander(f"Reasoning"):
                        for d in data:
                            st.markdown(f"**`{d['column']}`** → *{d['strategy']}*")
                            st.caption(d['reason'])
                else:
                    st.success(f"No {lbl.lower()} actions needed.")

# ============================================================
# PAGE: Train Models
# ============================================================
elif selected_page == "⚡ Train Models":
    st.markdown("<h1>Model Training</h1>", unsafe_allow_html=True)

    if not tc:
        st.warning("⚠️ Select a target column in the sidebar to train supervised models.")
        st.info("For unsupervised (clustering), select 'None' and proceed.")

    # Determine task type
    if task_inf and task_inf['tasks']:
        primary_task = task_inf['tasks'][0]['task']
    else:
        primary_task = "Clustering" if not tc else "Binary Classification"

    task_lower = primary_task.lower()
    if 'classif' in task_lower:
        task_type = 'classification'
    elif 'regress' in task_lower:
        task_type = 'regression'
    else:
        task_type = 'clustering'

    st.markdown(mc("Inferred Task", primary_task, task_type.title()), unsafe_allow_html=True)

    # Pipeline preview
    if pp and fa:
        best_model_name = mr[0]['name'] if mr else "Random Forest"
        steps = PipelineGenerator.describe_pipeline(pp, fa, best_model_name, tc)
        st.markdown("### Pipeline Preview")
        step_text = "  →  ".join([f"{s['icon']} {s['step']}" for s in steps])
        st.markdown(f"**{step_text}**")

    if st.button("🚀 Train All Models", use_container_width=True, type="primary"):
        if task_type in ('classification', 'regression') and not tc:
            st.error("Select a target column first.")
        else:
            with st.spinner("Training models... This may take a minute."):
                X, y, drop_cols = PipelineGenerator.prepare_data(df, fa, pp, tc)

                # Build a fresh ColumnTransformer from the preprocessing plan
                transformers_list = PipelineGenerator._build_transformers(pp, fa, drop_cols, tc)
                from sklearn.compose import ColumnTransformer
                preprocessor = ColumnTransformer(transformers=transformers_list, remainder='passthrough')

                progress_bar = st.progress(0)
                status_text = st.empty()

                def update_progress(current, total, name):
                    pct = current / total if total > 0 else 1.0
                    progress_bar.progress(pct)
                    status_text.text(f"Training: {name} ({current}/{total})")

                results = TrainingEngine.train_all(X, y, preprocessor, task_type, update_progress)
                st.session_state[config.STATE_TRAINING_RESULTS] = results
                st.session_state[config.STATE_BEST_MODEL_NAME] = results.get('best_model')
                st.session_state[config.STATE_TRAINED_PIPELINES] = results.get('trained_pipelines', {})

                progress_bar.progress(1.0)
                status_text.text("✅ All models trained!")
                st.rerun()

    # Show results if available
    if tr:
        st.markdown("---")
        st.markdown("### Model Leaderboard")
        best = tr.get('best_model', '')

        leader = tr['leaderboard']
        if task_type == 'classification':
            metric_cols = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
            sort_by = 'f1'
        elif task_type == 'regression':
            metric_cols = ['mae', 'rmse', 'r2']
            sort_by = 'r2'
        else:
            metric_cols = ['silhouette', 'davies_bouldin', 'n_clusters']
            sort_by = 'silhouette'

        lb_rows = []
        for m in leader:
            if m['status'] != 'success':
                continue
            row = {"Model": ("🏆 " + m['model']) if m['model'] == best else m['model']}
            for mk in metric_cols:
                val = m['metrics'].get(mk)
                row[mk.upper()] = f"{val:.4f}" if val is not None else "N/A"
            row["Time(s)"] = m['metrics'].get('training_time', 'N/A')
            cv = m['metrics'].get('cv_mean')
            row["CV Mean"] = f"{cv:.4f}" if cv is not None else "N/A"
            lb_rows.append(row)

        if lb_rows:
            st.dataframe(pd.DataFrame(lb_rows), use_container_width=True, height=400)
            st.success(f"🏆 Best Model: **{best}**")

# ============================================================
# PAGE: Explainability
# ============================================================
elif selected_page == "📈 Explainability":
    st.markdown("<h1>Model Explainability</h1>", unsafe_allow_html=True)

    if not tr or not tr.get('trained_pipelines'):
        st.warning("Train models first on the ⚡ Train Models page.")
    else:
        pipelines = tr['trained_pipelines']
        model_names = list(pipelines.keys())
        best = tr.get('best_model', model_names[0])
        chosen_model = st.selectbox("Select model to explain:", model_names,
                                     index=model_names.index(best) if best in model_names else 0)

        pipe_data = pipelines[chosen_model]
        pipeline = pipe_data['pipeline']
        task_type = tr.get('task_type', 'classification')

        if task_type in ('classification', 'regression'):
            X_test = tr.get('X_test')
            y_test = tr.get('y_test')

            if X_test is not None and y_test is not None:
                with st.spinner("Generating explanations..."):
                    expl = ExplainabilityEngine.explain(pipeline, X_test, y_test, task_type)

                # Feature importance
                if expl['feature_importance']:
                    st.plotly_chart(ExplainabilityEngine.plot_feature_importance(
                        expl['feature_importance'], f"Feature Importance — {chosen_model}"), use_container_width=True)

                # Permutation importance
                if expl['permutation_importance']:
                    with st.expander("📊 Permutation Importance"):
                        st.plotly_chart(ExplainabilityEngine.plot_feature_importance(
                            expl['permutation_importance'], "Permutation Importance"), use_container_width=True)

                # Explanations in English
                if expl['explanations']:
                    st.markdown("### Plain English Explanations")
                    for e in expl['explanations']:
                        st.markdown(f"- {e}")

                # Classification-specific charts
                if task_type == 'classification':
                    c1, c2 = st.columns(2)
                    y_pred = pipeline.predict(X_test)
                    cm = tr['leaderboard']
                    # Find confusion matrix for this model
                    model_entry = next((m for m in cm if m['model'] == chosen_model and m['status'] == 'success'), None)
                    if model_entry and 'confusion_matrix' in model_entry['metrics']:
                        with c1:
                            st.plotly_chart(ExplainabilityEngine.plot_confusion_matrix(
                                model_entry['metrics']['confusion_matrix']), use_container_width=True)
                    roc_fig = ExplainabilityEngine.plot_roc_curve(pipeline, X_test, y_test)
                    if roc_fig:
                        with c2:
                            st.plotly_chart(roc_fig, use_container_width=True)

                    pr_fig = ExplainabilityEngine.plot_precision_recall_curve(pipeline, X_test, y_test)
                    if pr_fig:
                        st.plotly_chart(pr_fig, use_container_width=True)

                elif task_type == 'regression':
                    y_pred = pipeline.predict(X_test)
                    st.plotly_chart(ExplainabilityEngine.plot_residuals(y_test, y_pred), use_container_width=True)
        else:
            st.info("Explainability for clustering is limited. View silhouette scores on the training page.")

# ============================================================
# PAGE: Predictions
# ============================================================
elif selected_page == "🔮 Predictions":
    st.markdown("<h1>Prediction Interface</h1>", unsafe_allow_html=True)

    if not tr or not tr.get('trained_pipelines'):
        st.warning("Train models first.")
    else:
        pipelines = tr['trained_pipelines']
        best = tr.get('best_model', list(pipelines.keys())[0])
        chosen = st.selectbox("Model:", list(pipelines.keys()),
                               index=list(pipelines.keys()).index(best) if best in pipelines else 0)

        st.markdown("### Upload New Data")
        pred_file = st.file_uploader("Upload data for prediction", type=["csv", "xlsx"], key="prediction_uploader")

        if pred_file:
            try:
                fb = pred_file.read()
                fn = pred_file.name
                new_df = UploadService.load_dataset(fb, fn)

                # Drop same columns as training
                drop_cols_list = PipelineGenerator._get_drop_columns(pp, fa, tc)
                cols_to_drop = [c for c in drop_cols_list if c in new_df.columns]
                if tc and tc in new_df.columns:
                    cols_to_drop.append(tc)
                X_new = new_df.drop(columns=cols_to_drop, errors='ignore')

                pipe_data = pipelines[chosen]
                pipeline = pipe_data['pipeline']

                with st.spinner("Generating predictions..."):
                    preds = pipeline.predict(X_new)

                    # Decode labels if needed
                    le = pipe_data.get('label_encoder')
                    if le is not None:
                        try:
                            preds = le.inverse_transform(preds)
                        except Exception:
                            pass

                    result_df = new_df.copy()
                    result_df['Prediction'] = preds
                    st.session_state[config.STATE_PREDICTIONS] = result_df

                st.success(f"✅ Generated {len(preds)} predictions!")
                st.dataframe(result_df.head(20), use_container_width=True)

                csv_bytes = DownloadService.dataframe_to_csv_bytes(result_df)
                st.download_button("📥 Download Predictions CSV", csv_bytes, "predictions.csv", "text/csv")

            except Exception as e:
                st.error(f"❌ {e}")

# ============================================================
# PAGE: Summary
# ============================================================
elif selected_page == "📋 Summary":
    st.markdown("<h1>Project Summary</h1>", unsafe_allow_html=True)

    # Top metrics
    m1, m2, m3, m4 = st.columns(4)
    with m1: st.markdown(mc("Rows", f"{profile['dimensions']['rows']:,}", ""), unsafe_allow_html=True)
    with m2: st.markdown(mc("Quality", f"{quality['quality_score']}%", ""), unsafe_allow_html=True)
    with m3:
        task_name = task_inf['tasks'][0]['task'] if task_inf and task_inf['tasks'] else "—"
        st.markdown(mc("Task", task_name, ""), unsafe_allow_html=True)
    with m4:
        best_m = tr.get('best_model', "Not trained") if tr else "Not trained"
        st.markdown(mc("Best Model", best_m, ""), unsafe_allow_html=True)

    st.markdown("---")

    # Dataset Summary
    with st.expander("📊 Dataset Summary", expanded=True):
        st.markdown(f"**File:** `{st.session_state[config.STATE_FILENAME]}`")
        st.markdown(f"**Shape:** {profile['dimensions']['rows']:,} rows × {profile['dimensions']['columns']} columns")
        st.markdown(f"**Memory:** {profile['dimensions']['memory_usage']}")
        st.markdown(f"**Duplicates:** {profile['dimensions']['duplicate_rows']:,}")

    # Quality
    with st.expander("🛡️ Quality Score"):
        st.plotly_chart(helpers.create_quality_gauge_chart(quality['quality_score']), use_container_width=True)

    # Pipeline
    if pp and fa:
        with st.expander("🔧 Recommended Pipeline"):
            best_name = mr[0]['name'] if mr else "Random Forest"
            steps = PipelineGenerator.describe_pipeline(pp, fa, best_name, tc)
            for s in steps:
                st.markdown(f"**{s['icon']} {s['step']}** — {s['description']}")

    # Training Results
    if tr:
        with st.expander("🏆 Training Results"):
            best = tr.get('best_model')
            st.markdown(f"**Best Model:** `{best}`")
            best_entry = next((m for m in tr['leaderboard'] if m['model'] == best), None)
            if best_entry and best_entry['status'] == 'success':
                for k, v in best_entry['metrics'].items():
                    if k not in ('confusion_matrix', 'training_time'):
                        st.markdown(f"- **{k.upper()}:** {v}")

    # Warnings
    crit = quality['severity_summary']['Critical']
    warn = quality['severity_summary']['Warning']
    if crit or warn:
        with st.expander("⚠️ Warnings"):
            if crit:
                st.error(f"{crit} critical issue(s) detected.")
            if warn:
                st.warning(f"{warn} warning(s) detected.")

# ============================================================
# PAGE: Downloads
# ============================================================
elif selected_page == "💾 Downloads":
    st.markdown("<h1>Download Center</h1>", unsafe_allow_html=True)

    st.markdown("### Reports")
    c1, c2 = st.columns(2)
    with c1:
        qr_html = DownloadService.generate_quality_report_html(
            quality, profile, st.session_state[config.STATE_FILENAME])
        st.download_button("📥 Quality Report (HTML)", qr_html.encode('utf-8'),
                           "quality_report.html", "text/html")
    with c2:
        if pp:
            pp_text = ""
            for section, items in pp.items():
                if section == 'summary':
                    continue
                if isinstance(items, list) and items:
                    pp_text += f"\n{'='*40}\n{section.upper()}\n{'='*40}\n"
                    for item in items:
                        pp_text += f"\n{item['column']} -> {item['strategy']}\n  {item['reason']}\n"
            st.download_button("📥 Preprocessing Report", pp_text.encode('utf-8'),
                               "preprocessing_report.txt", "text/plain")

    if tr and tr.get('trained_pipelines'):
        st.markdown("### Models & Pipelines")
        pipelines = tr['trained_pipelines']
        best = tr.get('best_model', list(pipelines.keys())[0])

        for name, data in pipelines.items():
            try:
                pkl = DownloadService.pickle_object(data['pipeline'])
                label = f"📥 {name} Pipeline (.pkl)" + (" 🏆" if name == best else "")
                st.download_button(label, pkl, f"{name.lower().replace(' ','_')}_pipeline.pkl",
                                   "application/octet-stream", key=f"dl_{name}")
            except Exception:
                st.warning(f"Could not serialize {name}.")

        st.markdown("### Evaluation Report")
        eval_html = DownloadService.generate_evaluation_report_html(
            tr, tr.get('task_type', 'classification'), st.session_state[config.STATE_FILENAME])
        st.download_button("📥 Evaluation Report (HTML)", eval_html.encode('utf-8'),
                           "evaluation_report.html", "text/html")

    # Code Export
    st.markdown("### Code Export")
    if tr and pp and fa:
        best_name = tr.get('best_model', 'Random Forest')
        task_type_str = tr.get('task_type', 'classification')
        code = CodeExporter.generate_code(pp, fa, best_name, task_type_str, tc,
                                          st.session_state[config.STATE_FILENAME])
        st.code(code, language='python')
        st.download_button("📥 Download Python Script", code.encode('utf-8'),
                           "senseml_pipeline.py", "text/x-python")
    else:
        st.info("Train models first to export code.")

    # Predictions
    if st.session_state[config.STATE_PREDICTIONS] is not None:
        st.markdown("### Predictions")
        pred_csv = DownloadService.dataframe_to_csv_bytes(st.session_state[config.STATE_PREDICTIONS])
        st.download_button("📥 Predictions CSV", pred_csv, "predictions.csv", "text/csv")
