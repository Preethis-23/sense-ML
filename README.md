# SenseML 🧠

**SenseML** is an intelligent, automated, and assisted Machine Learning workspace built with Python and Streamlit. It simplifies end-to-end tabular data science by automatically profiling datasets, diagnosing quality issues, recommending optimal preprocessing and model architectures, training multiple machine learning models, explaining model decisions, generating batch predictions, and exporting standalone production-ready Python code.

---

## 🎯 Use of This Project

- **Instant Data Profiling & Quality Audit**: Automatically analyze dataset schema, data types, missing values, duplicates, and compute a comprehensive 0–100 Data Quality Score.
- **Automated Task & Target Inference**: Detect whether your problem is **Binary Classification**, **Multiclass Classification**, **Regression**, or **Unsupervised Clustering**, and rank potential target columns.
- **Preprocessing Intelligence**: Generate dynamic preprocessing pipelines covering missing value imputation, categorical encoding, feature scaling, skewness correction, outlier handling, and column dropping.
- **Multi-Model Benchmark & Explainability**: Train algorithms (Random Forest, XGBoost, LightGBM, Logistic Regression, Ridge, Decision Trees, KMeans, etc.), compare leaderboards, and inspect model decisions via feature importance charts, ROC/PR curves, and plain-English explanations.
- **Code Export & Report Downloads**: Export model pipelines as executable `.py` scripts, binary `.pkl` files, batch prediction `.csv` files, and interactive standalone `.html` reports.

---

## 🏗️ Architecture & Component Overview

SenseML is built using a clean, layered architecture separating user interface, core intelligence engines, service handlers, and utility visualizers.

```
Sense-ML/
├── app.py                      # Main Streamlit UI entry point and state manager
├── config.py                   # Global application configurations, color themes, and thresholds
├── core/                       # Core ML Intelligence Engines
│   ├── profiler.py             # Computes dataset dimensions, schema, and statistics
│   ├── quality.py              # Evaluates Data Quality Score (0-100) & severity issues
│   ├── task_inference.py       # Infers ML task type (Classification, Regression, Clustering)
│   ├── target_recommender.py   # Detects and ranks candidate target columns
│   ├── feature_analyzer.py     # Classifies feature roles and actions per column
│   ├── preprocessing_planner.py# Generates end-to-end preprocessing steps
│   ├── model_recommender.py    # Ranks suitable ML algorithms with pros/cons
│   ├── training_engine.py      # Executes multi-model training & cross-validation
│   └── explainability.py       # Computes feature & permutation importance & diagnostic plots
├── services/                   # Business Logic & Export Services
│   ├── upload_service.py       # Validates and parses uploaded CSV/Excel files
│   ├── pipeline_service.py     # Constructs scikit-learn ColumnTransformers
│   ├── code_exporter.py        # Generates standalone executable Python code
│   └── download_service.py     # Generates HTML reports and serializes trained models
├── utils/                      # Helper & Visualization Modules
│   ├── helpers.py              # Custom Plotly charts & UI card components
│   └── intelligence_charts.py  # Model suitability and preprocessing charts
└── assets/                     # Custom CSS and branding assets
```

---

## 🔄 End-to-End Workflow

```
[ 📤 Ingest Dataset ] 
         │
         ▼
[ 📊 Profile & Quality Score ] ──► Computes stats, missingness, schema & 0-100 health score
         │
         ▼
[ 🔬 Infer Task & Target ]    ──► Detects classification/regression/clustering & targets
         │
         ▼
[ 🔧 Preprocessing Plan ]     ──► Builds dynamic imputation, encoding, and scaling rules
         │
         ▼
[ ⚡ Train Models ]            ──► Fits multiple models, runs cross-validation, ranks performance
         │
         ▼
[ 📈 Explain & Predict ]      ──► Inspects feature importance, ROC/PR curves & runs batch inference
         │
         ▼
[ 💾 Download & Export ]      ──► Downloads `.pkl` models, HTML reports, and executable `.py` code
```

---

## 📱 Navigation, Icons & Buttons Guide

### Sidebar Controls
| Component | Icon / Label | Purpose & Why Used |
| :--- | :--- | :--- |
| **Loaded File Info** | 📄 File / 📦 Size | Displays file name and memory size so you always know which dataset is active. |
| **Target Selectbox** | 🎯 Target Column | Selects the column to predict, or sets to `(None — Unsupervised)` for clustering. Updating this re-computes AI recommendations automatically. |
| **Reset Button** | 🔄 Reset | Clears all session states and uploaded datasets, returning to a fresh state. |

---

### Dashboard Pages & Visual Elements

#### 1. 🏠 Home (Overview)
- **Purpose**: First overview of dataset shape, memory, data types, and preview.
- **Metric Cards**: Display total rows, columns, memory size, and duplicate rows with warning highlights.
- **Data Types Donut**: Visual chart summarizing numerical vs. categorical vs. datetime distribution.

#### 2. 📊 Profiler
- **Purpose**: Deep statistical exploration.
- **Tabs**:
  - `🔢 Numerical`: Shows mean, median, standard deviation, min/max, and missing counts.
  - `🔤 Categorical`: Shows unique counts, top categories, and missing percentages.
  - `📈 Correlation`: Interactive correlation matrix heatmap to spot collinearly linked features.
  - `❓ Missing`: Bar chart of missing value distribution per feature.

#### 3. 🛡️ Quality
- **Purpose**: Data health and issue diagnosis.
- **Gauge Chart**: Displays 0–100 quality score (Excellent ≥85, Fair 50–84, Poor <50).
- **Severity Flags**: `🚨 Critical` (high missing/high correlation), `⚠️ Warning` (outliers/skew), `ℹ️ Info`.
- **Deduction Breakdown**: Detailed table explaining point deductions from the quality score.

#### 4. 🔬 ML Tasks
- **Purpose**: ML task inference & target recommendation.
- **Confidence Chart**: Bar visual showing confidence percentage for inferred ML tasks.
- **Target Candidates**: Ranks potential target columns based on cardinality and type.

#### 5. 🤖 Recommendations
- **Purpose**: AI model and feature guidance.
- **Star Ratings (★)**: Rates ML algorithms based on suitability for the current dataset.
- **Pros & Cons Cards**: Clear listing of algorithm advantages, disadvantages, and rationale.
- **Feature Role Donut**: Chart showing breakdown of target, predictive, identifier, or drop features.

#### 6. 🔧 Preprocessing
- **Purpose**: Detailed preview of data preparation strategies.
- **Strategy Tabs**: `🩹 Missing`, `🏷️ Encoding`, `📐 Scaling`, `✂️ Drops`, `📊 Outliers`, `📈 Skewness`.
- **Reasoning Expander**: Explains *why* a specific strategy (e.g., Median Imputation, One-Hot Encoding) was chosen per column.

#### 7. ⚡ Train Models
- **Purpose**: Model execution and leaderboard benchmark.
- **Button (`🚀 Train All Models`)**: Triggers end-to-end preprocessing and fits all candidate models with live progress tracking.
- **Model Leaderboard**: Displays metrics (Classification: Accuracy, Precision, Recall, F1, ROC-AUC; Regression: MAE, RMSE, R²; Clustering: Silhouette). `🏆` marks the best performing model.

#### 8. 📈 Explainability
- **Purpose**: Interpretable AI diagnostics.
- **Feature Importance Chart**: Bar graph showing which features influenced predictions most.
- **Confusion Matrix & ROC/PR Curves**: Diagnostic plots for classification models.
- **Residual Plot**: Error distribution plot for regression models.
- **Plain English Explanations**: Bullet points breaking down model behavior in plain language.

#### 9. 🔮 Predictions
- **Purpose**: Batch prediction pipeline.
- **Upload File**: Ingest new unseen data matching training schema.
- **Download Button (`📥 Download Predictions CSV`)**: Downloads predicted results merged with input features.

#### 10. 📋 Summary
- **Purpose**: Executive overview summarizing dataset properties, quality score, recommended pipeline, top model metrics, and critical warnings.

#### 11. 💾 Downloads
- **Purpose**: Asset export center.
- **Buttons**:
  - `📥 Quality Report (HTML)`: Standalone interactive HTML report of dataset health.
  - `📥 Evaluation Report (HTML)`: Complete model benchmark report.
  - `📥 [Model Name] Pipeline (.pkl)`: Serialized scikit-learn pipeline ready for deployment.
  - `📥 Download Python Script`: Production-ready Python script (`senseml_pipeline.py`) reproducing the exact preprocessing and training workflow offline.

---

## 🚀 CI/CD Pipeline (GitHub Actions)

SenseML includes an automated Linux-based CI/CD pipeline running on `ubuntu-latest`:
- **Automated Testing**: Runs 23 unit & integration tests across API, intelligence engines, and repositories with `pytest`.
- **Docker Validation**: Builds and smoke-tests the multi-stage production Docker image on every push and pull request.
- **Documentation**: Detailed pipeline architecture and workflow specs are available in [`docs/CI_CD.md`](file:///c:/Users/preethis/Projects/Sense-ML/docs/CI_CD.md).

---

## 🚀 CI/CD Pipeline & Automated Verification

SenseML features a Linux-based **GitHub Actions** CI/CD pipeline configured in [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

- **Linux Runner**: Executes on `ubuntu-latest`.
- **Triggers**: Automated validation on every `push` and `pull_request` against `master` and `main` branches.
- **Automated Testing**: Installs Linux system packages (`libpq-dev`, `build-essential`) and Python dependencies with pip caching, executing the full 23-test Pytest suite.
- **Docker Validation**: Builds the multi-stage production Docker image and runs container smoke tests to verify entrypoint integrity.
- **Zero Cloud Deployment**: Container validation runs strictly in testing mode with zero unauthorized external cloud pushes.

For full technical details, see the [CI/CD Documentation](docs/CI_CD.md).

---

## ⚡ Quickstart & How to Run

### 1. Prerequisites
Ensure you have **Python 3.9+** installed.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch Application
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501` to begin using SenseML! 🚀
