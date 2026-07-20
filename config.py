"""
Configuration settings for SenseML.
Includes theme configurations, brand assets, and service limits.
"""

APP_NAME = "SenseML"
APP_SUBTITLE = "Intelligent ML Assistant — Profile, Diagnose, Train, Explain"
APP_ICON = "🧠"

# Brand Colors (Teal / Navy / Slate)
COLOR_PRIMARY = "#0D9488"      # Teal Accent
COLOR_SECONDARY = "#0F172A"    # Dark Navy Slate
COLOR_BACKGROUND = "#020617"   # Midnight Black/Blue
COLOR_TEXT = "#F8FAFC"         # Soft White
COLOR_ACCENT = "#38BDF8"       # Cyan highlight

# File Upload Settings
MAX_FILE_SIZE_MB = 50
ALLOWED_EXTENSIONS = {".csv", ".xlsx"}

# Session State Keys
STATE_DF = "dataframe"
STATE_FILENAME = "filename"
STATE_FILESIZE = "filesize"
STATE_PROFILE = "profile_results"
STATE_QUALITY = "quality_results"
STATE_ACTIVE_PAGE = "active_page"

# Intelligence Layer Session State Keys
STATE_TARGET_COL = "target_column"
STATE_TASK_INFERENCE = "task_inference_results"
STATE_TARGET_RECS = "target_recommendations"
STATE_FEATURE_ANALYSIS = "feature_analysis_results"
STATE_PREPROCESS_PLAN = "preprocessing_plan"
STATE_MODEL_RECS = "model_recommendations"

# Execution Layer Session State Keys
STATE_TRAINING_RESULTS = "training_results"
STATE_BEST_MODEL_NAME = "best_model_name"
STATE_TRAINED_PIPELINES = "trained_pipelines"
STATE_PREDICTIONS = "predictions_df"
STATE_PREPROCESS_OVERRIDES = "preprocess_overrides"
STATE_EXPORTED_CODE = "exported_code"

# Data Quality Thresholds
CORRELATION_THRESHOLD = 0.85
OUTLIER_IQR_FACTOR = 1.5
IDENTIFIER_CARDINALITY_THRESHOLD = 0.95  # Unique/Total ratio above which categorical column is considered an identifier

# Feature Analysis Thresholds
SKEWNESS_THRESHOLD = 1.0       # Absolute skewness above which log/box-cox is suggested
LOW_CARDINALITY_LIMIT = 10     # Max unique values for One-Hot Encoding recommendation
HIGH_CARDINALITY_LIMIT = 50    # Above this, label/target encoding is preferred

# Training Config
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
