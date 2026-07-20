# Quick debug — show what errors each model gets
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from core.profiler import DatasetProfiler
from core.quality import DataQualityEngine
from core.feature_analyzer import FeatureAnalyzer
from core.preprocessing_planner import PreprocessingPlanner
from core.task_inference import TaskInferenceEngine
from services.pipeline_service import PipelineGenerator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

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

target_col = "Churn"
profile = DatasetProfiler.profile_dataset(df)
quality = DataQualityEngine.evaluate_quality(df, profile)
fa = FeatureAnalyzer.analyse_features(df, profile, target_col)
pp = PreprocessingPlanner.generate_plan(df, profile, quality, fa, target_col)

X, y, drop_cols = PipelineGenerator.prepare_data(df, fa, pp, target_col)
print(f"X columns: {list(X.columns)}")
print(f"X dtypes:\n{X.dtypes}")
print(f"X shape: {X.shape}")
print(f"Drop cols: {drop_cols}")

# Build transformers
tl = PipelineGenerator._build_transformers(pp, fa, drop_cols, target_col)
print(f"\nTransformers: {len(tl)}")
for name, pipe, cols in tl:
    print(f"  {name}: {cols}")

# Try manual pipeline
preprocessor = ColumnTransformer(transformers=tl, remainder='passthrough')
pipe = Pipeline([('preprocessor', preprocessor), ('model', RandomForestClassifier(random_state=42))])

try:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    from sklearn.metrics import accuracy_score
    print(f"\nManual test accuracy: {accuracy_score(y_test, preds):.4f}")
except Exception as e:
    print(f"\nERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
