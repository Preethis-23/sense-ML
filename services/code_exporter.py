"""
Code Export Service for SenseML.
Generates production-ready Python code that reproduces the trained pipeline.
"""

from typing import Dict, List, Any, Optional


class CodeExporter:
    """Generates reproducible Python code from SenseML pipeline configuration."""

    @classmethod
    def generate_code(
        cls,
        preprocess_plan: Dict[str, Any],
        feature_analysis: List[Dict[str, Any]],
        best_model_name: str,
        task_type: str,
        target_col: Optional[str] = None,
        filename: str = "dataset.csv",
    ) -> str:
        """
        Generates a complete Python script reproducing the pipeline.

        Returns the script as a string.
        """
        lines: List[str] = []
        lines.append('"""')
        lines.append(f"SenseML — Auto-generated Pipeline Code")
        lines.append(f"Task: {task_type.title()}")
        lines.append(f"Best Model: {best_model_name}")
        lines.append(f'Target: {target_col or "N/A"}')
        lines.append('"""')
        lines.append("")

        # Imports
        lines.append("import pandas as pd")
        lines.append("import numpy as np")
        lines.append("import joblib")
        lines.append("from sklearn.model_selection import train_test_split")
        lines.append("from sklearn.pipeline import Pipeline")
        lines.append("from sklearn.compose import ColumnTransformer")
        lines.append("from sklearn.impute import SimpleImputer")
        lines.append("from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler")
        lines.append("from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder")

        # Model import
        model_import = cls._get_model_import(best_model_name, task_type)
        if model_import:
            lines.append(model_import)

        # Metrics import
        if 'classif' in task_type.lower():
            lines.append("from sklearn.metrics import accuracy_score, f1_score, classification_report")
        elif 'regress' in task_type.lower():
            lines.append("from sklearn.metrics import mean_squared_error, r2_score")

        lines.append("")
        lines.append("# " + "=" * 60)
        lines.append("# 1. Load Data")
        lines.append("# " + "=" * 60)
        lines.append(f'df = pd.read_csv("{filename}")')
        lines.append(f"print(f'Dataset shape: {{df.shape}}')")
        lines.append("")

        # Drop columns
        drop_cols = cls._get_drop_cols(preprocess_plan, feature_analysis, target_col)
        if drop_cols:
            lines.append("# " + "=" * 60)
            lines.append("# 2. Drop Irrelevant Columns")
            lines.append("# " + "=" * 60)
            lines.append(f"drop_cols = {drop_cols}")
            lines.append("df = df.drop(columns=[c for c in drop_cols if c in df.columns])")
            lines.append("")

        # Separate X, y
        lines.append("# " + "=" * 60)
        lines.append("# 3. Separate Features and Target")
        lines.append("# " + "=" * 60)
        if target_col:
            lines.append(f'target = "{target_col}"')
            lines.append("X = df.drop(columns=[target])")
            lines.append("y = df[target]")
        else:
            lines.append("X = df.copy()")
            lines.append("y = None")
        lines.append("")

        # Identify column types
        num_cols, cat_cols = cls._classify_columns(feature_analysis, drop_cols, target_col)

        lines.append("# " + "=" * 60)
        lines.append("# 4. Define Column Groups")
        lines.append("# " + "=" * 60)
        lines.append(f"numerical_cols = {num_cols}")
        lines.append(f"categorical_cols = {cat_cols}")
        lines.append("")

        # Build preprocessor
        lines.append("# " + "=" * 60)
        lines.append("# 5. Build Preprocessing Pipeline")
        lines.append("# " + "=" * 60)

        num_strategy = cls._pick_impute_strategy(preprocess_plan, 'Numerical')
        scale_strategy = cls._pick_scale_strategy(preprocess_plan)

        lines.append("numerical_transformer = Pipeline(steps=[")
        lines.append(f"    ('imputer', SimpleImputer(strategy='{num_strategy}')),")
        lines.append(f"    ('scaler', {scale_strategy}()),")
        lines.append("])")
        lines.append("")
        lines.append("categorical_transformer = Pipeline(steps=[")
        lines.append("    ('imputer', SimpleImputer(strategy='most_frequent')),")
        lines.append("    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),")
        lines.append("])")
        lines.append("")
        lines.append("preprocessor = ColumnTransformer(transformers=[")
        lines.append("    ('num', numerical_transformer, [c for c in numerical_cols if c in X.columns]),")
        lines.append("    ('cat', categorical_transformer, [c for c in categorical_cols if c in X.columns]),")
        lines.append("], remainder='passthrough')")
        lines.append("")

        # Model
        lines.append("# " + "=" * 60)
        lines.append("# 6. Build Model Pipeline")
        lines.append("# " + "=" * 60)
        model_code = cls._get_model_instantiation(best_model_name, task_type)
        lines.append(f"model = {model_code}")
        lines.append("")
        lines.append("pipeline = Pipeline(steps=[")
        lines.append("    ('preprocessor', preprocessor),")
        lines.append("    ('model', model),")
        lines.append("])")
        lines.append("")

        # Train/Test Split and Training
        if target_col:
            lines.append("# " + "=" * 60)
            lines.append("# 7. Train / Test Split and Training")
            lines.append("# " + "=" * 60)
            lines.append("X_train, X_test, y_train, y_test = train_test_split(")
            lines.append("    X, y, test_size=0.2, random_state=42)")
            lines.append("")
            lines.append("pipeline.fit(X_train, y_train)")
            lines.append("y_pred = pipeline.predict(X_test)")
            lines.append("")

            # Evaluation
            lines.append("# " + "=" * 60)
            lines.append("# 8. Evaluate")
            lines.append("# " + "=" * 60)
            if 'classif' in task_type.lower():
                lines.append("print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')")
                lines.append("print(f'F1 Score: {f1_score(y_test, y_pred, average=\"weighted\"):.4f}')")
                lines.append("print(classification_report(y_test, y_pred))")
            else:
                lines.append("print(f'R2 Score: {r2_score(y_test, y_pred):.4f}')")
                lines.append("print(f'RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}')")
        else:
            lines.append("# " + "=" * 60)
            lines.append("# 7. Fit Clustering")
            lines.append("# " + "=" * 60)
            lines.append("X_processed = preprocessor.fit_transform(X)")
            lines.append(f"labels = {model_code}.fit_predict(X_processed)")
            lines.append("df['Cluster'] = labels")

        lines.append("")

        # Save
        lines.append("# " + "=" * 60)
        lines.append("# 9. Save Pipeline")
        lines.append("# " + "=" * 60)
        lines.append("joblib.dump(pipeline, 'senseml_pipeline.pkl')")
        lines.append("print('Pipeline saved to senseml_pipeline.pkl')")
        lines.append("")

        # Prediction function
        lines.append("# " + "=" * 60)
        lines.append("# 10. Prediction Function")
        lines.append("# " + "=" * 60)
        lines.append("def predict_new_data(filepath: str):")
        lines.append('    """Load new data and generate predictions."""')
        lines.append("    new_data = pd.read_csv(filepath)")
        if drop_cols:
            lines.append("    new_data = new_data.drop(columns=[c for c in drop_cols if c in new_data.columns])")
        if target_col:
            lines.append(f"    if '{target_col}' in new_data.columns:")
            lines.append(f"        new_data = new_data.drop(columns=['{target_col}'])")
        lines.append("    predictions = pipeline.predict(new_data)")
        lines.append("    new_data['Prediction'] = predictions")
        lines.append("    new_data.to_csv('predictions.csv', index=False)")
        lines.append("    print(f'Predictions saved: {{len(predictions)}} rows')")
        lines.append("    return new_data")
        lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _get_drop_cols(plan, feature_analysis, target_col) -> List[str]:
        drop = set()
        for item in plan.get('feature_selection', []):
            drop.add(item['column'])
        for fa in feature_analysis:
            if fa['role'] in ('Identifier', 'Constant') and fa['column'] != target_col:
                drop.add(fa['column'])
        return sorted(drop)

    @staticmethod
    def _classify_columns(feature_analysis, drop_cols, target_col) -> tuple:
        num, cat = [], []
        for fa in feature_analysis:
            col = fa['column']
            if col in drop_cols or col == target_col:
                continue
            if fa['profiled_type'] == 'Numerical':
                num.append(col)
            elif fa['profiled_type'] in ('Categorical', 'Boolean'):
                cat.append(col)
        return num, cat

    @staticmethod
    def _pick_impute_strategy(plan, col_type) -> str:
        for item in plan.get('missing_values', []):
            if col_type == 'Numerical' and 'mean' in item['strategy'].lower():
                return 'mean'
        return 'median'

    @staticmethod
    def _pick_scale_strategy(plan) -> str:
        for item in plan.get('scaling', []):
            s = item['strategy'].lower()
            if 'robust' in s:
                return 'RobustScaler'
            elif 'minmax' in s:
                return 'MinMaxScaler'
        return 'StandardScaler'

    @staticmethod
    def _get_model_import(model_name: str, task_type: str) -> Optional[str]:
        mapping = {
            'Random Forest': ('sklearn.ensemble', 'RandomForestClassifier' if 'classif' in task_type.lower() else 'RandomForestRegressor'),
            'Gradient Boosting': ('sklearn.ensemble', 'GradientBoostingClassifier' if 'classif' in task_type.lower() else 'GradientBoostingRegressor'),
            'Extra Trees': ('sklearn.ensemble', 'ExtraTreesClassifier'),
            'Logistic Regression': ('sklearn.linear_model', 'LogisticRegression'),
            'Linear Regression': ('sklearn.linear_model', 'LinearRegression'),
            'Ridge': ('sklearn.linear_model', 'Ridge'),
            'Lasso': ('sklearn.linear_model', 'Lasso'),
            'Decision Tree': ('sklearn.tree', 'DecisionTreeClassifier' if 'classif' in task_type.lower() else 'DecisionTreeRegressor'),
            'SVM': ('sklearn.svm', 'SVC'),
            'KNN': ('sklearn.neighbors', 'KNeighborsClassifier'),
            'XGBoost': ('xgboost', 'XGBClassifier' if 'classif' in task_type.lower() else 'XGBRegressor'),
            'LightGBM': ('lightgbm', 'LGBMClassifier' if 'classif' in task_type.lower() else 'LGBMRegressor'),
            'CatBoost': ('catboost', 'CatBoostClassifier' if 'classif' in task_type.lower() else 'CatBoostRegressor'),
            'KMeans': ('sklearn.cluster', 'KMeans'),
        }
        if model_name in mapping:
            pkg, cls_name = mapping[model_name]
            return f"from {pkg} import {cls_name}"
        return None

    @staticmethod
    def _get_model_instantiation(model_name: str, task_type: str) -> str:
        is_clf = 'classif' in task_type.lower()
        mapping = {
            'Random Forest': f"{'RandomForestClassifier' if is_clf else 'RandomForestRegressor'}(n_estimators=100, random_state=42, n_jobs=-1)",
            'Gradient Boosting': f"{'GradientBoostingClassifier' if is_clf else 'GradientBoostingRegressor'}(n_estimators=100, random_state=42)",
            'Extra Trees': "ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)",
            'Logistic Regression': "LogisticRegression(max_iter=1000, random_state=42)",
            'Linear Regression': "LinearRegression()",
            'Ridge': "Ridge(random_state=42)",
            'Lasso': "Lasso(random_state=42)",
            'Decision Tree': f"{'DecisionTreeClassifier' if is_clf else 'DecisionTreeRegressor'}(random_state=42)",
            'SVM': "SVC(probability=True, random_state=42)",
            'KNN': "KNeighborsClassifier()",
            'XGBoost': f"{'XGBClassifier' if is_clf else 'XGBRegressor'}(n_estimators=100, random_state=42, verbosity=0)",
            'LightGBM': f"{'LGBMClassifier' if is_clf else 'LGBMRegressor'}(n_estimators=100, random_state=42, verbose=-1)",
            'CatBoost': f"{'CatBoostClassifier' if is_clf else 'CatBoostRegressor'}(iterations=100, random_state=42, verbose=0)",
            'KMeans': "KMeans(n_clusters=5, random_state=42)",
        }
        return mapping.get(model_name, "RandomForestClassifier(random_state=42)")
