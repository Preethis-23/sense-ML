"""
Verification script for SenseML Foundation.
Tests profiling and data quality engine functionality on mock datasets containing typical issues.
"""

import sys
import os
import pandas as pd
import numpy as np

# Ensure project root is in the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.profiler import DatasetProfiler
from core.quality import DataQualityEngine
from services.upload_service import UploadService, UploadError


def generate_mock_dataset() -> pd.DataFrame:
    """
    Generates a mock dataframe containing:
    - Numerical column with outliers
    - Categorical column
    - Mixed type column
    - Constant column
    - Highly correlated columns (col_a and col_b)
    - Missing values
    - Duplicate rows
    - High-cardinality ID column
    """
    np.random.seed(42)
    rows = 100
    
    # Base columns
    ids = [f"ID_{i}" for i in range(rows)]  # Identifier column
    cat = np.random.choice(["Red", "Blue", "Green"], size=rows)
    
    # Numerical base
    col_a = np.random.normal(50, 10, size=rows)
    col_b = col_a * 1.5 + np.random.normal(0, 1, size=rows)  # Highly correlated to col_a
    
    # Numerical with outlier (IQR check)
    col_outliers = np.random.normal(10, 1, size=rows)
    col_outliers[5] = 100.0  # Big outlier
    col_outliers[25] = -100.0  # Big outlier
    
    # Constant column
    const = ["AlwaysConstant"] * rows
    
    # Mixed type column (represented as objects)
    mixed = ["NormalText"] * rows
    mixed[10] = 42  # Integer in text column
    mixed[20] = 3.14  # Float in text column
    
    df = pd.DataFrame({
        "ID": ids,
        "Category": cat,
        "Feature_A": col_a,
        "Feature_B": col_b,
        "Feature_Out": col_outliers,
        "Constant_Col": const,
        "Mixed_Col": mixed
    })
    
    # Inject missing values (5 missing values in Feature_A)
    df.loc[10:14, "Feature_A"] = np.nan
    
    # Inject duplicate rows (duplicate row 50 and 51, append at the end)
    dup1 = df.iloc[50].copy()
    dup2 = df.iloc[51].copy()
    df = pd.concat([df, pd.DataFrame([dup1, dup2])], ignore_index=True)
    
    return df


def test_engines():
    print("====================================================")
    print("              SenseML Engine Verification           ")
    print("====================================================")
    
    # 1. Generate dataset
    print("[1] Generating mock dataset with intentional issues...")
    df = generate_mock_dataset()
    print(f"    Mock dataset shape: {df.shape}")
    
    # 2. Test Profiler
    print("\n[2] Executing DatasetProfiler...")
    profile = DatasetProfiler.profile_dataset(df)
    
    # Assert dimensions
    rows, cols = profile['dimensions']['rows'], profile['dimensions']['columns']
    print(f"    Profiled Rows: {rows}, Columns: {cols}")
    assert rows == 102, f"Expected 102 rows, got {rows}"
    assert cols == 7, f"Expected 7 columns, got {cols}"
    print("    ✅ Dimension assertions passed.")

    # Assert column types
    types = profile['column_types']
    print("    Column classifications:")
    for col, ctype in types.items():
        print(f"      - {col}: {ctype}")
        
    assert types['ID'] == 'Categorical', f"Expected ID to be Categorical, got {types['ID']}"
    assert types['Feature_A'] == 'Numerical', f"Expected Feature_A to be Numerical, got {types['Feature_A']}"
    assert types['Constant_Col'] == 'Categorical', f"Expected Constant_Col to be Categorical, got {types['Constant_Col']}"
    print("    ✅ Column classification assertions passed.")
    
    # Assert missing values check
    a_missing = profile['column_summaries']['Feature_A']['missing_count']
    assert a_missing == 5, f"Expected 5 missing values in Feature_A, got {a_missing}"
    print(f"    ✅ Missing count check passed. (Feature_A missing = {a_missing})")

    # Assert duplicates check
    dups = profile['dimensions']['duplicate_rows']
    assert dups == 2, f"Expected 2 duplicate rows, got {dups}"
    print(f"    ✅ Duplicate check passed. (Duplicates = {dups})")

    # 3. Test Quality Engine
    print("\n[3] Executing DataQualityEngine...")
    quality = DataQualityEngine.evaluate_quality(df, profile)
    
    score = quality['quality_score']
    issues = quality['issues']
    severity = quality['severity_summary']
    
    print(f"    Computed Quality Score: {score}/100")
    print(f"    Detected Issues count: {len(issues)}")
    print(f"    Severity counts: Critical={severity['Critical']}, Warning={severity['Warning']}, Info={severity['Info']}")
    
    # Print issues checklist
    detected_types = {issue['type'] for issue in issues}
    expected_issues = {
        'Missing Values', 'Duplicate Records', 'Constant Columns', 
        'Identifier Columns', 'High Correlation', 'Outliers', 'Mixed Data Types'
    }
    
    print("    Detected issue categories:")
    for itype in detected_types:
        print(f"      - {itype}")
        
    for exp in expected_issues:
        assert exp in detected_types, f"Quality Engine failed to detect '{exp}' issue"
    
    print("    ✅ All expected quality issues successfully detected!")
    
    # Print sample recommendation
    sample_issue = next(i for i in issues if i['type'] == 'Mixed Data Types')
    print(f"\n    Sample Preprocessing Recommendation for {sample_issue['column']}:")
    print(f"      Description: {sample_issue['description']}")
    print(f"      Recommendation: {sample_issue['recommendation']}")

    # 4. Test Upload Service Validations
    print("\n[4] Executing UploadService validations...")
    try:
        # Convert df to csv bytes
        csv_bytes = df.to_csv(index=False).encode('utf-8')
        loaded_df = UploadService.load_dataset(csv_bytes, "mock_data.csv")
        assert loaded_df.shape == df.shape, "Loaded shape mismatch"
        print("    ✅ CSV parse and load validated successfully.")
    except Exception as e:
        print(f"    ❌ CSV validation failed: {str(e)}")
        sys.exit(1)

    try:
        # Check empty file handling
        UploadService.load_dataset(b"", "empty.csv")
        print("    ❌ Failed to catch empty file!")
        sys.exit(1)
    except UploadError:
        print("    ✅ Correctly caught empty file error.")
        
    try:
        # Check unsupported format handling
        UploadService.load_dataset(b"some content", "unsupported.txt")
        print("    ❌ Failed to catch unsupported format!")
        sys.exit(1)
    except UploadError:
        print("    ✅ Correctly caught unsupported extension error.")

    print("\n====================================================")
    print("            ALL ENGINE TESTS PASSED SUCCESSFULLY!    ")
    print("====================================================")


if __name__ == "__main__":
    test_engines()
