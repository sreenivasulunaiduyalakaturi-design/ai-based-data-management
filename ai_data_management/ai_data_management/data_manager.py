"""
Core module for the AI-Based Data Management project.

Features
--------
1. profile()          - summary of the dataset (types, missing values, duplicates)
2. clean()            - remove duplicates, fix text, AI-based missing value imputation (KNN)
3. detect_outliers()  - Isolation Forest (unsupervised ML) anomaly detection
4. cluster()          - K-Means to automatically group similar records
5. run_pipeline()     - runs everything and returns cleaned data + report
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------------------
# 1. Profiling
# ----------------------------------------------------------------------------
def profile(df: pd.DataFrame) -> dict:
    """Return a quick summary of the dataset."""
    missing = df.isnull().sum()
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing": int(missing.sum()),
        "numeric_columns": df.select_dtypes(include="number").columns.tolist(),
        "text_columns": df.select_dtypes(exclude="number").columns.tolist(),
        "missing_by_column": {c: int(v) for c, v in missing.items() if v > 0},
    }


# ----------------------------------------------------------------------------
# 2. Cleaning
# ----------------------------------------------------------------------------
def clean(df: pd.DataFrame, knn_neighbors: int = 3):
    """Clean the data. Returns (cleaned_df, log_list)."""
    log = []
    df = df.copy()

    # a) strip whitespace in text columns
    text_cols = df.select_dtypes(exclude="number").columns
    for col in text_cols:
        df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
    log.append("Trimmed whitespace in text columns.")

    # b) remove duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.append(f"Removed {before - len(df)} duplicate row(s).")

    # c) numeric missing values -> KNN imputation (ML based)
    num_cols = df.select_dtypes(include="number").columns.tolist()
    n_missing_num = int(df[num_cols].isnull().sum().sum()) if num_cols else 0
    if n_missing_num > 0:
        usable = [c for c in num_cols if df[c].notna().any()]
        imputer = KNNImputer(n_neighbors=min(knn_neighbors, max(1, len(df) - 1)))
        df[usable] = imputer.fit_transform(df[usable])
    log.append(f"Filled {n_missing_num} missing numeric value(s) using KNN imputer.")

    # d) text missing values -> most frequent value (mode)
    n_missing_txt = 0
    for col in text_cols:
        n = int(df[col].isnull().sum())
        if n and df[col].notna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])
            n_missing_txt += n
    log.append(f"Filled {n_missing_txt} missing text value(s) with the most frequent value.")

    return df, log


def _feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric columns usable for ML (ID-like columns are ignored)."""
    num = df.select_dtypes(include="number")
    keep = [c for c in num.columns
            if not (c.lower() == "id" or c.lower().endswith("_id") or c.lower().startswith("id_"))]
    return num[keep]


# ----------------------------------------------------------------------------
# 3. Outlier detection
# ----------------------------------------------------------------------------
def detect_outliers(df: pd.DataFrame, contamination: float = 0.05) -> pd.Series:
    """Return boolean Series: True where the row is an anomaly."""
    num = _feature_columns(df)
    if num.shape[1] == 0 or len(df) < 10:
        return pd.Series(False, index=df.index)
    model = IsolationForest(contamination=contamination, random_state=42)
    pred = model.fit_predict(StandardScaler().fit_transform(num))
    return pd.Series(pred == -1, index=df.index)


# ----------------------------------------------------------------------------
# 4. Clustering (auto-categorisation)
# ----------------------------------------------------------------------------
def cluster(df: pd.DataFrame, k: int = 3) -> pd.Series:
    """Group similar rows with K-Means. Returns cluster label per row."""
    num = _feature_columns(df)
    if num.shape[1] == 0 or len(df) < k:
        return pd.Series(0, index=df.index)
    scaled = StandardScaler().fit_transform(num)
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(scaled)
    return pd.Series(labels, index=df.index)


# ----------------------------------------------------------------------------
# 5. Pipeline
# ----------------------------------------------------------------------------
def run_pipeline(df: pd.DataFrame, k: int = 3, contamination: float = 0.05) -> dict:
    """Run profile -> clean -> outliers -> clusters."""
    before = profile(df)
    cleaned, log = clean(df)
    cleaned["is_outlier"] = detect_outliers(cleaned, contamination)
    cleaned["cluster"] = cluster(cleaned.drop(columns=["is_outlier"]), k)
    after = profile(cleaned)
    return {
        "before": before,
        "after": after,
        "log": log,
        "outliers": int(cleaned["is_outlier"].sum()),
        "cluster_sizes": cleaned["cluster"].value_counts().sort_index().to_dict(),
        "data": cleaned,
    }
